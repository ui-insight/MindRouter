############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# upstream_dispatch.py: fair-share scheduling, replica choice
#     and failover for System One servers (Clef, Laya,
#     Clairic) and speech servers through the scheduler LLMs use
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Scheduling for decision, extraction and speech servers.

A decision server (engine ``decision``: Clef, Laya) or an extraction server
(engine ``extract``: Clairic) has no model rows, so the chat path's
``get_backends_with_model`` never finds it. ``/v1/systemone`` and
``/v1/systemone/extract`` name their servers in a setting instead
(``decisions.upstreams`` / ``extract.upstreams``), and a server registered as a
backend with the same URL is one *replica* of that model.

``UpstreamDispatch`` runs one request through the LLM scheduler against those
replicas:

* the request joins the fair-share queue (``submit_job``) with the caller's
  group weight, and its tokens are charged to the caller's share when it
  completes, exactly as a chat request's are;
* ``route_job`` picks the least busy healthy replica with the usual scorer and
  claims a slot in the fleet-wide admission counter, so each replica's
  ``max_concurrent`` holds across every app worker (the per-process semaphore
  these servers used before allowed workers x that limit);
* while every replica is full the request waits as a chat request does, the
  highest-priority waiter first, up to ``max_wait``;
* a replica that fails is excluded and the next ``claim`` picks another.

Speech servers do have model rows; ``services/speech.py`` picks the replicas
that list the requested model.

The caller owns the HTTP call and its error mapping; it reports how the call
went with ``succeeded`` or ``failed``, exactly once per claim, shielded from its
own cancellation so a release always finishes. Circuit-breaker
reporting stays with the caller too (it already does it for these servers).

Waits poll every ``POLL_SECONDS``: a completion wakes waiters in its own app
worker at once, but waiters in other workers only see it on their next poll.
These servers take one or two requests at a time, so the chat path's 5 s poll
would leave a freed replica idle for seconds.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Iterable, Optional
from weakref import WeakKeyDictionary

from backend.app.core.scheduler.queue import Job, JobModality
from backend.app.logging_config import get_logger

logger = get_logger(__name__)

# How often a waiting request looks for a free replica (see module docstring).
POLL_SECONDS = 0.25
# How often a waiting request re-reads its replicas' rows (status, limits).
REFRESH_SECONDS = 2.0
# How long a waiter that is not the highest priority yields (the chat path's value).
YIELD_SECONDS = 0.1


@dataclass(frozen=True)
class Replica:
    """One registered copy of an upstream model: its backend row and the
    address and key to dial."""

    backend_id: int
    url: str
    api_key: Optional[str] = field(default=None, repr=False)


@dataclass(frozen=True)
class DirectServer:
    """A server dialed without scheduling: unregistered (``monitor_id`` None),
    or registered but not yet health-checked."""

    url: str
    api_key: Optional[str] = field(default=None, repr=False)
    monitor_id: Optional[int] = None


@dataclass(frozen=True)
class ServerPlan:
    """How one request reaches one upstream model.

    ``scheduled``: registered copies that are healthy with a closed circuit,
    run through the scheduler. Otherwise ``direct``: the first copy that is not
    registered, or registered and not yet checked, dialed as before scheduling.
    Neither: the model is unavailable, for ``reason``."""

    scheduled: tuple = ()
    direct: Optional[DirectServer] = None
    reason: Optional[str] = None

    @property
    def usable(self) -> bool:
        return bool(self.scheduled) or self.direct is not None

    @classmethod
    def unregistered(cls, servers) -> "ServerPlan":
        """The plan when the backend lookup itself failed: dial the first copy
        as if unregistered, as a failed lookup always has."""
        url, api_key = next(iter(servers))
        return cls(direct=DirectServer(url, api_key))


_DOWN = ("unhealthy", "disabled", "draining")


async def plan_servers(servers, rows, is_available) -> ServerPlan:
    """Sort an upstream's copies (``servers``: (url, api_key) pairs, the
    setting's order) against the registered backends of its engine (``rows``:
    (id, url, status)) into a ServerPlan."""
    from backend.app.core.telemetry.registry import normalize_server_url

    by_url = {}
    for backend_id, url, status in rows:
        # One URL is one server, whatever its rows: never two replicas. A
        # healthy row wins over another registration of the same machine.
        status = getattr(status, "value", status)
        key = normalize_server_url(url or "")
        if key not in by_url or (status == "healthy" and by_url[key][1] != "healthy"):
            by_url[key] = (backend_id, status)
    scheduled, direct, reasons = [], None, []
    for url, api_key in servers:
        row = by_url.get(normalize_server_url(url))
        if row is None:
            if direct is None:
                direct = DirectServer(url, api_key)
            continue
        backend_id, status = row
        if status in _DOWN:
            reasons.append(status)
            continue
        try:
            available = await is_available(backend_id)
        except Exception:
            available = True            # monitoring is an optimisation, never a reason to refuse
        if not available:
            reasons.append("circuit open")
        elif status == "healthy":
            scheduled.append(Replica(backend_id, url, api_key))
        elif direct is None:
            # Registered a moment ago, not yet health-checked: the scheduler
            # takes only healthy backends, so it is dialed as before.
            direct = DirectServer(url, api_key, backend_id)
    if scheduled or direct is not None:
        return ServerPlan(scheduled=tuple(scheduled), direct=None if scheduled else direct)
    return ServerPlan(reason=reasons[0] if reasons else "unavailable")


@dataclass
class Claim:
    """A slot taken on one replica. Released once, by ``succeeded`` or ``failed``."""

    replica: Replica
    backend_name: str
    started: float                      # time.perf_counter() when the slot was taken
    released: bool = False


class NoReplica(Exception):
    """No registered replica of the model can take the request: all are down,
    disabled, draining, behind an open circuit, or already tried."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class ReplicasBusy(Exception):
    """Every usable replica stayed full for the whole wait."""

    def __init__(self, waited: float):
        super().__init__(f"no free replica after {waited:.0f}s")
        self.waited = waited


def job_model(engine: str, name: str) -> str:
    """The scheduler's name for an upstream model. Namespaced so a decision
    model and a chat model that share a name never share a waiter queue."""
    return f"{engine}:{name}"


def estimate_tokens(*texts: str) -> int:
    """A rough size for fair-share ordering, the chat path's 4 characters a token."""
    return sum(len(t or "") for t in texts) // 4


async def _load_backends(ids: list[int]) -> list:
    """The backend rows for ``ids``, read in a short session of their own so a
    waiting request never pins the request's connection."""
    from backend.app.db import crud
    from backend.app.db.session import get_async_db_context

    async with get_async_db_context() as db:
        rows = [await crud.get_backend_by_id(db, backend_id) for backend_id in ids]
    return [row for row in rows if row is not None]


async def _user_weight(user: Any) -> tuple[str, float]:
    """(role, scheduler weight) as the chat path computes them: the group's
    weight, unless the user's quota row overrides it."""
    role_value = getattr(getattr(user, "role", None), "value", None) or ""
    weight = 1.0
    try:
        group = getattr(user, "group", None)
        if group is not None and getattr(group, "scheduler_weight", None) is not None:
            weight = float(group.scheduler_weight)
    except Exception:
        pass                    # the group is not loaded: the default weight
    try:
        from backend.app.db import crud
        from backend.app.db.session import get_async_db_context

        async with get_async_db_context() as db:
            quota = await crud.get_user_quota(db, user.id)
        if quota is not None and quota.weight_override:
            weight = float(quota.weight_override)
    except Exception:
        logger.warning("upstream_dispatch_weight_lookup_failed", user_id=getattr(user, "id", None))
    return role_value, weight


_claims: "WeakKeyDictionary[Any, asyncio.Lock]" = WeakKeyDictionary()       # by scheduler


class UpstreamDispatch:
    """One request's way through the scheduler to one upstream model's replicas."""

    def __init__(
        self,
        *,
        model: str,
        modality: JobModality,
        replicas: Iterable[Replica],
        user: Any,
        api_key_id: int,
        request_uuid: str,
        estimated_tokens: int = 0,
        scheduler: Any = None,
        registry: Any = None,
        load_backends: Optional[Callable[[list[int]], Awaitable[list]]] = None,
        weigh_user: Optional[Callable[[Any], Awaitable[tuple[str, float]]]] = None,
    ):
        self.job = Job(
            request_id=str(request_uuid),
            user_id=user.id,
            api_key_id=api_key_id,
            model=model,
            modality=modality,
            estimated_prompt_tokens=max(0, int(estimated_tokens)),
        )
        self._user = user
        self._replicas = {r.backend_id: r for r in replicas}
        self._tried: set[int] = set()
        self._weighed = False
        # In the scheduler's queue. The chat path's rule: a job stays queued while
        # it waits AND while it runs (the GC counts queued jobs as live); a
        # release takes it out, so a failover claim queues it again.
        self._queued = False
        self._role, self._weight = "", 1.0
        self._scheduler, self._registry = scheduler, registry
        self._load_backends = load_backends or _load_backends
        self._weigh_user = weigh_user or _user_weight

    @property
    def tried(self) -> frozenset:
        """Replicas that failed this request (excluded from further claims)."""
        return frozenset(self._tried)

    def _sched(self):
        if self._scheduler is None:
            from backend.app.core.scheduler.policy import get_scheduler

            self._scheduler = get_scheduler()
        return self._scheduler

    def _reg(self):
        if self._registry is None:
            from backend.app.core.telemetry.registry import get_registry

            self._registry = get_registry()
        return self._registry

    async def _usable(self) -> tuple[list, str]:
        """(healthy, circuit-closed replica rows not yet tried, why none when empty)."""
        ids = [backend_id for backend_id in self._replicas if backend_id not in self._tried]
        if not ids:
            return [], "every replica failed this request"
        rows = await self._load_backends(ids)
        usable, reasons = [], []
        for row in rows:
            status = getattr(row.status, "value", row.status)
            if status != "healthy":
                reasons.append(str(status))
                continue
            try:
                available = await self._reg().is_backend_available(row.id)
            except Exception:
                available = True        # monitoring is an optimisation, never a reason to refuse
            if available:
                usable.append(row)
            else:
                reasons.append("circuit open")
        if not usable and not rows:
            reasons.append("not registered")
        return usable, (reasons[0] if reasons else "unavailable")

    def _slot_models(self, rows: list) -> dict:
        """What the scorer reads from model rows, for servers that have none."""
        model = SimpleNamespace(
            name=self.job.model, is_loaded=True, supports_multimodal=True, supports_structured_output=True,
            modality=None, vram_required_gb=None,
        )
        return {row.id: [model] for row in rows}

    async def _telemetry(self) -> tuple[dict, dict]:
        """(GPU utilisation, latency EMAs) per backend for scoring; empty on any trouble."""
        registry = self._reg()
        try:
            utilisation = await registry.get_gpu_utilizations()
        except Exception:
            utilisation = {}
        try:
            latencies = await registry.latency_tracker.get_all_latencies()
        except Exception:
            latencies = {}
        return utilisation or {}, latencies or {}

    async def claim(self, max_wait: float) -> Claim:
        """A slot on the best replica not yet tried, waiting up to ``max_wait``
        seconds while all are full. Raises NoReplica when none can take the
        request at all and ReplicasBusy when they stayed full."""
        scheduler = self._sched()
        rows, reason = await self._usable()
        if not rows:
            await self.abandon()
            raise NoReplica(reason)
        if not self._weighed:
            self._role, self._weight = await self._weigh_user(self._user)
            self._weighed = True
        if not self._queued:
            await scheduler.submit_job(self.job, user_role=self._role, user_weight=self._weight)
            self._queued = True

        wait = max(0.0, float(max_wait))
        deadline = time.monotonic() + wait
        refreshed = time.monotonic()
        waiting = False
        try:
            while True:
                utilisation, latencies = await self._telemetry()
                routing = asyncio.ensure_future(self._route(rows, utilisation, latencies))
                try:
                    decision = await asyncio.shield(routing)
                except asyncio.CancelledError:
                    # The caller left while a slot was being taken.
                    await asyncio.shield(self._undo(routing))
                    raise
                if decision.success:
                    replica = self._replicas[decision.backend.id]
                    return Claim(replica=replica, backend_name=decision.backend.name, started=time.perf_counter())
                # Only "full" is worth waiting for; anything else will not change by waiting.
                if not any(s.failed_constraints == ["no_capacity"] for s in decision.all_scores or []):
                    raise NoReplica(decision.reason)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ReplicasBusy(wait)
                if not waiting:
                    scheduler.register_waiter(self.job)
                    waiting = True
                await scheduler.wait_for_capacity(min(POLL_SECONDS, remaining))
                if time.monotonic() - refreshed >= REFRESH_SECONDS:
                    # Every waiter, first in line or not: a copy taken down or
                    # given a new limit while requests wait is seen within seconds.
                    rows, reason = await self._usable()
                    refreshed = time.monotonic()
                    if not rows:
                        raise NoReplica(reason)
                await scheduler.recompute_priority(self.job, role=self._role, weight=self._weight)
                if not scheduler.is_highest_priority_waiter(self.job):
                    # As on the chat path: the highest-priority waiter goes first.
                    await asyncio.sleep(min(YIELD_SECONDS, max(0.0, deadline - time.monotonic())))
        except (NoReplica, ReplicasBusy):
            await self.abandon()
            raise
        except BaseException:
            # A cancelled request (the caller left) or a scheduler fault: the
            # job must not stay in the queue until the GC finds it.
            await asyncio.shield(self.abandon())
            raise
        finally:
            if waiting:
                scheduler.unregister_waiter(self.job)

    async def _route(self, rows: list, utilisation: dict, latencies: dict):
        """One routing decision at a time in this worker, so that each sees the
        slots the ones before it took: the shared count is updated only after
        the decision. Another worker's claim is seen within 0.25 s."""
        scheduler = self._sched()
        async with _claims.setdefault(scheduler, asyncio.Lock()):
            return await scheduler.route_job(
                self.job, rows, self._slot_models(rows), utilisation,
                exclude_backend_ids=set(self._tried), latency_emas=latencies,
            )

    async def _undo(self, routing: "asyncio.Future") -> None:
        """Let a routing decision nobody waits for finish, and give back the
        slot it took, if any. These servers take one or two requests at a time:
        a slot that never comes back blocks a copy."""
        try:
            decision = await routing
            if decision.success:
                self._queued = False
                await self._sched().on_job_failed(self.job, decision.backend.id)
        except Exception:
            logger.exception("upstream_dispatch_release_failed", request_id=self.job.request_id)

    async def succeeded(self, claim: Claim, tokens_used: int) -> None:
        """The replica answered: give the slot back, charge the caller's fair
        share ``tokens_used`` (its estimate when that is 0) and record the
        replica's latency. Bookkeeping never fails a request that has its answer."""
        if claim.released:
            return
        claim.released = True
        self._queued = False
        backend_id = claim.replica.backend_id
        elapsed_ms = (time.perf_counter() - claim.started) * 1000
        try:
            await self._reg().latency_tracker.record_latency(backend_id, elapsed_ms)
        except Exception:
            logger.warning("upstream_dispatch_latency_record_failed", backend_id=backend_id)
        try:
            await self._sched().on_job_completed(self.job, backend_id, max(0, int(tokens_used)) or None)
        except Exception:
            logger.exception("upstream_dispatch_release_failed", backend_id=backend_id)

    async def failed(self, claim: Claim) -> None:
        """The call did not produce an answer: give the slot back and keep this
        replica out of any further claim for this request."""
        if claim.released:
            return
        claim.released = True
        self._queued = False
        backend_id = claim.replica.backend_id
        self._tried.add(backend_id)
        try:
            await self._sched().on_job_failed(self.job, backend_id)
        except Exception:
            logger.exception("upstream_dispatch_release_failed", backend_id=backend_id)

    async def abandon(self) -> None:
        """Take the job out of the queue without a claim (idempotent)."""
        if not self._queued:
            return
        self._queued = False
        try:
            await self._sched().cancel_job(self.job.request_id)
        except Exception:
            logger.warning("upstream_dispatch_cancel_failed", request_id=self.job.request_id)


async def run_on_replicas(
    dispatch: UpstreamDispatch,
    call: Callable[[Replica], Awaitable[Any]],
    *,
    max_wait: float,
    failover: Callable[[BaseException], bool],
    tokens: Callable[[Any], int],
    on_claimed: Optional[Callable[[Claim], Awaitable[None]]] = None,
    hold: bool = False,
) -> tuple[Any, Claim]:
    """Run ``call`` on the best free replica and return (its result, the claim).

    Every claim is released exactly once. A call that raises an exception for
    which ``failover`` is true releases its replica, which is then excluded,
    and the request tries the next one; when none is left, that last exception
    is raised. Any other exception (and a cancellation) is raised at once.
    ``max_wait`` bounds the time spent waiting for free replicas over all
    claims; NoReplica or ReplicasBusy from the first claim are raised as is.
    ``tokens(result)`` is what the caller's fair share is charged.
    ``on_claimed`` runs once a slot is held (e.g. to mark the audit row started).
    ``hold``: the answer is still coming when ``call`` returns (audio), so the
    slot is kept and the caller releases the claim with ``dispatch.succeeded``
    or ``dispatch.failed``."""
    deadline = time.monotonic() + max(0.0, float(max_wait))
    last: Optional[BaseException] = None
    while True:
        try:
            claim = await dispatch.claim(max(0.0, deadline - time.monotonic()))
        except (NoReplica, ReplicasBusy):
            if last is not None:
                raise last
            raise
        try:
            if on_claimed is not None:
                await on_claimed(claim)
            result = await call(claim.replica)
        except Exception as e:
            await asyncio.shield(dispatch.failed(claim))
            if not failover(e):
                raise
            logger.warning(
                "upstream_replica_failover", model=dispatch.job.model, backend_id=claim.replica.backend_id,
                backend_name=claim.backend_name, error_type=type(e).__name__,
                status=getattr(e, "status_code", None),
            )
            last = e
            continue
        except BaseException:
            # Cancelled (the client left, or shutdown): the slot must still come back.
            await asyncio.shield(dispatch.failed(claim))
            raise
        if not hold:
            await asyncio.shield(dispatch.succeeded(claim, tokens(result)))
        return result, claim
