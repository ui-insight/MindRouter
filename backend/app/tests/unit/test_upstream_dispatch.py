############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_upstream_dispatch.py: scheduling Clef and Clairic
#     copies (core/scheduler/upstream_dispatch.py) through
#     the real fair-share scheduler, and the replicas setting
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Scheduled replicas for model-less System One servers.

The scheduler here is the real one (SchedulerPolicy: queue, fair share,
scorer, admission counters); only the database and the registry are stubs.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import backend.app.core.scheduler.routing as routing
from backend.app.core.scheduler import upstream_dispatch as ud
from backend.app.core.scheduler.policy import SchedulerPolicy
from backend.app.core.scheduler.queue import JobModality
from backend.app.db.models import Backend, BackendEngine, BackendStatus

# The redis_client module the router actually uses (see test_redis_admission.py).
rc = routing.redis_client


@pytest.fixture(autouse=True)
def no_redis(monkeypatch):
    """Admission counts are this process's own unless a test shares a fake Redis."""
    monkeypatch.setattr(rc, "_redis", None)
    monkeypatch.setattr(rc, "_available", False)
    monkeypatch.setattr(rc, "_adm_down_until", 0.0)
    monkeypatch.setattr(rc, "_adm_snapshot", None)


class FakeRedis:
    """Just enough Redis for the admission counters (INCR pipeline, DECR-floor Lua, SCAN/MGET)."""

    def __init__(self):
        self.store = {}

    def pipeline(self, transaction=False):
        redis, ops = self, []

        class _Pipe:
            def incr(self, key):
                ops.append(key)

            def expire(self, key, ttl):
                pass

            async def execute(self):
                await asyncio.sleep(0)      # other requests run while Redis answers
                out = []
                for key in ops:
                    redis.store[key] = int(redis.store.get(key, 0)) + 1
                    out.extend([redis.store[key], 1])
                return out

        return _Pipe()

    async def eval(self, script, numkeys, key, *args):
        self.store[key] = max(0, int(self.store.get(key, 0)) - 1)
        return self.store[key]

    async def set(self, key, val, ex=None, nx=False):
        self.store[key] = val
        return True

    async def delete(self, *keys):
        for key in keys:
            self.store.pop(key, None)
        return len(keys)

    async def mget(self, keys):
        return [self.store.get(k) for k in keys]

    async def scan_iter(self, match=None, count=None):
        import fnmatch

        for key in list(self.store):
            if match is None or fnmatch.fnmatch(key, match):
                yield key


def _backend(bid, *, status="healthy", max_concurrent=1, url=None):
    return Backend(
        id=bid, name=f"clairic-{bid}", url=url or f"https://node{bid}:8001", engine=BackendEngine.EXTRACT,
        status=BackendStatus(status), max_concurrent=max_concurrent, current_concurrent=0, priority=0,
        throughput_score=1.0, gpu_memory_gb=None,
    )


def _registry(open_circuits=()):
    reg = MagicMock()
    reg.is_backend_available = AsyncMock(side_effect=lambda bid: bid not in open_circuits)
    reg.get_gpu_utilizations = AsyncMock(return_value={})
    reg.latency_tracker.get_all_latencies = AsyncMock(return_value={})
    reg.latency_tracker.record_latency = AsyncMock()
    return reg


def _dispatch(sched, rows, *, user_id=1, request="r1", registry=None, weight=1.0):
    by_id = {r.id: r for r in rows}

    async def load(ids):
        return [by_id[i] for i in ids if i in by_id]

    return ud.UpstreamDispatch(
        model="extract:clairic", modality=JobModality.EXTRACT,
        replicas=[ud.Replica(r.id, r.url, f"key-{r.id}") for r in rows],
        user=SimpleNamespace(id=user_id), api_key_id=9, request_uuid=request, estimated_tokens=100,
        scheduler=sched, registry=registry or _registry(), load_backends=load,
        weigh_user=AsyncMock(return_value=("", weight)),
    )


async def _queued_ids(sched):
    return {job.request_id for job in await sched.router.queue.get_all_jobs()}


def _depth(sched, backend_id):
    return sched.router._backend_queue_depths.get(backend_id, 0)


class _Down(Exception):
    """A failed call, as the extract and decisions clients raise them."""

    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def _failover(e):
    return isinstance(e, _Down) and e.status_code in (500, 502, 503)


# --------------------------------------------------------------------------
# Which copies are scheduled, dialed directly, or down
# --------------------------------------------------------------------------

class TestPlanServers:
    async def _plan(self, servers, rows, open_circuits=()):
        rows = [(i, u, BackendStatus(s)) for i, u, s in rows]
        return await ud.plan_servers(servers, rows, AsyncMock(side_effect=lambda bid: bid not in open_circuits))

    async def test_an_unregistered_server_is_dialed_directly(self):
        plan = await self._plan([("https://m:8001", "k")], [])
        assert plan.scheduled == () and plan.direct == ud.DirectServer("https://m:8001", "k", None) and plan.usable

    async def test_healthy_registered_copies_are_scheduled(self):
        plan = await self._plan(
            [("https://a:8001", "ka"), ("https://b:8001", "kb"), ("https://c:8001", None)],
            [(21, "https://a:8001", "healthy"), (82, "https://b:8001/", "healthy")],
        )
        assert plan.scheduled == (ud.Replica(21, "https://a:8001", "ka"), ud.Replica(82, "https://b:8001", "kb"))
        assert plan.direct is None              # an unregistered copy is not mixed into a scheduled model

    async def test_down_copies_are_skipped_and_the_first_reason_is_kept(self):
        servers = [("https://a:8001", None), ("https://b:8001", None), ("https://c:8001", None),
                   ("https://d:8001", None)]
        rows = [(1, "https://a:8001", "unhealthy"), (2, "https://b:8001", "disabled"),
                (3, "https://c:8001", "draining"), (4, "https://d:8001", "healthy")]
        plan = await self._plan(servers, rows, open_circuits={4})
        assert not plan.usable and plan.reason == "unhealthy"
        plan = await self._plan(servers[1:], rows, open_circuits={4})
        assert plan.reason == "disabled"
        plan = await self._plan(servers[3:], rows, open_circuits={4})
        assert plan.reason == "circuit open"

    async def test_one_down_copy_leaves_the_others_scheduled(self):
        plan = await self._plan([("https://a:8001", None), ("https://b:8001", None)],
                                [(1, "https://a:8001", "unhealthy"), (2, "https://b:8001", "healthy")])
        assert [r.backend_id for r in plan.scheduled] == [2]

    async def test_a_copy_not_yet_health_checked_is_dialed_with_its_monitor_id(self):
        # The scheduler only takes healthy backends; a just-registered one is dialed as before.
        plan = await self._plan([("https://a:8001", "k")], [(5, "https://a:8001", "unknown")])
        assert plan.scheduled == () and plan.direct == ud.DirectServer("https://a:8001", "k", 5)

    async def test_urls_are_compared_as_servers_not_strings(self):
        plan = await self._plan([("https://Node7.Example.EDU:443/", None)], [(7, "https://node7.example.edu", "healthy")])
        assert [r.backend_id for r in plan.scheduled] == [7]

    async def test_one_server_registered_twice_is_one_replica_the_healthy_row(self):
        plan = await self._plan([("https://a:8001", None)],
                                [(1, "https://a:8001", "unhealthy"), (2, "https://a:8001/", "healthy")])
        assert [r.backend_id for r in plan.scheduled] == [2]

    async def test_a_failed_circuit_lookup_counts_as_available(self):
        plan = await ud.plan_servers([("https://a:8001", None)], [(1, "https://a:8001", BackendStatus.HEALTHY)],
                                     AsyncMock(side_effect=RuntimeError("redis")))
        assert [r.backend_id for r in plan.scheduled] == [1]

    def test_the_failed_lookup_plan_dials_the_first_server(self):
        plan = ud.ServerPlan.unregistered((("https://a:8001", "k"), ("https://b:8001", None)))
        assert plan.direct == ud.DirectServer("https://a:8001", "k", None) and plan.scheduled == ()

    def test_keys_never_appear_in_reprs(self):
        assert "secret" not in repr(ud.Replica(1, "https://a", "secret"))
        assert "secret" not in repr(ud.DirectServer("https://a", "secret", 1))

    async def test_the_registry_reads_the_engines_rows_in_the_callers_session(self):
        from unittest.mock import patch

        from backend.app.core.telemetry import registry as registry_mod
        from backend.app.core.telemetry.registry import BackendRegistry

        reg = MagicMock(is_backend_available=AsyncMock(return_value=True))
        extract_rows = AsyncMock(return_value=[(21, "https://a:8001", BackendStatus.HEALTHY)])
        decision_rows = AsyncMock(return_value=[(78, "https://a:8001", BackendStatus.HEALTHY)])
        with patch.object(registry_mod.crud, "get_extract_servers", extract_rows), \
                patch.object(registry_mod.crud, "get_decision_servers", decision_rows):
            plan = await BackendRegistry.upstream_plan(reg, "extract", [("https://a:8001", None)], "db")
            assert [r.backend_id for r in plan.scheduled] == [21]
            plan = await BackendRegistry.upstream_plan(reg, "decision", [("https://a:8001", None)], "db")
            assert [r.backend_id for r in plan.scheduled] == [78]
        extract_rows.assert_awaited_once_with("db")
        decision_rows.assert_awaited_once_with("db")


# --------------------------------------------------------------------------
# Claims against the real scheduler
# --------------------------------------------------------------------------

class TestClaims:
    async def test_claims_spread_over_copies_and_each_copys_limit_holds(self):
        sched = SchedulerPolicy()
        rows = [_backend(21), _backend(82)]
        c1 = await _dispatch(sched, rows, request="r1").claim(1)
        c2 = await _dispatch(sched, rows, request="r2").claim(1)
        assert {c1.replica.backend_id, c2.replica.backend_id} == {21, 82}
        third = _dispatch(sched, rows, request="r3")
        started = time.monotonic()
        with pytest.raises(ud.ReplicasBusy):
            await third.claim(0.4)
        assert 0.35 <= time.monotonic() - started < 2
        assert "r3" not in await _queued_ids(sched)                 # a refused request leaves no job behind
        assert not sched.router._waiting_jobs

    async def test_the_less_busy_copy_is_chosen(self):
        sched = SchedulerPolicy()
        rows = [_backend(21, max_concurrent=4), _backend(82, max_concurrent=4)]
        first = await _dispatch(sched, rows, request="r1").claim(1)
        second = await _dispatch(sched, rows, request="r2").claim(1)
        assert second.replica.backend_id != first.replica.backend_id

    async def test_a_waiting_request_gets_the_slot_a_completion_frees(self):
        sched = SchedulerPolicy()
        rows = [_backend(21)]
        holder = _dispatch(sched, rows, request="r1")
        held = await holder.claim(1)
        waiter = _dispatch(sched, rows, request="r2")
        task = asyncio.create_task(waiter.claim(5))
        await asyncio.sleep(0.05)
        assert not task.done() and "r2" in await _queued_ids(sched)
        started = time.monotonic()
        await holder.succeeded(held, 10)
        claim = await asyncio.wait_for(task, 2)
        assert claim.replica.backend_id == 21 and time.monotonic() - started < 1

    async def test_the_fairer_waiter_goes_first(self):
        sched = SchedulerPolicy()
        rows = [_backend(21)]
        # User 1 has used a lot recently; user 2 nothing.
        heavy = _dispatch(sched, rows, user_id=1, request="h0")
        await heavy.succeeded(await heavy.claim(1), 1_000_000)
        holder = _dispatch(sched, rows, user_id=3, request="hold")
        held = await holder.claim(1)
        first_in_line = asyncio.create_task(_dispatch(sched, rows, user_id=1, request="h1").claim(5))
        await asyncio.sleep(0.05)
        fresh = asyncio.create_task(_dispatch(sched, rows, user_id=2, request="f1").claim(5))
        await asyncio.sleep(0.05)
        await holder.succeeded(held, 10)
        done, _ = await asyncio.wait({first_in_line, fresh}, return_when=asyncio.FIRST_COMPLETED, timeout=3)
        assert done == {fresh}                                       # queued later, served first
        first_in_line.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_in_line

    async def test_a_release_happens_once(self):
        sched = SchedulerPolicy()
        rows = [_backend(21, max_concurrent=4)]
        other = await _dispatch(sched, rows, request="other").claim(1)
        d = _dispatch(sched, rows, request="r1")
        claim = await d.claim(1)
        assert _depth(sched, 21) == 2
        await d.succeeded(claim, 10)
        await d.succeeded(claim, 10)
        await d.failed(claim)
        assert _depth(sched, 21) == 1 and other.released is False   # the other request's slot is untouched

    async def test_a_failed_copy_is_not_tried_again_for_that_request(self):
        sched = SchedulerPolicy()
        rows = [_backend(21), _backend(82)]
        d = _dispatch(sched, rows)
        first = await d.claim(1)
        await d.failed(first)
        second = await d.claim(1)
        assert second.replica.backend_id != first.replica.backend_id
        assert "r1" in await _queued_ids(sched)                     # queued again while it runs
        await d.failed(second)
        with pytest.raises(ud.NoReplica) as e:
            await d.claim(1)
        assert e.value.reason == "every replica failed this request"
        assert _depth(sched, 21) == _depth(sched, 82) == 0 and "r1" not in await _queued_ids(sched)

    async def test_unusable_copies_are_no_replica_with_the_reason(self):
        sched = SchedulerPolicy()
        with pytest.raises(ud.NoReplica) as e:
            await _dispatch(sched, [_backend(21, status="unhealthy")]).claim(1)
        assert e.value.reason == "unhealthy"
        with pytest.raises(ud.NoReplica) as e:
            await _dispatch(sched, [_backend(21)], registry=_registry(open_circuits={21})).claim(1)
        assert e.value.reason == "circuit open"
        assert not await _queued_ids(sched)

    async def test_a_copy_that_goes_down_while_waiting_ends_the_wait(self, monkeypatch):
        monkeypatch.setattr(ud, "REFRESH_SECONDS", 0.0)
        sched = SchedulerPolicy()
        row = _backend(21)
        holder = _dispatch(sched, [row], request="r1")
        await holder.claim(1)
        waiter = _dispatch(sched, [row], request="r2")
        task = asyncio.create_task(waiter.claim(5))
        await asyncio.sleep(0.05)
        row.status = BackendStatus.UNHEALTHY
        with pytest.raises(ud.NoReplica):
            await asyncio.wait_for(task, 2)
        assert "r2" not in await _queued_ids(sched)

    async def test_a_cancelled_waiter_leaves_the_queue(self):
        sched = SchedulerPolicy()
        rows = [_backend(21)]
        await _dispatch(sched, rows, request="r1").claim(1)
        task = asyncio.create_task(_dispatch(sched, rows, request="r2").claim(5))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert "r2" not in await _queued_ids(sched) and not sched.router._waiting_jobs

    async def test_a_success_charges_the_callers_fair_share_and_records_latency(self):
        sched = SchedulerPolicy()
        reg = _registry()
        d = _dispatch(sched, [_backend(21)], user_id=7, weight=3.0, registry=reg)
        claim = await d.claim(1)
        await d.succeeded(claim, 500)
        state = sched.router.fair_share._user_states[7]
        assert state.weight == 3.0 and state.recent_tokens == 500
        assert reg.latency_tracker.record_latency.await_args.args[0] == 21
        assert _depth(sched, 21) == 0 and not await _queued_ids(sched)

    async def test_bookkeeping_errors_never_fail_a_release(self):
        sched = SchedulerPolicy()
        reg = _registry()
        reg.latency_tracker.record_latency = AsyncMock(side_effect=RuntimeError("redis"))
        d = _dispatch(sched, [_backend(21)], registry=reg)
        await d.succeeded(await d.claim(1), 5)
        assert _depth(sched, 21) == 0

    async def test_the_job_carries_the_namespaced_model_and_the_request_uuid(self):
        d = _dispatch(SchedulerPolicy(), [_backend(21)], request="0b5d7c1e")
        assert d.job.model == "extract:clairic" and d.job.request_id == "0b5d7c1e"
        assert d.job.modality == JobModality.EXTRACT and d.job.estimated_prompt_tokens == 100
        assert ud.job_model("decision", "clef") == "decision:clef" and ud.estimate_tokens("abcd" * 10) == 10


class TestFleetWide:
    async def test_a_copys_limit_holds_across_app_workers(self, monkeypatch):
        # Two schedulers (two uvicorn workers) with separate local counts, one Redis.
        monkeypatch.setattr(rc, "_redis", FakeRedis())
        monkeypatch.setattr(rc, "_available", True)
        worker_a, worker_b = SchedulerPolicy(), SchedulerPolicy()
        rows = [_backend(21)]
        holder = _dispatch(worker_a, rows, request="a1")
        held = await holder.claim(1)
        with pytest.raises(ud.ReplicasBusy):
            await _dispatch(worker_b, rows, request="b1").claim(0.3)
        await holder.succeeded(held, 10)
        claim = await _dispatch(worker_b, rows, request="b2").claim(2)
        assert claim.replica.backend_id == 21

    async def test_requests_at_the_same_moment_do_not_all_take_the_same_place(self, monkeypatch):
        """Also when a place frees and everyone who waits looks at once. Each
        read the count before the first had been added to it."""
        monkeypatch.setattr(rc, "_redis", FakeRedis())
        monkeypatch.setattr(rc, "_available", True)
        sched, rows = SchedulerPolicy(), [_backend(21, max_concurrent=2)]
        now, most = 0, 0

        async def one(i):
            nonlocal now, most
            d = _dispatch(sched, rows, user_id=i, request=f"r{i}")
            claim = await d.claim(10)
            now += 1
            most = max(most, now)
            await asyncio.sleep(0.02)
            now -= 1
            await d.succeeded(claim, 1)

        await asyncio.gather(*[one(i) for i in range(1, 9)])
        assert most == 2 and _depth(sched, 21) == 0


# --------------------------------------------------------------------------
# run_on_replicas: failover and exactly-once release
# --------------------------------------------------------------------------

class TestRunOnReplicas:
    async def test_a_failing_copy_fails_over_to_the_next(self):
        sched = SchedulerPolicy()
        rows = [_backend(21), _backend(82)]
        d = _dispatch(sched, rows)
        calls = []

        async def call(replica):
            calls.append(replica.backend_id)
            if len(calls) == 1:
                raise _Down(502)
            return "answer"

        result, claim = await ud.run_on_replicas(d, call, max_wait=1, failover=_failover, tokens=lambda a: 40)
        assert result == "answer" and len(calls) == 2 and calls[0] != calls[1]
        assert claim.replica.backend_id == calls[1] and d.tried == {calls[0]}
        assert _depth(sched, 21) == _depth(sched, 82) == 0
        assert sched.router.fair_share._user_states[1].recent_tokens == 40

    async def test_with_hold_the_caller_gives_the_slot_back(self):
        """Audio is still being sent when the call returns."""
        sched = SchedulerPolicy()
        d = _dispatch(sched, [_backend(21), _backend(82)])
        calls = []

        async def call(replica):
            calls.append(replica.backend_id)
            if len(calls) == 1:
                raise _Down(502)

        _, claim = await ud.run_on_replicas(d, call, max_wait=1, failover=_failover, tokens=lambda a: 40, hold=True)
        assert (_depth(sched, calls[0]), _depth(sched, calls[1])) == (0, 1)      # a failed one is given back at once
        await d.succeeded(claim, 40)
        assert _depth(sched, calls[1]) == 0 and sched.router.fair_share._user_states[1].recent_tokens == 40

    async def test_when_every_copy_fails_the_last_error_is_raised(self):
        sched = SchedulerPolicy()
        d = _dispatch(sched, [_backend(21), _backend(82)])
        errors = iter([_Down(502), _Down(503)])

        async def call(replica):
            raise next(errors)

        with pytest.raises(_Down) as e:
            await ud.run_on_replicas(d, call, max_wait=1, failover=_failover, tokens=lambda a: 0)
        assert e.value.status_code == 503
        assert _depth(sched, 21) == _depth(sched, 82) == 0 and not await _queued_ids(sched)

    async def test_an_error_that_is_not_the_copys_fault_is_raised_at_once(self):
        sched = SchedulerPolicy()
        d = _dispatch(sched, [_backend(21), _backend(82)])
        call = AsyncMock(side_effect=_Down(504))
        with pytest.raises(_Down):
            await ud.run_on_replicas(d, call, max_wait=1, failover=_failover, tokens=lambda a: 0)
        assert call.await_count == 1 and _depth(sched, 21) == _depth(sched, 82) == 0

    async def test_a_cancelled_call_gives_its_slot_back(self):
        sched = SchedulerPolicy()
        d = _dispatch(sched, [_backend(21)])
        entered = asyncio.Event()

        async def call(replica):
            entered.set()
            await asyncio.sleep(60)

        task = asyncio.create_task(ud.run_on_replicas(d, call, max_wait=1, failover=_failover, tokens=lambda a: 0))
        await entered.wait()
        assert _depth(sched, 21) == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert _depth(sched, 21) == 0 and not await _queued_ids(sched)

    async def test_on_claimed_runs_before_the_call_with_the_claim(self):
        sched = SchedulerPolicy()
        d = _dispatch(sched, [_backend(21)])
        order = []

        async def on_claimed(claim):
            order.append(("claimed", claim.replica.backend_id))

        async def call(replica):
            order.append(("call", replica.backend_id))
            return 1

        await ud.run_on_replicas(d, call, max_wait=1, failover=_failover, tokens=lambda a: 0, on_claimed=on_claimed)
        assert order == [("claimed", 21), ("call", 21)]

    async def test_busy_copies_are_replicas_busy_before_any_call(self):
        sched = SchedulerPolicy()
        rows = [_backend(21)]
        await _dispatch(sched, rows, request="hold").claim(1)
        call = AsyncMock()
        with pytest.raises(ud.ReplicasBusy):
            await ud.run_on_replicas(_dispatch(sched, rows, request="r1"), call, max_wait=0.3,
                                     failover=_failover, tokens=lambda a: 0)
        call.assert_not_awaited()

    async def test_the_wait_budget_covers_every_claim(self):
        # After a failover the next copy is full: the request does not wait a second full budget.
        sched = SchedulerPolicy()
        rows = [_backend(21), _backend(82)]
        await _dispatch(sched, [rows[1]], request="hold").claim(1)          # 82 busy
        started = time.monotonic()

        async def call(replica):
            await asyncio.sleep(0.3)
            raise _Down(502)

        with pytest.raises(_Down):
            await ud.run_on_replicas(_dispatch(sched, rows, request="r1"), call, max_wait=0.5,
                                     failover=_failover, tokens=lambda a: 0)
        assert time.monotonic() - started < 1.2


# --------------------------------------------------------------------------
# The replicas setting
# --------------------------------------------------------------------------

class TestReplicasSetting:
    def test_decisions_and_extract_entries_take_replicas(self):
        from backend.app.services.decisions.upstream import parse_upstreams
        from backend.app.services.extract.upstream import parse_extract_upstreams

        raw = {"m": {"url": "https://a:8001/", "api_key": "ka",
                     "replicas": [{"url": "https://b:8001/", "api_key": "kb"}, {"url": "https://c:8001"}]}}
        for parse in (parse_upstreams, parse_extract_upstreams):
            out, problems = parse(raw)
            assert problems == []
            assert out["m"].servers == (("https://a:8001", "ka"), ("https://b:8001", "kb"), ("https://c:8001", None))
            assert "kb" not in repr(out["m"])
            out, problems = parse({"m": {"url": "https://a:8001"}})
            assert problems == [] and out["m"].servers == (("https://a:8001", None),)

    @pytest.mark.parametrize("replicas, words", [
        ("https://b:8001", "must be a list"),
        (["https://b:8001"], "must be an object"),
        ([{"url": "ftp://b"}], "http(s) URL"),
        ([{"url": "https://b:8001", "model": "x"}], "only url and api_key"),
        ([{"url": "https://b:8001", "api_key": ""}], "non-empty string"),
        ([{"url": "https://A:8001/"}], "already listed"),
        ([{"url": "https://b:8001"}, {"url": "https://b:8001/"}], "already listed"),
        ([{"url": f"https://n{i}:8001"} for i in range(17)], "at most 16"),
    ])
    def test_bad_replicas_are_refused_with_a_reason(self, replicas, words):
        from backend.app.services.decisions.upstream import parse_upstreams
        from backend.app.services.extract.upstream import parse_extract_upstreams

        for parse in (parse_upstreams, parse_extract_upstreams):
            out, problems = parse({"m": {"url": "https://a:8001", "replicas": replicas}})
            assert "m" not in out and len(problems) == 1 and words in problems[0], problems

    def test_replica_keys_are_masked_for_display(self):
        from backend.app.services.decisions.upstream import KEY_PLACEHOLDER, mask_keys

        masked = mask_keys({"m": {"url": "https://a", "api_key": "ka",
                                  "replicas": [{"url": "https://b", "api_key": "kb"}, {"url": "https://c"}]}})
        assert masked["m"]["api_key"] == KEY_PLACEHOLDER
        assert masked["m"]["replicas"] == [{"url": "https://b", "api_key": KEY_PLACEHOLDER}, {"url": "https://c"}]
        assert "kb" not in str(masked)

    def test_placeholders_get_the_key_stored_for_the_same_server(self):
        from backend.app.services.decisions.upstream import KEY_PLACEHOLDER as P
        from backend.app.services.decisions.upstream import restore_keys

        stored = {"m": {"url": "https://a", "api_key": "ka",
                        "replicas": [{"url": "https://b", "api_key": "kb"}, {"url": "https://c", "api_key": "kc"}]}}
        # Reordered, one promoted to the entry's url's place as a replica, one new with its own key.
        submitted = {"m": {"url": "https://a", "api_key": P,
                           "replicas": [{"url": "https://c/", "api_key": P}, {"url": "https://b", "api_key": P},
                                        {"url": "https://d", "api_key": "kd"}]}}
        out, problems = restore_keys(submitted, stored)
        assert problems == []
        assert out["m"]["api_key"] == "ka"
        assert [r["api_key"] for r in out["m"]["replicas"]] == ["kc", "kb", "kd"]
        # The entry's old url, now listed as a replica, keeps its key too.
        out, problems = restore_keys({"m": {"url": "https://b", "api_key": "new",
                                            "replicas": [{"url": "https://a", "api_key": P}]}}, stored)
        assert problems == [] and out["m"]["replicas"][0]["api_key"] == "ka"

    def test_a_placeholder_with_no_stored_key_is_a_problem(self):
        from backend.app.services.decisions.upstream import KEY_PLACEHOLDER as P
        from backend.app.services.decisions.upstream import restore_keys

        stored = {"m": {"url": "https://a", "replicas": [{"url": "https://b"}]}}
        out, problems = restore_keys({"m": {"url": "https://a", "replicas": [{"url": "https://b", "api_key": P}]}},
                                     stored)
        assert "m" not in out and problems == ["m: replica 1 has no stored api_key to keep; enter the key"]
        # A key is never moved to a different server.
        stored = {"m": {"url": "https://a", "api_key": "ka"}}
        out, problems = restore_keys({"m": {"url": "https://a", "replicas": [{"url": "https://z", "api_key": P}]}},
                                     stored)
        assert "m" not in out and problems

    def test_a_scheduled_call_skips_the_per_process_gate(self):
        import inspect

        from backend.app.services.decisions.upstream import SystemOneUpstreamBackend
        from backend.app.services.extract.upstream import ExtractUpstreamBackend

        for method in (SystemOneUpstreamBackend.answer, ExtractUpstreamBackend.extract):
            assert "concurrency: int | None" in inspect.getsource(method)


class TestCancelledWhileTheSlotChangesHands:
    """These servers take one or two requests at a time, so one slot that never
    comes back blocks a copy. The job has left the queue, so the GC cannot
    attribute the slot, and its reset waits for this worker's queue to be empty."""

    @staticmethod
    def _pause(monkeypatch, name):
        """Make a redis_client call wait, so a test can cancel at that point."""
        reached, go = asyncio.Event(), asyncio.Event()

        async def paused(*args, **kwargs):
            reached.set()
            await go.wait()

        monkeypatch.setattr(rc, name, paused)
        return reached, go

    async def test_while_claiming(self, monkeypatch):
        sched, rows = SchedulerPolicy(), [_backend(1)]
        reached, go = self._pause(monkeypatch, "incr_backend_inflight")
        task = asyncio.create_task(_dispatch(sched, rows).claim(1))
        await reached.wait()
        assert _depth(sched, 1) == 1
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()                   # anyio cancels again at every await
        go.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)
        assert _depth(sched, 1) == 0
        assert await _queued_ids(sched) == set()

    @pytest.mark.parametrize("outcome", ["succeeds", "fails"])
    async def test_while_releasing(self, monkeypatch, outcome):
        sched, rows = SchedulerPolicy(), [_backend(1)]
        registry = _registry()
        reached, go = asyncio.Event(), asyncio.Event()
        real_cancel = sched.router.queue.cancel_job

        async def paused(request_id):
            reached.set()
            await go.wait()
            return await real_cancel(request_id)

        monkeypatch.setattr(sched.router.queue, "cancel_job", paused)

        async def call(replica):
            if outcome == "fails":
                raise _Down(422)
            return "answer"

        task = asyncio.create_task(ud.run_on_replicas(
            _dispatch(sched, rows, registry=registry), call, max_wait=1,
            failover=lambda e: False, tokens=lambda r: 5,
        ))
        await reached.wait()
        task.cancel()
        await asyncio.sleep(0)
        go.set()
        with pytest.raises((asyncio.CancelledError, _Down)):
            await task
        await asyncio.sleep(0.05)
        assert _depth(sched, 1) == 0
        assert await _queued_ids(sched) == set()
