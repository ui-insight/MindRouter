############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_redis_admission.py: Redis-shared per-backend admission counters
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Unit tests for fleet-wide max_concurrent admission counters.

Each worker owns its own Redis subkey mr:adm:{backend_id}:{worker_id};
the fleet-wide in-flight count is the sum over all live subkeys.  A dead
worker stops refreshing its TTLs, so its leaked slots self-heal.

Covers:
- incr/decr symmetry on a worker's subkey
- snapshot summing across workers, zero-fill for idle backends,
  foreign/malformed keys ignored
- snapshot micro-cache: SCAN reused within the TTL, per-call projection,
  incr/decr touch-ups keep it honest, failures never cached
- negative-count guard (decr never goes below zero)
- TTL refresh call shape on incr, decr, and reconcile-set
- reconcile set: absolute SET with TTL, delete at zero
- fail-open: unavailable or raising Redis returns None / no-ops
- cooldown breaker: a failure trips a skip window so an outage costs one
  bounded failure per window instead of per-request timeouts
- graceful-shutdown cleanup: clear_backend_inflight deletes only this
  worker's subkeys
- route_job prefers the global snapshot, falls back to local per-worker
  depths when the snapshot is None (routing spec-imported with
  backend.app.db* pre-mocked — see MEMORY.md "Import Chain Gotcha")
- claim/release paths mirror into the shared counter
- release is once per claim: retry-loop release + _fail_request, a
  release then a completion, GC eviction then a late completion; a retry's
  new claim is released normally
- source contracts: GC eviction decrements, phantom reset zeroes,
  maintenance loop reconciles, socket_timeout bounds every command,
  lifespan cleanup ordering, compose stop_grace_period
"""

import fnmatch
import importlib
import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

_CORE_DIR = Path(__file__).resolve().parents[2] / "core"
_ROUTING_PY = _CORE_DIR / "scheduler" / "routing.py"
_PROJECT_ROOT = Path(__file__).resolve().parents[4]


def _load_rc():
    """Resolve the real redis_client module.

    Other test files in this suite stub backend.app.core.* into
    sys.modules at collection time without restoring; if the package
    import yields such an empty stub, spec-load the .py directly.
    """
    import backend.app.core.redis_client as pkg_rc

    if hasattr(pkg_rc, "_redis"):
        return pkg_rc
    spec = importlib.util.spec_from_file_location(
        "mr2_redis_client_under_test", _CORE_DIR / "redis_client.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load_rc()


class FakePipeline:
    """Buffers ops like redis-py's pipeline, replays them on execute()."""

    def __init__(self, redis):
        self.redis = redis
        self.ops = []

    def incr(self, key):
        self.ops.append(("incr", key))

    def expire(self, key, ttl):
        self.ops.append(("expire", key, ttl))

    async def execute(self):
        results = []
        for op in self.ops:
            if op[0] == "incr":
                results.append(await self.redis.incr(op[1]))
            else:
                results.append(await self.redis.expire(op[1], op[2]))
        return results


class FakeRedis:
    """Minimal async Redis: INCR/EXPIRE pipeline, DECR-floor Lua, SCAN/MGET."""

    def __init__(self):
        self.store = {}
        self.ttls = {}
        self.expire_calls = []  # (key, ttl) — TTL call-shape assertions

    def pipeline(self, transaction=False):
        return FakePipeline(self)

    async def incr(self, key):
        self.store[key] = int(self.store.get(key, 0)) + 1
        return self.store[key]

    async def expire(self, key, ttl):
        self.ttls[key] = ttl
        self.expire_calls.append((key, ttl))
        return 1

    async def set(self, key, val, nx=False, ex=None):
        self.store[key] = val
        if ex is not None:
            self.ttls[key] = ex
        return True

    async def delete(self, *keys):
        for key in keys:
            self.store.pop(key, None)
            self.ttls.pop(key, None)
        return len(keys)

    async def eval(self, script, numkeys, key, *args):
        # Only the admission DECR-with-floor script is exercised here
        assert "decr" in script
        v = int(self.store.get(key, 0)) - 1
        if v < 0:
            v = 0
        self.store[key] = v
        await self.expire(key, int(args[0]))
        return v

    async def mget(self, keys):
        return [self.store.get(k) for k in keys]

    async def scan_iter(self, match=None, count=None):
        for key in list(self.store):
            if match is None or fnmatch.fnmatch(key, match):
                yield key


class RaisingRedis:
    """Every operation raises — helpers must fail open, never propagate."""

    def pipeline(self, transaction=False):
        raise RuntimeError("boom")

    async def eval(self, *args, **kwargs):
        raise RuntimeError("boom")

    def scan_iter(self, **kwargs):
        raise RuntimeError("boom")

    async def set(self, *args, **kwargs):
        raise RuntimeError("boom")

    async def delete(self, *args):
        raise RuntimeError("boom")


@pytest.fixture
def fake(monkeypatch):
    r = FakeRedis()
    monkeypatch.setattr(rc, "_redis", r)
    monkeypatch.setattr(rc, "_available", True)
    # Reset breaker + micro-cache state leaked by earlier tests
    monkeypatch.setattr(rc, "_adm_down_until", 0.0)
    monkeypatch.setattr(rc, "_adm_snapshot", None)
    return r


# ===================================================================
# Counter helpers
# ===================================================================


@pytest.mark.asyncio
async def test_incr_decr_symmetry(fake):
    assert await rc.incr_backend_inflight(5, "wA") == 1
    assert await rc.incr_backend_inflight(5, "wA") == 2
    assert await rc.decr_backend_inflight(5, "wA") == 1
    assert await rc.decr_backend_inflight(5, "wA") == 0
    assert fake.store["mr:adm:5:wA"] == 0


@pytest.mark.asyncio
async def test_default_worker_id_is_module_uuid(fake):
    await rc.incr_backend_inflight(3)
    assert f"mr:adm:3:{rc.WORKER_ID}" in fake.store


@pytest.mark.asyncio
async def test_negative_count_guard(fake):
    # Decrement on a missing/expired subkey must floor at zero
    assert await rc.decr_backend_inflight(9, "wA") == 0
    assert await rc.decr_backend_inflight(9, "wA") == 0
    assert fake.store["mr:adm:9:wA"] == 0


@pytest.mark.asyncio
async def test_ttl_refreshed_on_every_touch(fake):
    await rc.incr_backend_inflight(5, "wA")
    assert ("mr:adm:5:wA", rc._ADM_TTL_SECONDS) in fake.expire_calls
    fake.expire_calls.clear()
    await rc.decr_backend_inflight(5, "wA")
    assert ("mr:adm:5:wA", rc._ADM_TTL_SECONDS) in fake.expire_calls
    await rc.set_backend_inflight(5, 2, "wA")
    assert fake.ttls["mr:adm:5:wA"] == rc._ADM_TTL_SECONDS


@pytest.mark.asyncio
async def test_reconcile_set_is_absolute_and_deletes_at_zero(fake):
    await rc.incr_backend_inflight(5, "wA")
    await rc.set_backend_inflight(5, 3, "wA")  # SET, not INCR
    assert fake.store["mr:adm:5:wA"] == 3
    await rc.set_backend_inflight(5, 0, "wA")
    assert "mr:adm:5:wA" not in fake.store


# ===================================================================
# Snapshot
# ===================================================================


@pytest.mark.asyncio
async def test_snapshot_sums_across_workers(fake):
    await rc.incr_backend_inflight(1, "wA")
    await rc.incr_backend_inflight(1, "wA")
    await rc.incr_backend_inflight(1, "wB")
    await rc.incr_backend_inflight(2, "wB")
    snap = await rc.get_backend_inflight_snapshot([1, 2, 3])
    assert snap == {1: 3, 2: 1, 3: 0}


@pytest.mark.asyncio
async def test_snapshot_ignores_foreign_and_malformed_keys(fake):
    fake.store["quota:tokens:1"] = 99
    fake.store["mr:adm:notanint:wA"] = 7
    snap = await rc.get_backend_inflight_snapshot([1])
    assert snap == {1: 0}


# ===================================================================
# Fail-open
# ===================================================================


@pytest.mark.asyncio
async def test_fail_open_when_unavailable(monkeypatch):
    monkeypatch.setattr(rc, "_redis", None)
    monkeypatch.setattr(rc, "_available", False)
    monkeypatch.setattr(rc, "_adm_down_until", 0.0)
    monkeypatch.setattr(rc, "_adm_snapshot", None)
    assert await rc.incr_backend_inflight(1, "wA") is None
    assert await rc.decr_backend_inflight(1, "wA") is None
    assert await rc.get_backend_inflight_snapshot([1]) is None
    await rc.set_backend_inflight(1, 2, "wA")  # no raise


@pytest.mark.asyncio
async def test_fail_open_when_client_raises(monkeypatch):
    monkeypatch.setattr(rc, "_redis", RaisingRedis())
    monkeypatch.setattr(rc, "_available", True)
    monkeypatch.setattr(rc, "_adm_snapshot", None)
    # Reset the breaker before each helper so every one exercises its own
    # raise path rather than the cooldown skip
    monkeypatch.setattr(rc, "_adm_down_until", 0.0)
    assert await rc.incr_backend_inflight(1, "wA") is None
    monkeypatch.setattr(rc, "_adm_down_until", 0.0)
    assert await rc.decr_backend_inflight(1, "wA") is None
    monkeypatch.setattr(rc, "_adm_down_until", 0.0)
    assert await rc.get_backend_inflight_snapshot([1]) is None
    monkeypatch.setattr(rc, "_adm_down_until", 0.0)
    await rc.set_backend_inflight(1, 2, "wA")  # no raise


# ===================================================================
# Cooldown breaker
# ===================================================================


@pytest.mark.asyncio
async def test_failure_trips_cooldown(monkeypatch):
    monkeypatch.setattr(rc, "_redis", RaisingRedis())
    monkeypatch.setattr(rc, "_available", True)
    monkeypatch.setattr(rc, "_adm_down_until", 0.0)
    monkeypatch.setattr(rc, "_adm_snapshot", None)
    assert await rc.incr_backend_inflight(1, "wA") is None
    assert rc._adm_down_until > time.monotonic()


@pytest.mark.asyncio
async def test_cooldown_skips_redis_until_expiry(fake, monkeypatch):
    monkeypatch.setattr(rc, "_adm_down_until", time.monotonic() + 30)
    assert await rc.incr_backend_inflight(1, "wA") is None
    assert await rc.decr_backend_inflight(1, "wA") is None
    assert await rc.get_backend_inflight_snapshot([1]) is None
    await rc.set_backend_inflight(1, 2, "wA")
    assert fake.store == {}  # Redis never touched while tripped
    # Cooldown expired → normal operation resumes
    monkeypatch.setattr(rc, "_adm_down_until", 0.0)
    assert await rc.incr_backend_inflight(1, "wA") == 1


# ===================================================================
# Snapshot micro-cache
# ===================================================================


@pytest.mark.asyncio
async def test_snapshot_micro_cache_reuses_scan(fake):
    await rc.incr_backend_inflight(1, "wA")
    assert await rc.get_backend_inflight_snapshot([1]) == {1: 1}
    # A foreign worker's new slots are invisible within the cache TTL...
    fake.store["mr:adm:1:wB"] = 5
    assert await rc.get_backend_inflight_snapshot([1]) == {1: 1}
    # ...and visible once the cached stamp ages out
    stamp, sums = rc._adm_snapshot
    rc._adm_snapshot = (stamp - rc._ADM_SNAPSHOT_TTL - 1, sums)
    assert await rc.get_backend_inflight_snapshot([1]) == {1: 6}


@pytest.mark.asyncio
async def test_snapshot_projects_cached_sums_per_call(fake):
    await rc.incr_backend_inflight(1, "wA")
    assert await rc.get_backend_inflight_snapshot([1]) == {1: 1}
    # Different backend list within the TTL still zero-fills correctly
    assert await rc.get_backend_inflight_snapshot([1, 2, 3]) == {1: 1, 2: 0, 3: 0}


@pytest.mark.asyncio
async def test_incr_decr_keep_cached_snapshot_honest(fake):
    await rc.incr_backend_inflight(1, "wA")
    assert await rc.get_backend_inflight_snapshot([1]) == {1: 1}  # primes cache
    # This worker's own claims/releases are reflected without a rescan
    await rc.incr_backend_inflight(1, "wA")
    assert await rc.get_backend_inflight_snapshot([1]) == {1: 2}
    await rc.decr_backend_inflight(1, "wA")
    assert await rc.get_backend_inflight_snapshot([1]) == {1: 1}


@pytest.mark.asyncio
async def test_snapshot_failure_not_cached(fake, monkeypatch):
    monkeypatch.setattr(rc, "_redis", RaisingRedis())
    assert await rc.get_backend_inflight_snapshot([1]) is None
    assert rc._adm_snapshot is None  # failures never cached


# ===================================================================
# Graceful-shutdown cleanup
# ===================================================================


@pytest.mark.asyncio
async def test_clear_backend_inflight_deletes_only_own_keys(fake):
    await rc.incr_backend_inflight(1, "wA")
    await rc.incr_backend_inflight(2, "wA")
    await rc.incr_backend_inflight(1, "wB")
    fake.store["quota:tokens:1"] = 99
    await rc.clear_backend_inflight("wA")
    assert "mr:adm:1:wA" not in fake.store
    assert "mr:adm:2:wA" not in fake.store
    assert fake.store["mr:adm:1:wB"] == 1  # other workers untouched
    assert fake.store["quota:tokens:1"] == 99


@pytest.mark.asyncio
async def test_clear_backend_inflight_fail_open(monkeypatch):
    monkeypatch.setattr(rc, "_redis", None)
    monkeypatch.setattr(rc, "_available", False)
    await rc.clear_backend_inflight("wA")  # no raise
    monkeypatch.setattr(rc, "_redis", RaisingRedis())
    monkeypatch.setattr(rc, "_available", True)
    await rc.clear_backend_inflight("wA")  # no raise


# ===================================================================
# Routing integration (spec-imported with backend.app.db* pre-mocked)
# ===================================================================


@pytest.fixture(scope="module")
def routing_mod():
    """Import routing with the db package chain mocked; restore afterwards."""
    added_mocks = []
    for name in [
        "backend.app.db",
        "backend.app.db.session",
        "backend.app.db.models",
        "backend.app.db.crud",
    ]:
        if name not in sys.modules:
            sys.modules[name] = MagicMock()
            added_mocks.append(name)
    before = set(sys.modules)
    mod = importlib.import_module("backend.app.core.scheduler.routing")
    yield mod
    # Drop everything this import pulled in under mocked db so later test
    # files re-import the scheduler chain against the real models
    for name in set(sys.modules) - before:
        sys.modules.pop(name, None)
    for name in added_mocks:
        sys.modules.pop(name, None)


class CaptureScorer:
    """Records the queue_depths route_job passes to the scorer."""

    def __init__(self, scores=None):
        self.captured_depths = None
        self.scores = scores or []

    def rank_backends(self, backends, job, backend_models,
                      gpu_utilizations=None, queue_depths=None,
                      latency_emas=None):
        self.captured_depths = queue_depths
        return self.scores


def _job(**kwargs):
    defaults = dict(
        request_id="r1", user_id=1, model="m", priority=0.0,
        assigned_backend_id=None,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _redis_stub(snapshot):
    return SimpleNamespace(
        get_backend_inflight_snapshot=AsyncMock(return_value=snapshot),
        incr_backend_inflight=AsyncMock(return_value=1),
        decr_backend_inflight=AsyncMock(return_value=0),
        set_backend_inflight=AsyncMock(),
    )


@pytest.mark.asyncio
async def test_route_job_scores_with_global_snapshot(routing_mod, monkeypatch):
    router = routing_mod.BackendRouter()
    router._backend_queue_depths = {7: 3}
    scorer = CaptureScorer()
    router.scorer = scorer
    stub = _redis_stub({7: 5})
    monkeypatch.setattr(routing_mod, "redis_client", stub)

    await router.route_job(_job(), [SimpleNamespace(id=7, name="b7")], {})

    # Fleet-wide count (5) used for the capacity gate, not the local 3
    assert scorer.captured_depths == {7: 5}
    stub.get_backend_inflight_snapshot.assert_awaited_once_with([7])


@pytest.mark.asyncio
async def test_route_job_falls_back_to_local_depths(routing_mod, monkeypatch):
    router = routing_mod.BackendRouter()
    router._backend_queue_depths = {7: 3}
    scorer = CaptureScorer()
    router.scorer = scorer
    monkeypatch.setattr(routing_mod, "redis_client", _redis_stub(None))

    await router.route_job(_job(), [SimpleNamespace(id=7, name="b7")], {})

    # Redis down → today's per-worker semantics
    assert scorer.captured_depths == {7: 3}


@pytest.mark.asyncio
async def test_route_job_claim_mirrors_to_redis(routing_mod, monkeypatch):
    router = routing_mod.BackendRouter()
    score = SimpleNamespace(total_score=1.0, backend_id=7, failed_constraints=[])
    router.scorer = CaptureScorer(scores=[score])
    stub = _redis_stub({7: 0})
    monkeypatch.setattr(routing_mod, "redis_client", stub)

    decision = await router.route_job(
        _job(), [SimpleNamespace(id=7, name="b7")], {}
    )

    assert decision.success
    assert router._backend_queue_depths == {7: 1}  # local always maintained
    stub.incr_backend_inflight.assert_awaited_once_with(7)


@pytest.mark.asyncio
async def test_completion_and_failure_release_redis_slot(routing_mod, monkeypatch):
    router = routing_mod.BackendRouter()
    router.fair_share = SimpleNamespace(on_job_completed=AsyncMock())
    router.queue = SimpleNamespace(cancel_job=AsyncMock(return_value=False))
    router._try_complete_drain = AsyncMock()
    router._backend_queue_depths = {7: 2}
    stub = _redis_stub({})
    monkeypatch.setattr(routing_mod, "redis_client", stub)

    await router.on_job_completed(_job(), 7, tokens_used=100)
    assert router._backend_queue_depths == {7: 1}
    stub.decr_backend_inflight.assert_awaited_once_with(7)

    await router.on_job_failed(_job(), 7)
    assert router._backend_queue_depths == {7: 0}
    assert stub.decr_backend_inflight.await_count == 2
    router._try_complete_drain.assert_awaited_once_with(7)  # only at depth 0


def _release_router(routing_mod, monkeypatch, depths):
    router = routing_mod.BackendRouter()
    router.fair_share = SimpleNamespace(on_job_completed=AsyncMock())
    router.queue = SimpleNamespace(cancel_job=AsyncMock(return_value=False))
    router._try_complete_drain = AsyncMock()
    router._backend_queue_depths = dict(depths)
    stub = _redis_stub({})
    monkeypatch.setattr(routing_mod, "redis_client", stub)
    return router, stub


@pytest.mark.asyncio
async def test_timeout_then_fail_request_releases_once(routing_mod, monkeypatch):
    # The 504 path: the retry loop releases on the attempt timeout and
    # raises; the caller's _fail_request releases again. Only the first
    # counts, or each timeout lets one more request past max_concurrent.
    router, stub = _release_router(routing_mod, monkeypatch, {77: 64})
    job = _job()

    await router.on_job_failed(job, 77)   # _proxy_with_retry
    await router.on_job_failed(job, 77)   # _fail_request

    assert router._backend_queue_depths == {77: 63}
    stub.decr_backend_inflight.assert_awaited_once_with(77)
    assert job.slot_released is True
    assert router.queue.cancel_job.await_count == 2  # queue removal still idempotent


@pytest.mark.asyncio
async def test_completion_after_release_does_not_release_again(routing_mod, monkeypatch):
    router, stub = _release_router(routing_mod, monkeypatch, {7: 3})
    job = _job()

    await router.on_job_failed(job, 7)
    await router.on_job_completed(job, 7, tokens_used=10)

    assert router._backend_queue_depths == {7: 2}
    stub.decr_backend_inflight.assert_awaited_once_with(7)
    router.fair_share.on_job_completed.assert_awaited_once()  # usage still counted


@pytest.mark.asyncio
async def test_retry_claim_owes_a_new_release(routing_mod, monkeypatch):
    # Attempt 1 fails and releases; attempt 2 claims again through
    # route_job and must be released normally when it ends.
    router, stub = _release_router(routing_mod, monkeypatch, {7: 0})
    score = SimpleNamespace(total_score=1.0, backend_id=7, failed_constraints=[])
    router.scorer = CaptureScorer(scores=[score])
    job = _job()
    backends = [SimpleNamespace(id=7, name="b7")]

    await router.route_job(job, backends, {})
    await router.on_job_failed(job, 7)            # attempt 1 released
    assert job.slot_released is True
    await router.route_job(job, backends, {})     # attempt 2 claims
    assert job.slot_released is False
    await router.on_job_completed(job, 7, tokens_used=5)

    assert router._backend_queue_depths == {7: 0}
    assert stub.incr_backend_inflight.await_count == 2
    assert stub.decr_backend_inflight.await_count == 2


@pytest.mark.asyncio
async def test_burst_of_timeouts_keeps_the_count_true(routing_mod, monkeypatch):
    # 64 in flight, 30 of them time out: the count must read 34, not 4.
    router, stub = _release_router(routing_mod, monkeypatch, {77: 64})
    for i in range(30):
        job = _job(request_id=f"r{i}")
        await router.on_job_failed(job, 77)
        await router.on_job_failed(job, 77)
    assert router._backend_queue_depths == {77: 34}
    assert stub.decr_backend_inflight.await_count == 30


@pytest.mark.asyncio
async def test_gc_eviction_then_late_completion_releases_once(routing_mod, monkeypatch):
    from datetime import datetime, timedelta, timezone

    router, stub = _release_router(routing_mod, monkeypatch, {7: 2})
    old = _job(
        assigned_backend_id=7,
        time_submitted=datetime.now(timezone.utc) - timedelta(hours=3),
    )
    router.queue = SimpleNamespace(
        get_all_jobs=AsyncMock(side_effect=[[old], [object()]]),
        cancel_job=AsyncMock(return_value=True),
    )
    settings = SimpleNamespace(
        backend_request_timeout=60, backend_request_timeout_per_attempt=60,
        backend_retry_max_attempts=3, backend_stream_idle_timeout=600,
    )
    import backend.app.settings as settings_mod
    monkeypatch.setattr(settings_mod, "get_settings", lambda: settings)

    await router._gc_stale_jobs()                  # evicts, releases
    await router.on_job_completed(old, 7, tokens_used=1)  # still finished later

    assert router._backend_queue_depths == {7: 1}
    stub.decr_backend_inflight.assert_awaited_once_with(7)


def test_job_dataclass_defaults_slot_not_released():
    from backend.app.core.scheduler.queue import Job, JobModality

    job = Job(request_id="r", user_id=1, api_key_id=1, model="m",
              modality=JobModality.CHAT)
    assert job.slot_released is False


# ===================================================================
# Source contracts: GC eviction + maintenance-loop reconcile
# ===================================================================


def test_gc_and_reconcile_source_contract():
    src = _ROUTING_PY.read_text()
    gc = src.split("async def _gc_stale_jobs")[1]
    # Stale-job eviction releases the shared slot
    assert "decr_backend_inflight" in gc
    # Phantom-depth reset zeroes this worker's shared counters
    assert "set_backend_inflight" in gc
    loop = src.split("async def _maintenance_loop")[1].split("async def ")[0]
    # 30s reconcile: absolute SET of local in-flight counts (TTL refresh)
    assert "set_backend_inflight" in loop


def test_socket_timeout_bounds_every_command():
    # A wedged Redis must raise (fail open) rather than block routing forever;
    # socket_timeout is the only mechanism that bounds established-connection
    # reads (socket_connect_timeout only bounds connects).
    src = (_CORE_DIR / "redis_client.py").read_text()
    init = src.split("async def init_redis")[1].split("async def ")[0]
    assert "socket_timeout=2" in init
    assert "socket_connect_timeout=2" in init


def test_lifespan_clears_admission_slots_before_close():
    # Graceful shutdown must delete this worker's mr:adm subkeys BEFORE
    # close_redis flips _available (after which the helper no-ops), so
    # replacement workers don't see phantom slots for the 90s TTL.
    src = (_PROJECT_ROOT / "backend" / "app" / "main.py").read_text()
    assert src.index("await clear_backend_inflight()") < src.index("await close_redis()")


def test_compose_stop_grace_period_exceeds_uvicorn_timeout():
    # Docker's default 10s SIGKILL would fire before uvicorn's 60s graceful
    # shutdown, so the lifespan cleanup would never run on a busy deploy.
    compose = (_PROJECT_ROOT / "docker-compose.yml").read_text()
    assert "stop_grace_period: 75s" in compose
    prod = (_PROJECT_ROOT / "docker-compose.prod.yml").read_text()
    assert "stop_grace_period" in prod
