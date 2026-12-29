############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_rate_limit_fallback.py: bounded in-memory RPM fallback
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Unit tests for check_rpm, and the F38 fix: it must not fail fully open when
Redis is unavailable.

Covers:
- InMemoryRateLimiter fixed-window semantics: Nth request denied within
  the window, counts include the request when allowed, window resets after
  it elapses.
- several limits at once: counted against all of them or against none.
- LRU memory bound: distinct identities never exceed max_keys.
- check_rpm healthy path: when Redis answers, the in-memory limiter is
  never consulted.
- check_rpm degraded path: Redis unavailable + fallback enabled routes to
  the in-memory limiter and enforces the limit.
- gating: fallback disabled preserves the historical fully-open behaviour.
- the script Redis runs, against a real Redis when there is one.
"""

import asyncio
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

_CORE_DIR = Path(__file__).resolve().parents[2] / "core"

# rate_limits.py is self-contained (stdlib only) so a plain import is safe
# and gives us the SAME module instance check_rpm's fallback imports.
from backend.app.security.rate_limits import (  # noqa: E402
    InMemoryRateLimiter,
    reset_local_limiter,
)


def _load_rc():
    """Resolve the real redis_client module, dodging sibling sys.modules
    stubs (see MEMORY.md "Import Chain Gotcha")."""
    import backend.app.core.redis_client as pkg_rc

    if hasattr(pkg_rc, "check_rpm"):
        return pkg_rc
    spec = importlib.util.spec_from_file_location(
        "mr2_redis_client_rpm_under_test", _CORE_DIR / "redis_client.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load_rc()


@pytest.fixture(autouse=True)
def _clean_limiter():
    reset_local_limiter()
    yield
    reset_local_limiter()


# ── InMemoryRateLimiter unit semantics ────────────────────────────────


def test_window_allows_up_to_limit_then_denies():
    lim = InMemoryRateLimiter(window_seconds=60)
    t = 1000.0
    # limit=3: three allowed, fourth denied.
    assert lim.check([("user:1", 3)], now=t) == (True, [(1, 60)])
    assert lim.check([("user:1", 3)], now=t + 10) == (True, [(2, 50)])
    assert lim.check([("user:1", 3)], now=t + 10.5) == (True, [(3, 50)])  # rounded up
    # Denied: the count excludes this request.
    assert lim.check([("user:1", 3)], now=t + 20) == (False, [(3, 40)])
    assert lim.check([("user:1", 3)], now=t + 59.9) == (False, [(3, 1)])


def test_window_resets_after_it_elapses():
    lim = InMemoryRateLimiter(window_seconds=60)
    assert lim.check([("user:1", 1)], now=1000.0)[0]
    assert not lim.check([("user:1", 1)], now=1030.0)[0]  # same window
    # A full window later the counter resets.
    assert lim.check([("user:1", 1)], now=1061.0) == (True, [(1, 60)])


def test_distinct_identities_are_independent():
    lim = InMemoryRateLimiter(window_seconds=60)
    assert lim.check([("user:1", 1)], now=1000.0)[0]
    assert lim.check([("user:2", 1)], now=1000.0)[0]
    assert not lim.check([("user:1", 1)], now=1000.0)[0]


def test_a_request_is_counted_against_every_limit_or_none():
    lim = InMemoryRateLimiter(window_seconds=60)
    both = [("user:1", 5), ("user:1:model:big", 1)]
    assert lim.check(both, now=1000.0) == (True, [(1, 60), (1, 60)])
    assert lim.check(both, now=1010.0) == (False, [(1, 50), (1, 50)])
    assert lim.check(both, now=1010.0) == (False, [(1, 50), (1, 50)])  # the first one did not move
    assert lim.check(both[:1], now=1010.0) == (True, [(2, 50)])


def test_memory_bound_evicts_oldest_keys():
    lim = InMemoryRateLimiter(window_seconds=600, max_keys=100)
    t = 5000.0
    for i in range(250):
        # distinct times so LRU order is well-defined and windows stay live
        lim.check([(f"user:{i}", 5)], now=t + i * 0.001)
    assert len(lim._buckets) <= 100
    # The oldest identity was evicted; a fresh window starts on next touch.
    assert lim.check([("user:0", 5)], now=t + 1.0) == (True, [(1, 600)])


def test_expired_windows_are_pruned():
    lim = InMemoryRateLimiter(window_seconds=60, max_keys=100)
    for i in range(50):
        lim.check([(f"user:{i}", 5)], now=1000.0)
    assert len(lim._buckets) == 50
    # Touching a new key well past the window prunes all the stale ones.
    lim.check([("user:new", 5)], now=2000.0)
    assert len(lim._buckets) == 1


# ── check_rpm wiring ──────────────────────────────────────────────────


class _FakeRedis:
    """Answers check_rpm's script like Redis: a flat list of integers."""

    def __init__(self, reply=None):
        self.reply, self.calls = reply, []

    async def eval(self, script, numkeys, *args):
        self.calls.append((numkeys, args))
        if self.reply is None:
            raise RuntimeError("redis exploded")
        return self.reply


@pytest.fixture
def local(monkeypatch):
    """Redis is down, and the in-process fallback is on."""
    monkeypatch.setattr(rc, "_available", False)
    monkeypatch.setattr(rc, "_redis", None)
    monkeypatch.setattr(rc, "get_settings", lambda: SimpleNamespace(rate_limit_local_fallback=True))


@pytest.mark.asyncio
async def test_healthy_path_uses_redis_not_local(monkeypatch):
    """When Redis answers, the in-memory limiter stays untouched."""
    redis = _FakeRedis([0, 9, 12, 2, 40])
    monkeypatch.setattr(rc, "_available", True)
    monkeypatch.setattr(rc, "_redis", redis)
    assert await rc.check_rpm([("user:7", 60), ("user:7:model:big", 2)]) == (False, [(9, 12), (2, 40)])
    assert redis.calls == [(2, ("rpm:user:7", "rpm:user:7:model:big", 60, 2, 60))]
    from backend.app.security.rate_limits import _limiter

    assert not _limiter._buckets


@pytest.mark.asyncio
async def test_nothing_to_check_is_always_allowed(local):
    assert await rc.check_rpm([]) == (True, [])


@pytest.mark.asyncio
async def test_redis_down_falls_back_and_enforces(local):
    """Redis unavailable + fallback on -> local limiter denies the Nth."""
    assert [(await rc.check_rpm([("user:99", 3)]))[0] for _ in range(4)] == [True, True, True, False]


@pytest.mark.asyncio
async def test_redis_exception_falls_back(local, monkeypatch):
    """A raising Redis op also routes to the local limiter."""
    monkeypatch.setattr(rc, "_available", True)
    monkeypatch.setattr(rc, "_redis", _FakeRedis())
    assert [(await rc.check_rpm([("user:5", 2)]))[0] for _ in range(3)] == [True, True, False]


@pytest.mark.asyncio
async def test_fallback_disabled_preserves_fail_open(local, monkeypatch):
    """With the gate off, behaviour is the historical fully-open path."""
    monkeypatch.setattr(rc, "get_settings", lambda: SimpleNamespace(rate_limit_local_fallback=False))
    for _ in range(20):
        assert await rc.check_rpm([("user:1", 3), ("user:1:model:m", 1)]) == (True, [(0, 0), (0, 0)])


@pytest.mark.asyncio
async def test_fallback_default_on_when_setting_absent(local, monkeypatch):
    """If the setting is not yet present, getattr defaults to enabled."""
    monkeypatch.setattr(rc, "get_settings", lambda: SimpleNamespace())
    assert [(await rc.check_rpm([("user:42", 1)]))[0] for _ in range(2)] == [True, False]


# ── The script, on a real Redis ───────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.skipif(not os.environ.get("MINDROUTER_TEST_REDIS_URL"),
                    reason="set MINDROUTER_TEST_REDIS_URL to run the Lua script against a real Redis")
async def test_the_script_against_a_real_redis(monkeypatch):
    import redis.asyncio as aioredis

    redis = aioredis.from_url(os.environ["MINDROUTER_TEST_REDIS_URL"], decode_responses=True)
    monkeypatch.setattr(rc, "_available", True)
    monkeypatch.setattr(rc, "_redis", redis)
    # A script error must fail the test, not be hidden by the fallback.
    monkeypatch.setattr(rc, "_rpm_fallback", lambda limits: pytest.fail("the script failed"))
    keys = ["test:rpm:1", "test:rpm:1:big", "test:rpm:2", "test:rpm:2:big"]
    stored = ["rpm:" + key for key in keys]
    await redis.delete(*stored)
    try:
        both = [(keys[0], 5), (keys[1], 2)]
        assert await rc.check_rpm(both) == (True, [(1, 60), (1, 60)])
        assert (await rc.check_rpm(both))[0]
        for _ in range(3):
            allowed, counts = await rc.check_rpm(both)
            assert not allowed and [c for c, _ in counts] == [2, 2]  # refused: neither moved
        assert (await rc.check_rpm(both[:1]))[1][0][0] == 3
        assert await redis.get(stored[1]) == "2"

        # A window starts with its first request; later ones do not renew it.
        await redis.expire(stored[0], 20)
        allowed, counts = await rc.check_rpm(both)
        assert not allowed and counts[0][1] <= 20 and counts[1][1] > 30
        await rc.check_rpm(both[:1])
        assert await redis.ttl(stored[0]) <= 20
        # Rounded up: whoever waits that long finds the window over.
        for left, told in ((2400, 3), (1050, 2), (900, 1)):
            await redis.pexpire(stored[1], left)
            assert (await rc.check_rpm(both))[1][1] == (2, told)
        # A counter that lost its expiry gets one, or it would lock its owner out for good.
        await redis.persist(stored[1])
        assert (await rc.check_rpm(both))[1][1] == (2, 60)
        assert 0 < await redis.ttl(stored[1]) <= 60

        # Many at once: as many as the lower limit, and only those are counted.
        many = [(keys[2], 50), (keys[3], 7)]
        results = await asyncio.gather(*[rc.check_rpm(many) for _ in range(40)])
        assert sum(allowed for allowed, _ in results) == 7
        assert await redis.mget(stored[2:]) == ["7", "7"]
    finally:
        await redis.delete(*stored)
        await redis.aclose()
