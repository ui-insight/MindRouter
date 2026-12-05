############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_conversation_affinity.py: Conversation affinity routing
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Unit tests for conversation affinity (core/scheduler/affinity.py).

A conversation's next turn goes back to the backend that served its previous
turn (prefix cache), unless that backend is ineligible or has more than
max_skew extra requests in flight.

Covers:
- fingerprint: an agent turn's hashes contain the previous request's whole-
  request hash at the right boundary; keyed per API key, model and secret;
  every part of a message counts; capped boundaries keep the whole-request hash
- config parsing: off unless literally true, malformed fields fall back,
  bounds clamp
- preference: miss / unavailable / busy / hit, skew boundary, order of the rest
- memory: Redis longest-first lookup, malformed values skipped, local fallback
  when Redis is down, local LRU bound and expiry
- Redis helpers: key shape + TTL, fail-open, failures trip the shared breaker
- route_job: off or small prompt or single backend leaves routing untouched
  and never hashes; on, the remembered backend is chosen and the new whole-
  request hash remembered; busy and failover fall back to scoring; an
  affinity error never fails routing; job_routed logs the outcome
- job creation: chat jobs carry a lazy hasher over a copy of the messages
"""

import asyncio
import importlib
import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.core.canonical_schemas import (
    CanonicalChatRequest,
    CanonicalFunctionCall,
    CanonicalMessage,
    CanonicalToolCall,
    ImageBase64Content,
    MessageRole,
    TextContent,
)

_CORE_DIR = Path(__file__).resolve().parents[2] / "core"
_REPO = Path(__file__).resolve().parents[4]


def _spec_load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The pure module, loaded from its file (no scheduler package / db chain).
aff = _spec_load("mr2_affinity_under_test", _CORE_DIR / "scheduler" / "affinity.py")


def _load_rc():
    import backend.app.core.redis_client as pkg_rc
    if hasattr(pkg_rc, "_redis"):
        return pkg_rc
    return _spec_load("mr2_redis_client_affinity", _CORE_DIR / "redis_client.py")


rc = _load_rc()

KEY = b"k" * 32


def _sys(text="You are a coding agent."):
    return CanonicalMessage(role=MessageRole.SYSTEM, content=text)


def _user(text):
    return CanonicalMessage(role=MessageRole.USER, content=text)


def _tool_call_turn(call_id, reasoning="I should list the files first."):
    return CanonicalMessage(
        role=MessageRole.ASSISTANT, content=None, reasoning=reasoning,
        tool_calls=[CanonicalToolCall(id=call_id, function=CanonicalFunctionCall(name="bash", arguments='{"cmd": "ls"}'))],
    )


def _tool_result(call_id, text="a.py b.py"):
    return CanonicalMessage(role=MessageRole.TOOL, content=text, tool_call_id=call_id)


# ===================================================================
# Fingerprint
# ===================================================================


class TestPrefixHashes:
    def test_agent_turn_contains_previous_request_hash(self):
        turn1 = [_sys(), _user("Fix the failing test.")]
        turn2 = turn1 + [_tool_call_turn("c1"), _tool_result("c1")]
        turn3 = turn2 + [_tool_call_turn("c2", "Now read a.py."), _tool_result("c2", "print(1)")]
        h1 = aff.prefix_hashes(7, "m", turn1, key=KEY)
        h2 = aff.prefix_hashes(7, "m", turn2, key=KEY)
        h3 = aff.prefix_hashes(7, "m", turn3, key=KEY)
        assert len(h1) == 2 and len(h2) == 4 and len(h3) == 6
        assert h2[1] == h1[-1]          # turn 2 finds turn 1's whole request
        assert h3[3] == h2[-1]          # turn 3 finds turn 2's
        assert h3[:4] == h2             # shared start, shared hashes

    def test_chat_turn_contains_previous_request_hash(self):
        turn1 = [_user("Hi")]
        turn2 = turn1 + [CanonicalMessage(role=MessageRole.ASSISTANT, content="Hello"), _user("Tell me more")]
        assert aff.prefix_hashes(1, "m", turn2, key=KEY)[0] == aff.prefix_hashes(1, "m", turn1, key=KEY)[-1]

    def test_stable_across_calls_and_equal_objects(self):
        a = [_sys(), _user("x")]
        b = [_sys(), _user("x")]
        assert aff.prefix_hashes(1, "m", a, key=KEY) == aff.prefix_hashes(1, "m", b, key=KEY)

    def test_keyed_by_api_key_model_and_secret(self):
        msgs = [_sys(), _user("same prompt")]
        base = set(aff.prefix_hashes(1, "m", msgs, key=KEY))
        assert base.isdisjoint(aff.prefix_hashes(2, "m", msgs, key=KEY))
        assert base.isdisjoint(aff.prefix_hashes(1, "other", msgs, key=KEY))
        assert base.isdisjoint(aff.prefix_hashes(1, "m", msgs, key=b"z" * 32))

    def test_default_key_comes_from_the_installation_secret(self, monkeypatch):
        msgs = [_user("x")]
        monkeypatch.setattr(aff, "get_settings", lambda: SimpleNamespace(secret_key="one"))
        first = aff.prefix_hashes(1, "m", msgs)
        monkeypatch.setattr(aff, "get_settings", lambda: SimpleNamespace(secret_key="two"))
        assert aff.prefix_hashes(1, "m", msgs) != first

    def test_an_earlier_edit_changes_later_hashes_only(self):
        a = [_sys(), _user("one"), _user("two")]
        b = [_sys(), _user("ONE"), _user("two")]
        ha, hb = aff.prefix_hashes(1, "m", a, key=KEY), aff.prefix_hashes(1, "m", b, key=KEY)
        assert ha[0] == hb[0] and ha[1] != hb[1] and ha[2] != hb[2]

    @pytest.mark.parametrize("variant", [
        lambda: _tool_call_turn("c1", reasoning="different reasoning"),
        lambda: _tool_call_turn("c9"),
        lambda: CanonicalMessage(role=MessageRole.ASSISTANT, content=None, reasoning="I should list the files first.",
                                 tool_calls=[CanonicalToolCall(id="c1", function=CanonicalFunctionCall(name="bash", arguments='{"cmd": "pwd"}'))]),
    ])
    def test_every_part_of_a_message_counts(self, variant):
        same = aff.prefix_hashes(1, "m", [_tool_call_turn("c1")], key=KEY)
        assert aff.prefix_hashes(1, "m", [variant()], key=KEY) != same

    def test_images_count(self):
        def img(data):
            return CanonicalMessage(role=MessageRole.USER, content=[TextContent(text="what is this"), ImageBase64Content(data=data)])
        assert aff.prefix_hashes(1, "m", [img("AAAA")], key=KEY) != aff.prefix_hashes(1, "m", [img("BBBB")], key=KEY)

    def test_plain_dict_messages_hash_too(self):
        out = aff.prefix_hashes(1, "m", [{"role": "user", "content": "x"}], key=KEY)
        assert len(out) == 1 and len(out[0]) == 32

    def test_boundaries_capped_whole_request_hash_kept(self):
        msgs = [_user(f"m{i}") for i in range(aff.MAX_BOUNDARIES + 40)]
        out = aff.prefix_hashes(1, "m", msgs, key=KEY)
        assert len(out) == aff.MAX_BOUNDARIES
        # the oldest kept boundary covers the first 41 messages
        assert out[0] == aff.prefix_hashes(1, "m", msgs[:41], key=KEY)[-1]
        assert out[-2] == aff.prefix_hashes(1, "m", msgs[:-1], key=KEY)[-1]
        # the last one is the whole request: the next turn finds it
        nxt = aff.prefix_hashes(1, "m", msgs + [CanonicalMessage(role=MessageRole.ASSISTANT, content="ok")], key=KEY)
        assert nxt[-2] == out[-1]

    def test_trailing_system_message_hashed_where_the_backend_sees_it(self):
        # Responses API web search appends its system nudge at the end; the
        # translators move system messages to the front, so turn N+1 must
        # still contain turn N's whole-request hash.
        nudge = _sys("Use web_search for current information.")
        turn1 = [_sys(), _user("What happened today?"), nudge]
        turn2 = [_sys(), _user("What happened today?"),
                 CanonicalMessage(role=MessageRole.ASSISTANT, content="Here is the news."),
                 _user("And yesterday?"), nudge]
        h1 = aff.prefix_hashes(1, "m", turn1, key=KEY)
        assert h1[-1] in aff.prefix_hashes(1, "m", turn2, key=KEY)

    def test_backend_order_matches_translators(self):
        msgs = [_user("a"), _sys("s1"), {"role": "assistant", "content": "b"}, {"role": "system", "content": "s2"}]
        ordered = aff.backend_order(msgs)
        assert [getattr(m, "content", None) or m["content"] for m in ordered] == ["s1", "s2", "a", "b"]

    def test_hashes_for_computes_once_and_drops_the_hasher(self):
        calls = []

        def hasher():
            calls.append(1)
            return ["a", "b"]

        job = SimpleNamespace(prefix_hasher=hasher, prefix_hashes=None)
        assert asyncio.run(aff.hashes_for(job)) == ["a", "b"]
        assert asyncio.run(aff.hashes_for(job)) == ["a", "b"]
        assert calls == [1] and job.prefix_hasher is None

    def test_hashes_for_without_hasher(self):
        assert asyncio.run(aff.hashes_for(SimpleNamespace())) == []


# ===================================================================
# Config
# ===================================================================


class TestConfig:
    def test_unset_is_off_with_defaults(self):
        for raw in (None, [], "on", 1):
            cfg = aff.parse_config(raw)
            assert cfg == aff.AffinityConfig()
            assert cfg.enabled is False
            assert (cfg.min_prompt_tokens, cfg.max_skew) == (aff.DEFAULT_MIN_PROMPT_TOKENS, aff.DEFAULT_MAX_SKEW)

    def test_on_only_when_literally_true(self):
        assert aff.parse_config({"enabled": True}).enabled is True
        for v in ("true", 1, "on", None):
            assert aff.parse_config({"enabled": v}).enabled is False

    def test_malformed_fields_fall_back(self):
        cfg = aff.parse_config({"enabled": True, "min_prompt_tokens": "9000", "max_skew": True})
        assert (cfg.min_prompt_tokens, cfg.max_skew) == (aff.DEFAULT_MIN_PROMPT_TOKENS, aff.DEFAULT_MAX_SKEW)

    def test_bounds_clamp(self):
        cfg = aff.parse_config({"min_prompt_tokens": 5, "max_skew": -3})
        assert (cfg.min_prompt_tokens, cfg.max_skew) == (aff.MIN_PROMPT_TOKENS_FLOOR, 0)
        cfg = aff.parse_config({"min_prompt_tokens": 10**12, "max_skew": 10**9})
        assert (cfg.min_prompt_tokens, cfg.max_skew) == (aff.MIN_PROMPT_TOKENS_CEILING, aff.MAX_SKEW_CEILING)

    def test_round_trip(self):
        cfg = aff.AffinityConfig(enabled=True, min_prompt_tokens=20000, max_skew=2)
        assert aff.parse_config(cfg.as_dict()) == cfg

    def test_unreadable_config_is_off_and_cached(self, monkeypatch):
        monkeypatch.setattr(aff, "_config_cache", None)
        failing = MagicMock(side_effect=RuntimeError("db down"))
        monkeypatch.setitem(sys.modules, "backend.app.db.session", SimpleNamespace(get_async_db_context=failing))
        monkeypatch.setitem(sys.modules, "backend.app.db", SimpleNamespace(crud=MagicMock()))
        assert asyncio.run(aff.get_config()) == aff.AffinityConfig()
        assert asyncio.run(aff.get_config()) == aff.AffinityConfig()
        assert failing.call_count == 1  # second read served from the 30 s cache
        aff.reset_config_cache()
        assert aff._config_cache is None

    def test_expired_cache_refreshed_once_under_concurrency(self, monkeypatch):
        monkeypatch.setattr(aff, "_config_cache", None)
        reads = []

        class _Ctx:
            async def __aenter__(self):
                reads.append(1)
                await asyncio.sleep(0.01)  # a slow read: other callers arrive meanwhile
                return object()

            async def __aexit__(self, *exc):
                return False

        crud = SimpleNamespace(get_config_json=AsyncMock(return_value={"enabled": True}))
        monkeypatch.setitem(sys.modules, "backend.app.db.session", SimpleNamespace(get_async_db_context=lambda: _Ctx()))
        monkeypatch.setitem(sys.modules, "backend.app.db", SimpleNamespace(crud=crud))
        monkeypatch.setattr(aff, "_config_lock", asyncio.Lock())

        async def many():
            return await asyncio.gather(*(aff.get_config() for _ in range(20)))

        results = asyncio.run(many())
        assert len(reads) == 1
        assert all(r.enabled for r in results)
        aff.reset_config_cache()


# ===================================================================
# Preference
# ===================================================================


def _score(bid, total=1.0):
    return SimpleNamespace(backend_id=bid, total_score=total)


class TestPrefer:
    def test_miss(self):
        scores = [_score(1), _score(2)]
        out, outcome = aff.prefer(scores, None, {}, 4)
        assert outcome == aff.MISS and out == scores

    def test_unavailable_when_not_eligible_or_absent(self):
        scores = [_score(1), _score(2, total=-1)]
        assert aff.prefer(scores, 2, {}, 4) == (scores, aff.UNAVAILABLE)
        assert aff.prefer(scores, 9, {}, 4) == (scores, aff.UNAVAILABLE)

    def test_hit_moves_remembered_first_keeps_the_rest_in_order(self):
        a, b, c = _score(1), _score(2), _score(3)
        out, outcome = aff.prefer([a, b, c], 3, {1: 0, 2: 0, 3: 2}, 4)
        assert outcome == aff.HIT and out == [c, a, b]

    def test_skew_boundary(self):
        a, b = _score(1), _score(2)
        assert aff.prefer([a, b], 2, {1: 1, 2: 5}, 4)[1] == aff.HIT    # exactly 4 more: allowed
        out, outcome = aff.prefer([a, b], 2, {1: 1, 2: 6}, 4)          # 5 more: too busy
        assert outcome == aff.BUSY and out == [a, b]

    def test_skew_measured_against_least_busy_eligible_only(self):
        a, b, full = _score(1), _score(2), _score(3, total=-1)
        # backend 3 is idle but ineligible (full), so it does not set the floor
        assert aff.prefer([a, b, full], 2, {1: 3, 2: 6, 3: 0}, 4)[1] == aff.HIT

    def test_zero_skew_requires_least_busy(self):
        a, b = _score(1), _score(2)
        assert aff.prefer([a, b], 2, {1: 0, 2: 1}, 0)[1] == aff.BUSY
        assert aff.prefer([a, b], 2, {1: 1, 2: 1}, 0)[1] == aff.HIT


# ===================================================================
# Memory
# ===================================================================


class FakePipeline:
    def __init__(self, redis):
        self.redis, self.ops = redis, []

    def hmget(self, key, fields):
        self.ops.append(("hmget", key, list(fields)))

    def hset(self, key, field, value):
        self.ops.append(("hset", key, field, value))

    def expire(self, key, ttl):
        self.ops.append(("expire", key, ttl))

    async def execute(self):
        out = []
        for op in self.ops:
            if op[0] == "hmget":
                h = self.redis.hashes.get(op[1], {})
                out.append([h.get(f) for f in op[2]])
            elif op[0] == "hset":
                self.redis.hashes.setdefault(op[1], {})[op[2]] = str(op[3])
                out.append(1)
            else:
                self.redis.ttls[op[1]] = op[2]
                out.append(1)
        return out


class FakeRedis:
    """Hashes only, like the affinity helpers use; no per-conversation keys."""

    def __init__(self):
        self.hashes, self.ttls = {}, {}

    def pipeline(self, transaction=False):
        return FakePipeline(self)

    def field(self, h):
        """The stored value for a conversation hash, newest bucket first."""
        for key in rc._aff_bucket_keys():
            if h in self.hashes.get(key, {}):
                return self.hashes[key][h]
        return None


class RaisingRedis:
    def pipeline(self, transaction=False):
        raise RuntimeError("boom")


@pytest.fixture
def fake_rc(monkeypatch):
    r = FakeRedis()
    monkeypatch.setattr(rc, "_redis", r)
    monkeypatch.setattr(rc, "_available", True)
    monkeypatch.setattr(rc, "_adm_down_until", 0.0)
    monkeypatch.setattr(aff, "redis_client", rc)
    aff._local.clear()
    yield r
    aff._local.clear()


@pytest.fixture
def no_redis(monkeypatch):
    monkeypatch.setattr(rc, "_redis", None)
    monkeypatch.setattr(rc, "_available", False)
    monkeypatch.setattr(aff, "redis_client", rc)
    aff._local.clear()
    yield
    aff._local.clear()


class TestMemory:
    def test_remember_then_lookup_longest_first(self, fake_rc):
        asyncio.run(aff.remember("h2", 7))
        asyncio.run(aff.remember("h4", 9))
        assert fake_rc.field("h4") == "9"
        aff._local.clear()  # answers below come from Redis
        assert asyncio.run(aff.lookup(["h1", "h2", "h3", "h4", "h5"])) == 9   # longest earlier prefix
        assert asyncio.run(aff.lookup(["h1", "h2", "h3"])) == 7
        assert asyncio.run(aff.lookup(["x"])) is None
        assert asyncio.run(aff.lookup([])) is None

    def test_malformed_value_skipped(self, fake_rc):
        current = rc._aff_bucket_keys()[0]
        fake_rc.hashes[current] = {"h2": "not-a-number", "h1": "3"}
        aff._local.clear()
        assert asyncio.run(aff.lookup(["h1", "h2"])) == 3

    def test_local_fallback_when_redis_down(self, no_redis):
        asyncio.run(aff.remember("h1", 5))
        assert asyncio.run(aff.lookup(["h0", "h1", "h2"])) == 5

    def test_local_entry_used_when_redis_misses(self, fake_rc):
        aff._local.set("h1", 4, 60)  # written while Redis was down
        assert asyncio.run(aff.lookup(["h1"])) == 4

    def test_local_memory_bounded_and_expires(self, monkeypatch):
        mem = aff._LocalMemory(max_entries=2)
        mem.set("a", 1, 60)
        mem.set("b", 2, 60)
        mem.get("a")             # a is now most recent
        mem.set("c", 3, 60)      # evicts b
        assert (mem.get("a"), mem.get("b"), mem.get("c")) == (1, None, 3)
        now = time.monotonic()
        monkeypatch.setattr(aff.time, "monotonic", lambda: now + 61)
        assert mem.get("a") is None


class TestRedisHelpers:
    def test_bucketed_hashes_and_expiry(self, fake_rc):
        assert asyncio.run(rc.set_affinity("abc", 12)) is True
        current = rc._aff_bucket_keys()[0]
        assert fake_rc.hashes == {current: {"abc": "12"}}
        assert current.startswith("mr:aff:")
        # the bucket outlives the read window, so an entry lives 20 to 30 minutes
        assert fake_rc.ttls[current] > rc._AFF_BUCKET_SECONDS * rc._AFF_BUCKETS
        assert asyncio.run(rc.get_affinity(["zzz", "abc"])) == [None, "12"]
        assert asyncio.run(rc.get_affinity([])) == []

    def test_reads_older_buckets_newest_wins(self, fake_rc):
        newest, middle, oldest = rc._aff_bucket_keys()
        fake_rc.hashes[oldest] = {"a": "1", "b": "1"}
        fake_rc.hashes[middle] = {"b": "2"}
        fake_rc.hashes[newest] = {"c": "3"}
        assert asyncio.run(rc.get_affinity(["a", "b", "c", "d"])) == ["1", "2", "3", None]

    def test_bucket_keys_roll_over(self):
        t = 1_000_000 * rc._AFF_BUCKET_SECONDS
        assert rc._aff_bucket_keys(t)[1] == rc._aff_bucket_keys(t - rc._AFF_BUCKET_SECONDS)[0]
        assert len(set(rc._aff_bucket_keys(t))) == rc._AFF_BUCKETS
        assert rc.AFFINITY_RETENTION_SECONDS >= aff.TTL_SECONDS  # local memory never outlives Redis

    def test_unavailable_fails_open(self, no_redis):
        assert asyncio.run(rc.get_affinity(["a"])) is None
        assert asyncio.run(rc.set_affinity("a", 1)) is False

    def test_errors_fail_open_and_trip_the_shared_breaker(self, monkeypatch):
        monkeypatch.setattr(rc, "_redis", RaisingRedis())
        monkeypatch.setattr(rc, "_available", True)
        monkeypatch.setattr(rc, "_adm_down_until", 0.0)
        assert asyncio.run(rc.get_affinity(["a"])) is None
        assert rc._adm_down_until > time.monotonic()   # admission helpers skip Redis too
        monkeypatch.setattr(rc, "_adm_down_until", 0.0)
        assert asyncio.run(rc.set_affinity("a", 1)) is False
        assert rc._adm_down_until > time.monotonic()

    def test_constant_keyspace_for_the_admission_scan(self, fake_rc):
        # thousands of conversations add no keys beyond the bucket hashes,
        # which the admission snapshot's SCAN would otherwise have to walk
        for i in range(2000):
            asyncio.run(rc.set_affinity(f"h{i}", i % 3))
        assert len(fake_rc.hashes) <= 2  # one bucket, two if the test straddles a boundary
        assert not any(k.startswith(rc._ADM_KEY_PREFIX) for k in fake_rc.hashes)


# ===================================================================
# route_job integration (routing imported with the db chain pre-mocked)
# ===================================================================


@pytest.fixture(scope="module")
def sched():
    """Import routing + policy with the db package chain mocked; restore afterwards."""
    added = []
    for name in ["backend.app.db", "backend.app.db.session", "backend.app.db.models", "backend.app.db.crud"]:
        if name not in sys.modules:
            sys.modules[name] = MagicMock()
            added.append(name)
    before = set(sys.modules)
    routing = importlib.import_module("backend.app.core.scheduler.routing")
    policy = importlib.import_module("backend.app.core.scheduler.policy")
    yield SimpleNamespace(routing=routing, policy=policy, affinity=routing.affinity)
    for name in set(sys.modules) - before:
        sys.modules.pop(name, None)
    for name in added:
        sys.modules.pop(name, None)


class FixedScorer:
    def __init__(self, scores):
        self.scores = scores

    def rank_backends(self, backends, job, backend_models, gpu_utilizations=None, queue_depths=None, latency_emas=None):
        ids = {b.id for b in backends}
        return [s for s in self.scores if s.backend_id in ids]


def _bscore(bid, total):
    return SimpleNamespace(backend_id=bid, backend_name=f"b{bid}", total_score=total, failed_constraints=[])


def _redis_stub(depths):
    return SimpleNamespace(
        get_backend_inflight_snapshot=AsyncMock(return_value=depths),
        incr_backend_inflight=AsyncMock(return_value=1),
        get_affinity=AsyncMock(return_value=None),   # Redis down: worker memory
        set_affinity=AsyncMock(return_value=False),
    )


def _chat_job(messages, tokens=50_000, api_key_id=3, model="google/gemma-4-31b"):
    hasher = MagicMock(side_effect=lambda: sched_mod_affinity.prefix_hashes(api_key_id, model, messages, key=KEY))
    return SimpleNamespace(request_id="r", user_id=1, api_key_id=api_key_id, model=model, priority=0.0,
                           assigned_backend_id=None, estimated_prompt_tokens=tokens,
                           prefix_hasher=hasher, prefix_hashes=None)


sched_mod_affinity = aff  # hashing helper for _chat_job (same function either module)


@pytest.fixture
def env(sched, monkeypatch):
    """A router over backends 1 and 2 (1 scores higher), affinity on, Redis down."""
    a = sched.affinity
    a._local.clear()
    depths = {1: 0, 2: 0}
    stub = _redis_stub(depths)
    monkeypatch.setattr(sched.routing, "redis_client", stub)
    monkeypatch.setattr(a, "redis_client", stub)
    config = {"value": a.AffinityConfig(enabled=True, min_prompt_tokens=8000, max_skew=4)}
    monkeypatch.setattr(a, "get_config", AsyncMock(side_effect=lambda: config["value"]))
    router = sched.routing.BackendRouter()
    router.scorer = FixedScorer([_bscore(1, 100.0), _bscore(2, 90.0)])
    backends = [SimpleNamespace(id=1, name="b1"), SimpleNamespace(id=2, name="b2")]
    yield SimpleNamespace(router=router, backends=backends, depths=depths, config=config, a=a, stub=stub,
                          routing=sched.routing)
    a._local.clear()


def _turns():
    t1 = [_sys(), _user("Refactor the parser.")]
    t2 = t1 + [_tool_call_turn("c1"), _tool_result("c1")]
    return t1, t2


def _route(env, job, exclude=None):
    return asyncio.run(env.router.route_job(job, env.backends, {}, exclude_backend_ids=exclude))


class TestRouteJob:
    def test_next_turn_follows_the_conversation(self, env):
        t1, t2 = _turns()
        # Turn 1 lands on backend 2 (backend 1 busy past the skew for a moment)
        env.router.scorer = FixedScorer([_bscore(2, 100.0), _bscore(1, 90.0)])
        d1 = _route(env, _chat_job(t1))
        assert d1.backend.id == 2 and d1.affinity == env.a.MISS
        # Turn 2: scoring now prefers backend 1, affinity sends it back to 2
        env.router.scorer = FixedScorer([_bscore(1, 100.0), _bscore(2, 90.0)])
        d2 = _route(env, _chat_job(t2))
        assert d2.backend.id == 2 and d2.affinity == env.a.HIT

    def test_other_api_key_does_not_follow(self, env):
        t1, t2 = _turns()
        env.router.scorer = FixedScorer([_bscore(2, 100.0), _bscore(1, 90.0)])
        _route(env, _chat_job(t1, api_key_id=3))
        env.router.scorer = FixedScorer([_bscore(1, 100.0), _bscore(2, 90.0)])
        d = _route(env, _chat_job(t2, api_key_id=4))
        assert d.backend.id == 1 and d.affinity == env.a.MISS

    def test_busy_backend_gives_way(self, env):
        t1, t2 = _turns()
        env.router.scorer = FixedScorer([_bscore(2, 100.0), _bscore(1, 90.0)])
        _route(env, _chat_job(t1))
        env.depths.update({1: 0, 2: 5})
        env.router.scorer = FixedScorer([_bscore(1, 100.0), _bscore(2, 90.0)])
        d = _route(env, _chat_job(t2))
        assert d.backend.id == 1 and d.affinity == env.a.BUSY

    def test_failover_excludes_remembered_and_remembers_the_new_backend(self, env):
        t1, t2 = _turns()
        env.router.scorer = FixedScorer([_bscore(2, 100.0), _bscore(1, 90.0)])
        _route(env, _chat_job(t1))
        job = _chat_job(t2)
        d = _route(env, job, exclude={2})
        assert d.backend.id == 1 and d.affinity == env.a.UNAVAILABLE
        # the next turn follows the failover backend
        t3 = t2 + [_tool_call_turn("c2"), _tool_result("c2")]
        env.router.scorer = FixedScorer([_bscore(2, 100.0), _bscore(1, 90.0)])
        assert _route(env, _chat_job(t3)).backend.id == 1

    def test_writes_whole_request_hash_to_redis(self, env):
        t1, _ = _turns()
        job = _chat_job(t1)
        d = _route(env, job)
        env.stub.set_affinity.assert_awaited_once_with(job.prefix_hashes[-1], d.backend.id)

    @pytest.mark.parametrize("case", ["off", "small", "no_hasher", "all_full"])
    def test_untouched_and_never_hashes(self, env, case):
        t1, _ = _turns()
        job = _chat_job(t1)
        hasher = job.prefix_hasher
        if case == "off":
            env.config["value"] = env.a.AffinityConfig(enabled=False)
        elif case == "small":
            job.estimated_prompt_tokens = 7999
        elif case == "no_hasher":
            job.prefix_hasher = hasher = None
        elif case == "all_full":
            env.router.scorer = FixedScorer([_bscore(1, -1), _bscore(2, -1)])
        d = asyncio.run(env.router.route_job(job, env.backends, {}))
        assert d.affinity is None
        if hasher is not None:
            hasher.assert_not_called()
        env.stub.get_affinity.assert_not_awaited()
        env.stub.set_affinity.assert_not_awaited()
        if case != "all_full":
            assert d.backend.id == 1
        if case in ("off", "small"):
            assert job.prefix_hasher is None  # the messages are released at once
        if case == "all_full":
            assert job.prefix_hasher is hasher  # kept: affinity decides when capacity frees

    def test_single_backend_remembers_without_lookup(self, env):
        t1, _ = _turns()
        job = _chat_job(t1)
        d = asyncio.run(env.router.route_job(job, env.backends[:1], {}))
        assert d.backend.id == 1 and d.affinity is None
        env.stub.get_affinity.assert_not_awaited()
        env.stub.set_affinity.assert_awaited_once_with(job.prefix_hashes[-1], 1)

    def test_turns_served_while_a_backend_was_down_are_followed_after_it_returns(self, env):
        t1, t2 = _turns()
        t3 = t2 + [_tool_call_turn("c2"), _tool_result("c2")]
        # turn 1 on backend 1
        assert _route(env, _chat_job(t1)).backend.id == 1
        # backend 1 restarts: turn 2 can only go to backend 2
        d2 = asyncio.run(env.router.route_job(_chat_job(t2), env.backends[1:], {}))
        assert d2.backend.id == 2
        # backend 1 is back and scores higher; turn 3 follows turn 2 to backend 2
        d3 = _route(env, _chat_job(t3))
        assert d3.backend.id == 2 and d3.affinity == env.a.HIT

    def test_affinity_error_never_fails_routing(self, env, monkeypatch):
        t1, _ = _turns()
        monkeypatch.setattr(env.a, "lookup", AsyncMock(side_effect=RuntimeError("boom")))
        d = _route(env, _chat_job(t1))
        assert d.success and d.backend.id == 1 and d.affinity is None

    def test_remember_error_never_fails_routing(self, env, monkeypatch):
        t1, _ = _turns()
        monkeypatch.setattr(env.a, "remember", AsyncMock(side_effect=RuntimeError("boom")))
        d = _route(env, _chat_job(t1))
        assert d.success and d.backend.id == 1

    def test_job_routed_logs_the_outcome(self, env, monkeypatch):
        t1, _ = _turns()
        log = MagicMock()
        monkeypatch.setattr(env.routing, "logger", log)
        _route(env, _chat_job(t1))
        routed = [c for c in log.info.call_args_list if c.args and c.args[0] == "job_routed"]
        assert routed and routed[-1].kwargs["affinity"] == env.a.MISS

    def test_existing_jobs_without_affinity_fields_unchanged(self, env):
        job = SimpleNamespace(request_id="r", user_id=1, model="m", priority=0.0, assigned_backend_id=None)
        d = _route(env, job)
        assert d.backend.id == 1 and d.affinity is None


# ===================================================================
# Job creation
# ===================================================================


class TestJobCreation:
    def test_chat_job_carries_a_lazy_hasher(self, sched):
        policy = sched.policy.SchedulerPolicy.__new__(sched.policy.SchedulerPolicy)
        msgs = [_sys(), _user("hello there")]
        req = CanonicalChatRequest(model="m", messages=msgs)
        job = policy.create_job_from_chat_request(req, user_id=1, api_key_id=9)
        assert job.prefix_hashes is None and callable(job.prefix_hasher)
        req.messages.append(_user("added after the job was created"))
        out = job.prefix_hasher()
        assert out == sched.affinity.prefix_hashes(9, "m", msgs)
        assert len(out) == 2

    def test_job_fields_excluded_from_repr_and_equality(self):
        from dataclasses import fields
        queue = _spec_load("mr2_queue_affinity", _CORE_DIR / "scheduler" / "queue.py")
        by_name = {f.name: f for f in fields(queue.Job)}
        for name in ("prefix_hasher", "prefix_hashes"):
            assert by_name[name].repr is False and by_name[name].compare is False


# ===================================================================
# Queue release: finished jobs (and the messages a hasher holds) are freed
# ===================================================================


class TestQueueRelease:
    @pytest.fixture
    def q(self):
        queue = _spec_load("mr2_queue_release", _CORE_DIR / "scheduler" / "queue.py")
        return queue

    def _job(self, q, rid, priority=0.0, payload=None):
        job = q.Job(request_id=rid, user_id=1, api_key_id=1, model="m", modality=q.JobModality.CHAT, priority=priority)
        if payload is not None:
            job.prefix_hasher = lambda payload=payload: payload  # stands in for the messages
        return job

    def test_cancel_removes_the_job_from_the_heap(self, q):
        rq = q.RequestQueue()

        async def run():
            for i in range(50):
                await rq.enqueue(self._job(q, f"r{i}", payload=[i]))
            for i in range(50):
                assert await rq.cancel_job(f"r{i}")
            return rq

        asyncio.run(run())
        assert rq._global_queue == [] and rq._job_map == {}

    def test_finished_jobs_are_garbage_collected(self, q):
        import gc
        import weakref
        rq = q.RequestQueue()

        class Payload:
            pass

        refs = []

        async def run():
            for i in range(5):
                p = Payload()
                refs.append(weakref.ref(p))
                await rq.enqueue(self._job(q, f"r{i}", payload=p))
                del p
            for i in range(5):
                await rq.cancel_job(f"r{i}")

        asyncio.run(run())
        gc.collect()
        assert all(r() is None for r in refs)

    def test_order_kept_after_removing_from_the_middle(self, q):
        rq = q.RequestQueue()

        async def run():
            for i, prio in enumerate([5, 1, 9, 3, 7, 2]):
                await rq.enqueue(self._job(q, f"r{i}", priority=prio))
            await rq.cancel_job("r2")   # priority 9
            await rq.cancel_job("r5")   # priority 2
            out = []
            while (job := await rq.dequeue()) is not None:
                out.append(job.priority)
            return out

        assert asyncio.run(run()) == [7, 5, 3, 1]

    def test_cancel_unknown_or_twice(self, q):
        rq = q.RequestQueue()

        async def run():
            await rq.enqueue(self._job(q, "a"))
            return await rq.cancel_job("zzz"), await rq.cancel_job("a"), await rq.cancel_job("a")

        assert asyncio.run(run()) == (False, True, False)
        assert rq._global_queue == []


# ===================================================================
# Admin setting (source contracts: the handler stores, logs, resets)
# ===================================================================


def test_settings_handler_contract():
    src = (_REPO / "backend" / "app" / "dashboard" / "routes.py").read_text()
    start = src.index('action == "set_conversation_affinity"')
    block = src[start:src.index("elif action ==", start + 10)]
    assert "_affinity.CONFIG_KEY" in block and "crud.set_config" in block
    assert "log_admin_action" in block and "settings.set_conversation_affinity" in block
    assert "_affinity.reset_config_cache()" in block
    assert "MIN_PROMPT_TOKENS_FLOOR" in block and "MAX_SKEW_CEILING" in block
    tpl = (_REPO / "backend" / "app" / "dashboard" / "templates" / "admin" / "settings.html").read_text()
    assert 'value="set_conversation_affinity"' in tpl
    for field in ("affinity_enabled", "affinity_min_prompt_tokens", "affinity_max_skew"):
        assert f'name="{field}"' in tpl
