############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_clairic_prefix_reuse.py: Unit tests for the shared-
# prefix reuse path of the Clairic service
# (clairic_service/prefix_reuse.py). Must pass with NO gpu
# and NO torch: the planning helpers are pure Python, the
# GPU path is replaced, and install() gets stand-in modules.
#
# Covers: which AR calls are eligible (same prepared media
# in every pass, a shared prefix that holds every image
# token, a token after it, known arguments only), the decode
# chunking and length grouping, the runtime's generation
# groups, dispatch (ineligible -> runtime unchanged; error
# -> runtime rerun, logged by type only; cancellation
# propagates), install() refusing to touch an engine that
# lacks anything it needs, and the service's config and
# /health wiring.
#
############################################################

"""Unit tests for the Clairic service's shared-prefix reuse."""

import logging
import sys
import threading
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from clairic_service import prefix_reuse, server  # noqa: E402
from clairic_service.prefix_reuse import (  # noqa: E402
    PrefixReuse,
    common_prefix_length,
    decode_chunks,
    generation_groups,
    rows_by_length,
    shared_media_prefix,
)

IMAGE = 9            # the image placeholder token in these tests
SECRET = "SECRET-STATE-TEXT"


def identity(media):
    """Stand-in for clairic_runtime.media._media_identity."""
    if media is None:
        return ("text",)
    if isinstance(media, list) and media and all(isinstance(m, dict) and "digest" in m for m in media):
        return ("prepared", tuple(m["digest"] for m in media))
    return ("opaque", id(media))


def make_call(prefix_len=300, suffixes=((1, 2, 3), (4, 5, 6, 7)), media=None, **extra):
    prefix = [1, 2, IMAGE, IMAGE, IMAGE] + [7] * (prefix_len - 5)
    sequences = [prefix + list(s) for s in suffixes]
    shared_media = media if media is not None else [{"digest": "page-1"}]
    kwargs = {"input_ids": sequences, "image_data": [shared_media] * len(sequences),
              "sampling_params": [{"temperature": 0, "max_new_tokens": 8}] * len(sequences),
              "rid": [f"ar-{i}" for i in range(len(sequences))], "token_ids_logprob": [11],
              "cache_salt": ["s"] * len(sequences), "return_logprob": True, "logprob_start_len": -1}
    kwargs.update(extra)
    return kwargs


# --- planning ------------------------------------------------------------------------------------

def test_common_prefix_length():
    assert common_prefix_length([]) == 0
    assert common_prefix_length([[1, 2, 3], [1, 2, 4], [1, 2, 3, 5]]) == 2
    assert common_prefix_length([[1, 2], [1, 2]]) == 2
    assert common_prefix_length([[1, 2, 3], [1, 2]]) == 2
    assert common_prefix_length([[5], [6]]) == 0


def test_an_image_call_with_a_shared_prefix_is_eligible():
    # The first suffix token differs (1 vs 4), so the shared prefix is exactly the 300 tokens.
    assert shared_media_prefix(make_call(), IMAGE, identity, min_prefix=256) == 300


def test_text_calls_are_left_to_the_runtime():
    call = make_call()
    call["image_data"] = None
    assert shared_media_prefix(call, IMAGE, identity) is None
    call["image_data"] = [None, None]
    assert shared_media_prefix(call, IMAGE, identity) is None


@pytest.mark.parametrize("change", [
    "single", "different_media", "opaque_media", "short_prefix", "image_after_prefix",
    "no_image_in_prefix", "no_token_after_prefix", "unknown_argument", "params_length", "rid_length",
    "identity_raises", "not_lists",
])
def test_ineligible_calls(change):
    call = make_call()
    use_identity = identity
    if change == "single":
        call = make_call(suffixes=((1, 2, 3),))
    elif change == "different_media":
        call["image_data"] = [[{"digest": "page-1"}], [{"digest": "page-2"}]]
    elif change == "opaque_media":
        call["image_data"] = [["raw"], ["raw"]]
    elif change == "short_prefix":
        call = make_call(prefix_len=100)
    elif change == "image_after_prefix":
        call = make_call(suffixes=((1, IMAGE), (4, 5)))
    elif change == "no_image_in_prefix":
        call["input_ids"] = [[7] * 300 + [1], [7] * 300 + [2]]
    elif change == "no_token_after_prefix":
        prefix = call["input_ids"][0][:300]
        call["input_ids"] = [list(prefix), prefix + [4]]
    elif change == "unknown_argument":
        call["new_runtime_option"] = True
    elif change == "params_length":
        call["sampling_params"] = call["sampling_params"][:1]
    elif change == "rid_length":
        call["rid"] = ["only-one"]
    elif change == "identity_raises":
        def use_identity(media):
            raise TypeError("odd media")
    elif change == "not_lists":
        call["input_ids"] = [tuple(s) for s in call["input_ids"]]
    assert shared_media_prefix(call, IMAGE, use_identity, min_prefix=256) is None


def test_decode_chunks_respects_batch_size_and_kv_budget():
    lengths = [100] * 10
    assert decode_chunks(range(10), lengths, batch_size=4, kv_token_budget=10_000) == [
        [0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    # 3 rows x 100 tokens fits a 300-token budget; the fourth starts a new chunk.
    assert decode_chunks(range(10), lengths, batch_size=32, kv_token_budget=300) == [
        [0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
    # The longest prompt sets the width; a row larger than the budget still runs, alone.
    assert decode_chunks([0, 1, 2], [10, 500, 10], batch_size=32, kv_token_budget=400) == [[0], [1], [2]]
    assert decode_chunks([], [], batch_size=4, kv_token_budget=100) == []


def test_rows_by_length():
    assert rows_by_length([5, 7, 5, 9, 7]) == {5: [0, 2], 7: [1, 4], 9: [3]}


def test_generation_groups_match_the_runtime():
    params = [{"max_new_tokens": 8}, {"max_new_tokens": 8, "stop_token_ids": [3]},
              {"max_new_tokens": 8}, {"temperature": 0}]
    assert generation_groups(params, eos=2) == {(8, (2,)): [0, 2], (8, (3,)): [1], (256, (2,)): [3]}
    with pytest.raises(ValueError):
        generation_groups([{"temperature": 0.7}], eos=2)


# --- dispatch ------------------------------------------------------------------------------------

class FakeEngine:
    image_token = IMAGE

    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return ["runtime"] * len(kwargs["input_ids"])


def make_reuse(shared_result=None, shared_error=None):
    engine = FakeEngine()
    reuse = PrefixReuse(engine, engine.generate, identity, min_prefix=256)
    seen = []

    def fake_shared(shared, **kwargs):
        seen.append(shared)
        if shared_error is not None:
            raise shared_error
        return shared_result if shared_result is not None else ["reused"] * len(kwargs["input_ids"])

    reuse._generate_shared = fake_shared
    return engine, reuse, seen


def test_ineligible_calls_reach_the_runtime_unchanged():
    engine, reuse, seen = make_reuse()
    call = make_call()
    call["image_data"] = None
    assert reuse.generate(**call) == ["runtime", "runtime"]
    assert engine.calls == [call] and seen == []
    assert reuse.stats() == {"enabled": True, "calls_reused": 0, "calls_passed_through": 1,
                             "fallbacks": 0, "prefill_tokens_saved": 0}


def test_eligible_calls_take_the_reuse_path():
    engine, reuse, seen = make_reuse()
    assert reuse.generate(**make_call()) == ["reused", "reused"]
    assert engine.calls == [] and seen == [300]
    stats = reuse.stats()
    assert stats["calls_reused"] == 1 and stats["prefill_tokens_saved"] == 300


def test_an_error_on_the_reuse_path_reruns_on_the_runtime_and_logs_only_its_type(caplog):
    engine, reuse, _ = make_reuse(shared_error=RuntimeError(f"bad shape near {SECRET}"))
    with caplog.at_level(logging.WARNING, logger="clairic_service"):
        assert reuse.generate(**make_call()) == ["runtime", "runtime"]
    assert len(engine.calls) == 1 and reuse.stats()["fallbacks"] == 1
    assert "error_type=RuntimeError" in caplog.text and SECRET not in caplog.text


def test_cancellation_propagates_instead_of_falling_back():
    cancelled = threading.Event()
    cancelled.set()
    engine, reuse, _ = make_reuse(shared_error=RuntimeError("Inference cancelled"))
    with pytest.raises(RuntimeError):
        reuse.generate(**make_call(_cancelled=cancelled))
    assert engine.calls == [] and reuse.stats()["fallbacks"] == 0


# --- install -------------------------------------------------------------------------------------

def _fake_runtime_modules(monkeypatch, native_names=("_ConstrainedScores", "_CancellationCriteria")):
    runtime = types.ModuleType("clairic_runtime")
    native = types.ModuleType("clairic_runtime.native")
    for name in native_names:
        setattr(native, name, object)
    media = types.ModuleType("clairic_runtime.media")
    media._media_identity = identity
    runtime.native, runtime.media = native, media
    transformers = types.ModuleType("transformers")
    cache_utils = types.ModuleType("transformers.cache_utils")
    cache_utils.DynamicCache = cache_utils.LinearAttentionCacheLayerMixin = object
    transformers.cache_utils = cache_utils
    for name, module in (("clairic_runtime", runtime), ("clairic_runtime.native", native),
                         ("clairic_runtime.media", media), ("transformers", transformers),
                         ("transformers.cache_utils", cache_utils)):
        monkeypatch.setitem(sys.modules, name, module)


def _fake_model(drop=None):
    engine = types.SimpleNamespace(
        _inputs=object(), _grammar=object(), _decoder_graphs=None, batch_size=32, eos=2,
        image_token=IMAGE, tokenizer=object(), device="cpu",
        backbone=types.SimpleNamespace(model=types.SimpleNamespace(
            get_rope_index=object(), language_model=object(), rope_deltas=None)))

    def original(**kwargs):
        return "runtime"

    engine._generate = original
    if drop:
        delattr(engine, drop)
    return types.SimpleNamespace(runtime=types.SimpleNamespace(engine=engine)), original


def test_install_wraps_the_engine(monkeypatch):
    _fake_runtime_modules(monkeypatch)
    model, original = _fake_model()
    reuse = prefix_reuse.install(model, kv_token_budget=8192)
    engine = model.runtime.engine
    assert isinstance(reuse, PrefixReuse) and reuse.original is original and reuse.kv_token_budget == 8192
    assert engine._generate == reuse.generate


@pytest.mark.parametrize("drop", ["_inputs", "_decoder_graphs", "image_token"])
def test_install_leaves_an_engine_it_does_not_recognise_alone(monkeypatch, caplog, drop):
    _fake_runtime_modules(monkeypatch)
    model, original = _fake_model(drop=drop)
    with caplog.at_level(logging.WARNING, logger="clairic_service"):
        assert prefix_reuse.install(model) is None
    assert model.runtime.engine._generate is original
    assert "clairic_prefix_reuse_unavailable" in caplog.text and drop in caplog.text


def test_install_needs_the_runtime_helpers(monkeypatch, caplog):
    _fake_runtime_modules(monkeypatch, native_names=("_ConstrainedScores",))
    model, original = _fake_model()
    with caplog.at_level(logging.WARNING, logger="clairic_service"):
        assert prefix_reuse.install(model) is None
    assert model.runtime.engine._generate is original and "_CancellationCriteria" in caplog.text


def test_install_without_the_runtime_is_a_no_op(monkeypatch):
    monkeypatch.setitem(sys.modules, "clairic_runtime", None)
    model, original = _fake_model()
    assert prefix_reuse.install(model) is None
    assert model.runtime.engine._generate is original


# --- the service ---------------------------------------------------------------------------------

def test_config(monkeypatch):
    for name in ("CLAIRIC_PREFIX_REUSE", "CLAIRIC_PREFIX_KV_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    config = server.ServiceConfig.from_env()
    assert config.prefix_reuse is False and config.prefix_kv_tokens == 262_144
    monkeypatch.setenv("CLAIRIC_PREFIX_REUSE", "1")
    monkeypatch.setenv("CLAIRIC_PREFIX_KV_TOKENS", "131072")
    config = server.ServiceConfig.from_env()
    assert config.prefix_reuse is True and config.prefix_kv_tokens == 131_072
    monkeypatch.setenv("CLAIRIC_PREFIX_REUSE", "yes")
    assert server.ServiceConfig.from_env().prefix_reuse is False
    monkeypatch.setenv("CLAIRIC_PREFIX_KV_TOKENS", "100")
    with pytest.raises(SystemExit):
        server.ServiceConfig.from_env()


class HealthEngine:
    device, revision = "cpu", "abc"

    def __init__(self, stats=None):
        self._stats = stats

    async def predict(self, body):
        return {"answers": {}}

    def memory(self):
        return {}

    def prefix_reuse_stats(self):
        if isinstance(self._stats, Exception):
            raise self._stats
        return self._stats


@pytest.mark.parametrize("engine_stats,expected", [
    ({"enabled": True, "calls_reused": 3, "calls_passed_through": 5, "fallbacks": 0,
      "prefill_tokens_saved": 4000}, None),
    (RuntimeError("broken"), {"enabled": False, "requested": True}),
])
def test_health_reports_prefix_reuse_with_the_key(monkeypatch, engine_stats, expected):
    monkeypatch.setattr(server, "MODEL_FACTORY", lambda cfg: HealthEngine(engine_stats))
    config = server.ServiceConfig(api_key="k", device="cpu", prefix_reuse=True)
    with TestClient(server.create_app(config)) as client:
        detail = client.get("/health", headers={"Authorization": "Bearer k"}).json()
        liveness = client.get("/health").json()
    assert detail["prefix_reuse"] == (expected if expected is not None else engine_stats)
    assert "prefix_reuse" not in liveness


def test_health_for_an_engine_without_prefix_reuse(monkeypatch):
    class Plain:
        device, revision = "cpu", "abc"

        async def predict(self, body):
            return {}

    monkeypatch.setattr(server, "MODEL_FACTORY", lambda cfg: Plain())
    with TestClient(server.create_app(server.ServiceConfig(api_key="k", device="cpu"))) as client:
        detail = client.get("/health", headers={"Authorization": "Bearer k"}).json()
    assert detail["prefix_reuse"] == {"enabled": False, "requested": False}


def test_clairic_engine_reports_when_reuse_did_not_install():
    engine = object.__new__(server.ClairicEngine)
    engine.prefix_reuse, engine._prefix_requested = None, True
    assert engine.prefix_reuse_stats() == {"enabled": False, "requested": True}
    engine.prefix_reuse = PrefixReuse(FakeEngine(), lambda **k: None, identity)
    assert engine.prefix_reuse_stats()["enabled"] is True
