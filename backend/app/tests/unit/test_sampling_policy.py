############################################################
#
# mindrouter - unit tests for per-model sampling guard rails
# (core/sampling_policy.py + the inference hook)
#
# GLM-5.3-Flash and MiMo-V2.6 loop until max_tokens under greedy decoding;
# a benchmark sending temperature 0 / max_tokens 65536 burned a night of
# B300 time producing empty 65k-token responses (2026-09-30). The admin
# policy clamps such requests at the gateway, on the canonical request, so
# every dialect is covered, and logs rather than rejects.
#
############################################################

"""Unit tests for sampling.policies."""

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.app.core import sampling_policy as sp
from backend.app.core.canonical_schemas import CanonicalChatRequest, CanonicalMessage, MessageRole


def _req(**kw):
    return CanonicalChatRequest(model="zai-org/glm-5.3-flash", messages=[CanonicalMessage(role=MessageRole.USER, content="hi")], **kw)


class TestValidate:
    def test_object_and_json_string_forms(self):
        obj = {"zai-org/glm-5.3-flash": {"min_temperature": 0.7, "max_tokens": 32768}}
        for raw in (obj, __import__("json").dumps(obj)):
            pol, errs = sp.validate_policies(raw)
            assert errs == [] and pol["zai-org/glm-5.3-flash"] == sp.SamplingPolicy(0.7, 32768)

    def test_empty_and_none_are_no_policy(self):
        assert sp.validate_policies("") == ({}, [])
        assert sp.validate_policies(None) == ({}, [])
        assert sp.validate_policies({}) == ({}, [])

    def test_partial_policies_allowed(self):
        pol, errs = sp.validate_policies({"m": {"max_tokens": 100}, "n": {"min_temperature": 1}})
        assert errs == [] and pol["m"] == sp.SamplingPolicy(None, 100) and pol["n"] == sp.SamplingPolicy(1.0, None)

    @pytest.mark.parametrize("raw, fragment", [
        ("{not json", "not valid JSON"),
        (["a"], "JSON object"),
        ({"m": "hot"}, "must be an object"),
        ({"m": {"temp": 0.5}}, "unknown keys"),
        ({"m": {"temperature": 2.5}}, "temperature must be a number between 0 and 2"),
        ({"m": {"temperature": "1"}}, "temperature must be a number between 0 and 2"),
        ({"m": {"top_p": 0}}, "top_p must be a number above 0"),
        ({"m": {"top_p": 1.5}}, "top_p must be a number above 0"),
        ({"m": {"top_p": True}}, "top_p must be a number above 0"),
        ({"m": {"temperature": 0.5, "min_temperature": 0.7}}, "not be below min_temperature"),
        ({"m": {"min_temperature": 3}}, "between 0 and 2"),
        ({"m": {"min_temperature": "0.5"}}, "between 0 and 2"),
        ({"m": {"min_temperature": True}}, "between 0 and 2"),
        ({"m": {"max_tokens": 0}}, ">= 1"),
        ({"m": {"max_tokens": 10.5}}, ">= 1"),
        ({"m": {}}, "sets nothing"),
        ({"": {"max_tokens": 5}}, "non-empty"),
    ])
    def test_bad_entries_are_reported(self, raw, fragment):
        pol, errs = sp.validate_policies(raw)
        assert pol == {} and any(fragment in e for e in errs), errs

    def test_one_bad_entry_does_not_sink_the_others(self):
        pol, errs = sp.validate_policies({"good": {"max_tokens": 5}, "bad": {"max_tokens": -1}})
        assert list(pol) == ["good"] and len(errs) == 1

    def test_parse_is_lenient(self):
        assert sp.parse_policies({"good": {"max_tokens": 5}, "bad": "x"}) == {"good": sp.SamplingPolicy(None, 5)}


class TestLookup:
    POL = {"zai-org/glm-5.3-flash": sp.SamplingPolicy(0.7, None), "*": sp.SamplingPolicy(None, 8192)}

    def test_exact_then_case_insensitive_then_wildcard(self):
        assert sp.policy_for(self.POL, "zai-org/glm-5.3-flash").min_temperature == 0.7
        assert sp.policy_for(self.POL, "ZAI-ORG/GLM-5.3-Flash").min_temperature == 0.7
        assert sp.policy_for(self.POL, "some/other") == sp.SamplingPolicy(None, 8192)

    def test_no_wildcard_means_unknown_models_untouched(self):
        assert sp.policy_for({"m": sp.SamplingPolicy(0.5, None)}, "other") is None
        assert sp.policy_for({}, "m") is None
        assert sp.policy_for({"m": sp.SamplingPolicy(0.5, None)}, None) is None


class TestApply:
    def test_temperature_floor_raises_only_a_low_explicit_value(self):
        pol = sp.SamplingPolicy(min_temperature=0.7)
        r = _req(temperature=0.0)
        assert sp.apply_policy(r, pol) == {"temperature": (0.0, 0.7)} and r.temperature == 0.7
        r = _req(temperature=1.0)
        assert sp.apply_policy(r, pol) == {} and r.temperature == 1.0
        r = _req(temperature=0.7)
        assert sp.apply_policy(r, pol) == {}
        r = _req()
        assert sp.apply_policy(r, pol) == {} and r.temperature is None  # backend default stays

    def test_max_tokens_cap_applies_when_over_or_unset(self):
        pol = sp.SamplingPolicy(max_tokens=4096)
        r = _req(max_tokens=65536)
        assert sp.apply_policy(r, pol) == {"max_tokens": (65536, 4096)} and r.max_tokens == 4096
        r = _req()
        assert sp.apply_policy(r, pol) == {"max_tokens": (None, 4096)} and r.max_tokens == 4096
        r = _req(max_tokens=100)
        assert sp.apply_policy(r, pol) == {} and r.max_tokens == 100

    def test_no_policy_is_a_no_op(self):
        r = _req(temperature=0.0, max_tokens=65536)
        assert sp.apply_policy(r, None) == {} and (r.temperature, r.max_tokens) == (0.0, 65536)

    def test_objects_without_the_fields_are_ignored(self):
        assert sp.apply_policy(SimpleNamespace(), sp.SamplingPolicy(0.5, 10)) == {}


class TestInferenceHook:
    def _run(self, monkeypatch, policies, request, model="zai-org/glm-5.3-flash"):
        from backend.app.services import inference as inf
        async def _policies():
            return policies
        monkeypatch.setattr(inf, "_get_sampling_policies", _policies)
        events = []
        monkeypatch.setattr(inf.logger, "info", lambda ev, **kw: events.append((ev, kw)))
        asyncio.run(inf.apply_sampling_policy(request, model))
        return request, events

    def test_clamps_and_logs(self, monkeypatch):
        r, events = self._run(monkeypatch, {"zai-org/glm-5.3-flash": sp.SamplingPolicy(0.7, 32768)}, _req(temperature=0.0, max_tokens=65536))
        assert (r.temperature, r.max_tokens) == (0.7, 32768)
        assert events == [("sampling_policy_applied", {"model": "zai-org/glm-5.3-flash", "temperature": {"from": 0.0, "to": 0.7}, "max_tokens": {"from": 65536, "to": 32768}})]

    def test_no_policy_no_log(self, monkeypatch):
        r, events = self._run(monkeypatch, {}, _req(temperature=0.0))
        assert r.temperature == 0.0 and events == []

    def test_other_model_untouched(self, monkeypatch):
        r, events = self._run(monkeypatch, {"other": sp.SamplingPolicy(0.7, None)}, _req(temperature=0.0))
        assert r.temperature == 0.0 and events == []

    def test_cache_reads_config_key(self, monkeypatch):
        from backend.app.services import inference as inf
        inf._sampling_policy_cache = None
        seen = {}
        async def fake_cfg(db, key, default=None):
            seen["key"] = key
            return {"m": {"max_tokens": 7}}
        class _Ctx:
            async def __aenter__(self): return None
            async def __aexit__(self, *a): return False
        monkeypatch.setattr(inf.crud, "get_config_json", fake_cfg)
        monkeypatch.setattr("backend.app.db.session.get_async_db_context", lambda: _Ctx())
        pols = asyncio.run(inf._get_sampling_policies())
        assert seen["key"] == sp.CONFIG_KEY and pols == {"m": sp.SamplingPolicy(None, 7)}
        inf._sampling_policy_cache = None

    def test_hook_follows_every_reasoning_policy_call(self):
        # Both attempt paths (streaming and non-streaming) must clamp right
        # after resolving reasoning, so no dialect escapes the guard rails.
        src = (Path(__file__).resolve().parents[2] / "services" / "inference.py").read_text()
        pairs = re.findall(r"await apply_reasoning_policy\(request, job\.model, _policy_target, self\._settings\)\n\s+await apply_sampling_policy\(request, job\.model\)", src)
        assert len(pairs) == 2 == src.count("await apply_reasoning_policy(request, job.model")


# --- defaults (temperature / top_p sent when the client omits them) --------
# Kimi K3.1 Pro runs at vLLM's --override-generation-config 1.0 / 0.95; the
# gateway could not see that, and the Responses API echoed OpenAI's 1.0 / 1.0.

KIMI = "moonshotai/kimi-k3.1-pro"


class TestDefaults:
    def test_defaults_validate_and_round_trip(self):
        raw = {KIMI: {"temperature": 1, "top_p": 0.95}, "g": {"temperature": 1.0, "top_p": 1, "min_temperature": 0.7, "max_tokens": 9}}
        pol, errs = sp.validate_policies(raw)
        assert errs == []
        assert pol[KIMI] == sp.SamplingPolicy(temperature=1.0, top_p=0.95)
        assert pol[KIMI].to_config() == {"temperature": 1.0, "top_p": 0.95}
        assert pol["g"].to_config() == {"temperature": 1.0, "top_p": 1.0, "min_temperature": 0.7, "max_tokens": 9}
        # What the admin page saves parses back to the same policies.
        again, errs = sp.validate_policies({k: v.to_config() for k, v in pol.items()})
        assert errs == [] and again == pol

    def test_old_two_field_config_still_parses(self):
        pol, errs = sp.validate_policies({"zai-org/glm-5.3-flash": {"min_temperature": 0.7, "max_tokens": 65536}})
        assert errs == [] and pol["zai-org/glm-5.3-flash"] == sp.SamplingPolicy(0.7, 65536)
        assert pol["zai-org/glm-5.3-flash"].temperature is None and pol["zai-org/glm-5.3-flash"].top_p is None

    def test_describe_is_the_public_shape(self):
        assert sp.SamplingPolicy(temperature=1.0, top_p=0.95).describe() == {
            "default_temperature": 1.0, "default_top_p": 0.95, "min_temperature": None, "max_tokens": None}
        assert sp.SamplingPolicy().describe() == {
            "default_temperature": None, "default_top_p": None, "min_temperature": None, "max_tokens": None}

    def test_fill_only_what_the_client_left_out(self):
        pol = sp.SamplingPolicy(temperature=1.0, top_p=0.95)
        r = _req()
        assert sp.fill_defaults(r, pol) == {"temperature": 1.0, "top_p": 0.95}
        assert (r.temperature, r.top_p) == (1.0, 0.95)
        r = _req(temperature=0.0, top_p=0.5)  # 0 is a value, not "unset"
        assert sp.fill_defaults(r, pol) == {} and (r.temperature, r.top_p) == (0.0, 0.5)
        r = _req(temperature=0.3)
        assert sp.fill_defaults(r, pol) == {"top_p": 0.95} and (r.temperature, r.top_p) == (0.3, 0.95)

    def test_fill_without_defaults_is_a_no_op(self):
        r = _req()
        assert sp.fill_defaults(r, sp.SamplingPolicy(0.7, 100)) == {} and r.temperature is None and r.top_p is None
        assert sp.fill_defaults(r, None) == {}
        assert sp.fill_defaults(SimpleNamespace(), sp.SamplingPolicy(temperature=1.0)) == {}

    def test_effective_sampling(self):
        pol = sp.SamplingPolicy(min_temperature=0.7, temperature=1.0, top_p=0.95)
        assert sp.effective_sampling(pol, None, None) == (1.0, 0.95)      # defaults
        assert sp.effective_sampling(pol, 0.8, 0.5) == (0.8, 0.5)         # client wins
        assert sp.effective_sampling(pol, 0.0, None) == (0.7, 0.95)       # floor
        assert sp.effective_sampling(None, None, None) == (None, None)    # server decides
        assert sp.effective_sampling(None, 0.2, 0.9) == (0.2, 0.9)
        assert sp.effective_sampling(sp.SamplingPolicy(max_tokens=5), None, None) == (None, None)

    def test_effective_matches_what_the_request_gets(self):
        pol = sp.SamplingPolicy(min_temperature=0.7, temperature=1.0, top_p=0.95)
        for t, p in [(None, None), (0.0, None), (1.3, 0.2), (None, 0.4)]:
            r = _req(temperature=t, top_p=p)
            sp.fill_defaults(r, pol)
            sp.apply_policy(r, pol)
            assert (r.temperature, r.top_p) == sp.effective_sampling(pol, t, p)


class TestDefaultsHook:
    def _run(self, monkeypatch, policies, request, model=KIMI):
        from backend.app.services import inference as inf
        async def _policies():
            return policies
        monkeypatch.setattr(inf, "_get_sampling_policies", _policies)
        info, debug = [], []
        monkeypatch.setattr(inf.logger, "info", lambda ev, **kw: info.append((ev, kw)))
        monkeypatch.setattr(inf.logger, "debug", lambda ev, **kw: debug.append((ev, kw)))
        asyncio.run(inf.apply_sampling_policy(request, model))
        return request, info, debug

    def test_defaults_are_sent_and_logged_quietly(self, monkeypatch):
        r, info, debug = self._run(monkeypatch, {KIMI: sp.SamplingPolicy(temperature=1.0, top_p=0.95)}, _req())
        assert (r.temperature, r.top_p) == (1.0, 0.95)
        assert info == []  # routine, not an info line per request
        assert debug == [("sampling_defaults_applied", {"model": KIMI, "temperature": 1.0, "top_p": 0.95})]

    def test_client_values_untouched(self, monkeypatch):
        r, info, debug = self._run(monkeypatch, {KIMI: sp.SamplingPolicy(temperature=1.0, top_p=0.95)}, _req(temperature=0.0, top_p=0.5))
        assert (r.temperature, r.top_p) == (0.0, 0.5) and info == [] and debug == []

    def test_default_then_floor_and_cap(self, monkeypatch):
        pol = sp.SamplingPolicy(min_temperature=0.7, max_tokens=100, temperature=1.0, top_p=0.95)
        r, info, _ = self._run(monkeypatch, {KIMI: pol}, _req(temperature=0.1))
        assert (r.temperature, r.top_p, r.max_tokens) == (0.7, 0.95, 100)
        assert info == [("sampling_policy_applied", {"model": KIMI, "temperature": {"from": 0.1, "to": 0.7}, "max_tokens": {"from": None, "to": 100}})]

    def test_get_sampling_policy(self, monkeypatch):
        from backend.app.services import inference as inf
        async def _policies():
            return {KIMI: sp.SamplingPolicy(temperature=1.0), "*": sp.SamplingPolicy(max_tokens=7)}
        monkeypatch.setattr(inf, "_get_sampling_policies", _policies)
        assert asyncio.run(inf.get_sampling_policy(KIMI)) == sp.SamplingPolicy(temperature=1.0)
        assert asyncio.run(inf.get_sampling_policy("other")) == sp.SamplingPolicy(max_tokens=7)
        async def _none():
            return {}
        monkeypatch.setattr(inf, "_get_sampling_policies", _none)
        assert asyncio.run(inf.get_sampling_policy(KIMI)) is None


class TestResponsesEcho:
    """The Response object's temperature / top_p are what runs, not 1.0 / 1.0."""

    def _ctx(self, **body):
        from backend.app.core.translators.responses_in import ResponsesRequestContext
        return ResponsesRequestContext.from_body({"model": KIMI, "input": "hi", **body})

    def _snap(self, ctx):
        from backend.app.core.translators.responses_in import ResponsesInTranslator
        return ResponsesInTranslator.build_snapshot(ctx, status="completed", output=[], usage=None)

    def test_policy_defaults_are_echoed(self):
        ctx = self._ctx()
        ctx.resolve_sampling(sp.SamplingPolicy(temperature=1.0, top_p=0.95))
        snap = self._snap(ctx)
        assert (snap["temperature"], snap["top_p"]) == (1.0, 0.95)
        assert (ctx.to_stored_parameters()["temperature"], ctx.to_stored_parameters()["top_p"]) == (1.0, 0.95)

    def test_client_values_are_echoed(self):
        ctx = self._ctx(temperature=0.2, top_p=0.5)
        ctx.resolve_sampling(sp.SamplingPolicy(temperature=1.0, top_p=0.95))
        assert (self._snap(ctx)["temperature"], self._snap(ctx)["top_p"]) == (0.2, 0.5)

    def test_floor_is_echoed(self):
        ctx = self._ctx(temperature=0.0)
        ctx.resolve_sampling(sp.SamplingPolicy(min_temperature=0.7))
        assert self._snap(ctx)["temperature"] == 0.7

    def test_unknown_server_default_is_null_not_one(self):
        ctx = self._ctx()
        ctx.resolve_sampling(None)
        snap = self._snap(ctx)
        assert snap["temperature"] is None and snap["top_p"] is None

    def test_stored_rows_round_trip(self):
        from backend.app.core.translators.responses_in import ResponsesRequestContext
        stored = SimpleNamespace(parameters={"model": KIMI, "temperature": 1.0, "top_p": 0.95}, model=KIMI,
                                 instructions=None, previous_response_id=None, response_id="resp_x",
                                 created_at=SimpleNamespace(timestamp=lambda: 0), user_id=1, api_key_id=1)
        ctx = ResponsesRequestContext.from_stored(stored)
        assert (ctx.temperature, ctx.top_p) == (1.0, 0.95)
        stored.parameters = {"model": KIMI}
        ctx = ResponsesRequestContext.from_stored(stored)
        assert (ctx.temperature, ctx.top_p) == (None, None)

    def test_route_resolves_after_alias_and_before_generation(self):
        src = (Path(__file__).resolve().parents[2] / "api" / "responses_api.py").read_text()
        create = src[: src.index("async def ", src.index("ctx.resolve_sampling"))]
        i_alias = create.rindex("canonical.model, _ = registry.resolve_alias(canonical.model)")
        i_resolve = create.index("ctx.resolve_sampling(await get_sampling_policy(canonical.model))")
        i_service = create.index("service = InferenceService(db)", i_resolve)
        assert i_alias < i_resolve < i_service
        assert src.count("ctx.resolve_sampling(") == 1


class TestCatalog:
    def test_v1_models_publishes_sampling_per_model_and_alias(self, monkeypatch):
        from backend.app.api import models_api
        from backend.app.services import inference as inf

        backend = SimpleNamespace(id=1, name="b77", engine="vllm")
        model = SimpleNamespace(name=KIMI, modality=None, supports_multimodal=True, supports_thinking=True,
                                supports_tools=True, context_length=None, model_max_context=None,
                                parameter_count=None, quantization=None, family=None, created_at=None)
        other = SimpleNamespace(**{**model.__dict__, "name": "qwen/qwen4-35b"})

        class _Reg:
            async def get_healthy_backends(self):
                return [backend]
            async def get_backend_models(self, _id):
                return [model, other]
            def get_alias_cache(self):
                return {"default-agent-large": KIMI}

        async def _policies():
            return {KIMI: sp.SamplingPolicy(temperature=1.0, top_p=0.95)}
        monkeypatch.setattr(models_api, "get_registry", lambda: _Reg())
        monkeypatch.setattr(inf, "_get_sampling_policies", _policies)
        req = SimpleNamespace(headers={})
        out = asyncio.run(models_api.list_models(req, db=None, auth=(None, None)))
        by = {m.id: m for m in out.data}
        assert by[KIMI].sampling == {"default_temperature": 1.0, "default_top_p": 0.95, "min_temperature": None, "max_tokens": None}
        assert by["default-agent-large"].sampling == by[KIMI].sampling
        assert by["qwen/qwen4-35b"].sampling["default_top_p"] is None
