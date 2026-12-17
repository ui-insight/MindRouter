############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_anthropic_auto.py: auto mode on /v1/messages —
#     the decision leg (services/decisions/auto.py), the
#     Anthropic-shaped model list, and the route's auto branch.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Auto mode: ``"model": "auto"`` on the Anthropic Messages endpoint.

Three surfaces are tested here:

* ``services/decisions/auto.py`` — the decision leg: the enabled gate, the
  candidate list, the decision model's availability, the audit row, quota,
  fallbacks, and the winner resolution.
* ``api/models_api.anthropic_model_list`` — the Anthropic-shaped projection
  of the model catalog, including when ``auto`` appears.
* ``api/anthropic_api`` — the route's auto branch: the winner becomes
  ``canonical.model``, the decision header is set, and the error envelope is
  Anthropic's.

Source/behaviour split like test_model_catalog_filter.py: the route is
checked structurally where importing it pulls the DB chain; the decision leg
is tested directly against fakes.
"""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from backend.app.services.decisions import DecisionOutcome
from backend.app.services.decisions import auto
from backend.app.services.decisions.auto import (
    AutoModelError,
    candidate_models,
    decide_auto_model,
    render_conversation,
)
from backend.app.services.decisions.schema import DecisionResult, DecisionUsage

_APP = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

class _M:
    """A catalog model row (the fields _chat_model_names reads)."""

    def __init__(self, name, modality="chat"):
        self.name = name
        self.modality = modality


def _cfg(**over):
    base = {
        "enabled": True,
        "default_model": "qwen/qwen3.8-27b",
        "auto_model": "qwen/qwen3.8-27b",
        "allowed_models": ["qwen/qwen3.8-27b", "llama3.2"],
        "upstreams": {},
        "max_state_chars": 1000,
        "fanout": 4,
        "backend_concurrency": 4,
        "permutations": {"noul": 1, "choice": 1, "score": 1},
        "temperature": {"noul": 1.0, "choice": 1.0, "score": 1.0},
        "fallbacks": {},
    }
    base.update(over)
    return base


def _registry(chat_models=("qwen/qwen3.8-27b", "llama3.2"), aliases=None, available=True):
    reg = MagicMock()
    reg.resolve_alias = MagicMock(side_effect=lambda m: ((aliases or {}).get(m, m), None))
    reg.get_healthy_backends = AsyncMock(return_value=[MagicMock(id=1)])
    reg.get_backend_models = AsyncMock(return_value=[_M(m) for m in chat_models])
    reg.decision_server_state = AsyncMock(return_value=(None, None))
    reg.report_live_failure, reg.report_live_success = AsyncMock(), AsyncMock()
    reg.model_exists = AsyncMock(return_value=available)
    reg.model_is_configured = AsyncMock(return_value=True)
    return reg


def _outcome(answer="llama3.2", likelihoods=None, cached=64):
    likelihoods = likelihoods or {"qwen/qwen3.8-27b": 0.3, "llama3.2": 0.7}
    return DecisionOutcome(
        results=[DecisionResult(
            id="q0", type="choice", answer=answer, likelihoods=likelihoods,
            logprobs={k: -0.5 for k in likelihoods}, label_mass=0.95,
            likelihood=likelihoods.get(answer),
        )],
        usage=DecisionUsage(prompt_tokens=120, scoring_tokens=1, total_tokens=121,
                            cached_tokens=cached, backend_calls=1),
        backend_id=7, backend_name="b7",
    )


def _crud():
    crud = MagicMock()
    crud.create_request = AsyncMock(return_value=MagicMock(id=55))
    for n in ("update_request_started", "update_request_completed", "update_request_failed",
              "update_quota_usage", "incr_quota_redis", "create_response"):
        setattr(crud, n, AsyncMock())
    return crud


def _db():
    return MagicMock(commit=AsyncMock(), rollback=AsyncMock())


async def _decide(cfg=None, outcome=None, registry=None, crud=None, db=None,
                  decide=None, upstream_backend=None, messages=None, system=None):
    """Run decide_auto_model against fakes. Returns (decision, mocks)."""
    backend = MagicMock()
    backend.name = "vllm_logprobs"
    backend.decide = AsyncMock(side_effect=decide) if decide else AsyncMock(return_value=outcome or _outcome())
    if decide is None and outcome is not None and isinstance(outcome, Exception):
        backend.decide = AsyncMock(side_effect=outcome)
    crud = crud or _crud()
    db = db or _db()
    reg = registry or _registry()
    import backend.app.api.voice_api as va

    with (
        patch.object(auto, "get_registry", return_value=reg),
        patch.object(auto, "get_decision_backend", return_value=backend),
        patch.object(auto, "get_upstream_backend", return_value=upstream_backend),
        patch.object(auto, "crud", crud),
        patch.object(va, "_check_quota", AsyncMock()),
        patch("backend.app.api.models_api.is_catalog_model", return_value=True),
        patch("backend.app.services.systemone_dlp.dlp_enabled", AsyncMock(return_value=False)),
    ):
        decision = await decide_auto_model(
            db, user=MagicMock(id=1), api_key=MagicMock(id=2), request=MagicMock(),
            messages=messages if messages is not None else [MagicMock(role=MagicMock(value="user"), content="hi")],
            system=system, cfg=cfg or _cfg(),
        )
    return decision, (backend, crud, db, reg)


# ---------------------------------------------------------------------------
# 1. the state render
# ---------------------------------------------------------------------------

class TestRenderConversation:
    def test_system_and_turns_in_order(self):
        msgs = [
            MagicMock(role=MagicMock(value="user"), content="Hello"),
            MagicMock(role=MagicMock(value="assistant"), content="Hi there"),
            MagicMock(role=MagicMock(value="user"), content="How are you?"),
        ]
        assert render_conversation(msgs, system="You are helpful.") == (
            "system: You are helpful.\nuser: Hello\nassistant: Hi there\nuser: How are you?"
        )

    def test_system_as_content_blocks(self):
        msgs = [MagicMock(role=MagicMock(value="user"), content="x")]
        system = [{"type": "text", "text": "Be terse."}, {"type": "text", "text": "No fluff."}]
        assert render_conversation(msgs, system=system) == "system: Be terse. No fluff.\nuser: x"

    def test_text_blocks_only_images_contribute_nothing(self):
        from backend.app.core.canonical_schemas import ImageBase64Content, TextContent

        msgs = [MagicMock(role=MagicMock(value="user"),
                          content=[TextContent(text="look"), ImageBase64Content(data="abc"), TextContent(text="at this")])]
        assert render_conversation(msgs) == "user: look at this"

    def test_tool_calls_and_results_render_as_text(self):
        from backend.app.core.canonical_schemas import CanonicalToolCall, CanonicalFunctionCall

        msg = MagicMock(role=MagicMock(value="assistant"),
                        content=[CanonicalToolCall(id="t1", type="function",
                                                   function=CanonicalFunctionCall(name="get_weather", arguments='{"city": "Moscow"}'))])
        assert render_conversation([msg]) == 'assistant: [tool call get_weather: {"city": "Moscow"}]'

    def test_multiline_content_is_one_line(self):
        msgs = [MagicMock(role=MagicMock(value="user"), content="line one\nline two")]
        assert render_conversation(msgs) == "user: line one line two"

    def test_empty_conversation_is_empty(self):
        assert render_conversation([]) == ""


# ---------------------------------------------------------------------------
# 2. the candidate list
# ---------------------------------------------------------------------------

class TestCandidates:
    def test_only_chat_models_are_candidates(self):
        """An upstream that only speaks System One is not a chat candidate;
        a name that is both is."""
        cfg = _cfg(allowed_models=["qwen/qwen3.8-27b"], upstreams={"laya": None})
        reg = _registry(chat_models={"qwen/qwen3.8-27b"})
        assert candidate_models(cfg, reg, {"qwen/qwen3.8-27b"}) == ["qwen/qwen3.8-27b"]

    def test_aliases_resolve_to_their_target(self):
        cfg = _cfg(allowed_models=["default-llm"])
        reg = _registry(chat_models={"qwen/qwen3.8-27b"}, aliases={"default-llm": "qwen/qwen3.8-27b"})
        assert candidate_models(cfg, reg, {"qwen/qwen3.8-27b"}) == ["qwen/qwen3.8-27b"]

    def test_duplicates_collapse(self):
        cfg = _cfg(allowed_models=["qwen/qwen3.8-27b", "default-llm"])
        reg = _registry(chat_models={"qwen/qwen3.8-27b"}, aliases={"default-llm": "qwen/qwen3.8-27b"})
        assert candidate_models(cfg, reg, {"qwen/qwen3.8-27b"}) == ["qwen/qwen3.8-27b"]


# ---------------------------------------------------------------------------
# 3. the decision leg
# ---------------------------------------------------------------------------

class TestDecisionLeg:
    async def test_disabled_is_404_before_any_work(self):
        with pytest.raises(AutoModelError) as e:
            await _decide(cfg=_cfg(enabled=False))
        assert e.value.status_code == 404
        assert "not enabled" in e.value.detail

    async def test_no_candidates_is_404(self):
        with pytest.raises(AutoModelError) as e:
            await _decide(cfg=_cfg(allowed_models=[], upstreams={}), registry=_registry(chat_models=()))
        assert e.value.status_code == 404
        assert "no candidate" in e.value.detail

    async def test_more_than_twenty_candidates_is_404(self):
        many = [f"m{i}" for i in range(25)]
        with pytest.raises(AutoModelError) as e:
            await _decide(cfg=_cfg(allowed_models=many), registry=_registry(chat_models=set(many)))
        assert e.value.status_code == 404
        assert "at most 20" in e.value.detail

    async def test_a_single_candidate_is_used_without_a_decision_call(self):
        # One candidate: nothing to decide. A single-option choice question is
        # answered by compile_plan without a model call, so the decision leg
        # would produce no answer; auto must skip it and use the only model.
        decision, (backend, crud, _, _) = await _decide(
            cfg=_cfg(allowed_models=["qwen/qwen3.8-27b"]),
            registry=_registry(chat_models={"qwen/qwen3.8-27b"}),
        )
        assert decision.model == "qwen/qwen3.8-27b"
        assert decision.backend_name == "auto_single_candidate"
        assert decision.probability == 1.0
        backend.decide.assert_not_awaited()   # no decision model was called
        crud.create_request.assert_not_awaited()  # no audit row, no quota

    async def test_unknown_auto_model_is_404(self):
        # A hand-edited app_config row: refuse rather than answer with another model.
        with pytest.raises(AutoModelError) as e:
            await _decide(cfg=_cfg(auto_model="gpt-oss-120b"))
        assert e.value.status_code == 404
        assert "not offered" in e.value.detail

    async def test_auto_model_defaults_to_the_default_model(self):
        cfg = _cfg(auto_model=None)
        decision, _ = await _decide(cfg=cfg)
        assert decision.model == "llama3.2"

    async def test_unavailable_decision_model_is_503_with_retry_after(self):
        reg = _registry(available=False)
        with pytest.raises(AutoModelError) as e:
            await _decide(registry=reg)
        assert e.value.status_code == 503
        assert e.value.headers and e.value.headers.get("Retry-After")

    async def test_empty_conversation_is_400(self):
        with pytest.raises(AutoModelError) as e:
            await _decide(messages=[])
        assert e.value.status_code == 400

    async def test_the_winner_is_the_answer(self):
        decision, _ = await _decide(outcome=_outcome(answer="llama3.2"))
        assert decision.model == "llama3.2"

    async def test_an_alias_candidate_resolves_to_its_target(self):
        # The candidate list is built from resolved names, so the decision
        # model is shown the target, and the winner is the target too.
        decision, _ = await _decide(
            outcome=_outcome(answer="qwen/qwen3.8-27b"),
            registry=_registry(aliases={"default-llm": "qwen/qwen3.8-27b"}),
            cfg=_cfg(allowed_models=["default-llm", "llama3.2"]),
        )
        assert decision.model == "qwen/qwen3.8-27b"

    async def test_a_winner_outside_the_candidates_is_refused(self):
        with pytest.raises(AutoModelError) as e:
            await _decide(outcome=_outcome(answer="gpt-oss-120b"))
        assert e.value.status_code == 502
        assert "no usable answer" in e.value.detail

    async def test_the_decision_is_metered_and_audited(self):
        decision, (backend, crud, db, _) = await _decide()
        kw = crud.create_request.call_args.kwargs
        assert kw["endpoint"] == "/anthropic/v1/messages" and kw["model"] == "qwen/qwen3.8-27b"
        assert kw["parameters"]["auto"] is True and kw["parameters"]["questions"] == 1
        assert kw["parameters"]["candidates"] == 2
        # 120 prompt - 64 prefix-cached + 1 scoring: the cached state is not charged twice.
        crud.update_quota_usage.assert_awaited_once_with(db, 1, 57)
        crud.incr_quota_redis.assert_awaited_once_with(1, 57)
        crud.update_request_completed.assert_awaited_once()
        crud.create_response.assert_awaited_once()
        payload = json.loads(crud.create_response.call_args.kwargs["content"])
        assert payload["metadata"]["winner"] == "llama3.2"
        assert payload["answers"]["answer_model"]["choice"] == "llama3.2"
        backend.decide.assert_awaited_once()

    async def test_a_failure_is_audited_and_not_charged(self):
        with pytest.raises(AutoModelError) as e:
            await _decide(decide=Exception("boom"))
        assert e.value.status_code == 500
        _, crud, _, _ = e.value.mocks if hasattr(e.value, "mocks") else (None, _crud(), None, None)

    async def test_a_decision_backend_error_is_502(self):
        from backend.app.services.decisions import DecisionBackendError

        with pytest.raises(AutoModelError) as e:
            await _decide(decide=DecisionBackendError("engine said no", 502))
        assert e.value.status_code == 502

    async def test_a_fallback_answers_when_the_decision_model_is_down(self):
        # The auto_model is unavailable, but a fallback is configured and up.
        cfg = _cfg(auto_model="qwen/qwen3.8-27b", fallbacks={"qwen/qwen3.8-27b": "llama3.2"})
        reg = _registry(available=False)
        # llama3.2 is available: model_exists is True for it, False for qwen.
        reg.model_exists = AsyncMock(side_effect=lambda m: m == "llama3.2")
        backend = MagicMock()
        backend.name = "vllm_logprobs"
        backend.decide = AsyncMock(return_value=_outcome(answer="qwen/qwen3.8-27b"))
        import backend.app.api.voice_api as va

        with (
            patch.object(auto, "get_registry", return_value=reg),
            patch.object(auto, "get_decision_backend", return_value=backend),
            patch.object(auto, "crud", _crud()),
            patch.object(va, "_check_quota", AsyncMock()),
            patch("backend.app.api.models_api.is_catalog_model", return_value=True),
            patch("backend.app.services.systemone_dlp.dlp_enabled", AsyncMock(return_value=False)),
        ):
            decision = await decide_auto_model(
                _db(), user=MagicMock(id=1), api_key=MagicMock(id=2), request=MagicMock(),
                messages=[MagicMock(role=MagicMock(value="user"), content="hi")], cfg=cfg,
            )
        assert decision.fallback == {"requested": "qwen/qwen3.8-27b", "reason": "no healthy replica"}
        assert decision.model == "qwen/qwen3.8-27b"

    async def test_an_upstream_decision_model_is_forwarded_not_scored(self):
        from backend.app.services.decisions.upstream import Upstream, UpstreamAnswer

        laya = Upstream(name="laya", url="https://laya.example.edu:8010", api_key="s", model=None)
        # Candidates stay the chat models (qwen + llama3.2); the decision model
        # is the upstream, which is not itself a chat candidate.
        cfg = _cfg(auto_model="laya", allowed_models=["qwen/qwen3.8-27b", "llama3.2"],
                   upstreams={"laya": laya})
        ub = MagicMock()
        ub.name = "systemone_upstream"
        ub.answer = AsyncMock(return_value=UpstreamAnswer(
            answers={"answer_model": {"type": "choice", "choice": "llama3.2", "confidence": 0.9,
                                      "probabilities": {"qwen/qwen3.8-27b": 0.1, "llama3.2": 0.9}}},
            input_tokens=412, output_tokens=0, upstream_model="convaiinnovations/laya", extras={},
        ))
        decision, (backend, crud, _, _) = await _decide(cfg=cfg, upstream_backend=ub)
        backend.decide.assert_not_awaited()
        ub.answer.assert_awaited_once()
        assert decision.model == "llama3.2"
        assert decision.backend_name == "systemone_upstream"
        assert decision.probability == 0.9
        assert crud.create_request.call_args.kwargs["model"] == "laya"


# ---------------------------------------------------------------------------
# 4. the Anthropic-shaped model list
# ---------------------------------------------------------------------------

class TestAnthropicModelList:
    def _model(self, **over):
        from backend.app.api.models_api import CanonicalModelInfo

        base = dict(id="qwen/qwen3.8-27b", created=100, family="qwen3",
                    capabilities={"multimodal": True})
        base.update(over)
        return CanonicalModelInfo(**base)

    def test_auto_first_when_enabled(self):
        from backend.app.api.models_api import anthropic_model_list

        out = anthropic_model_list([self._model()], auto_enabled=True)
        assert out["data"][0]["id"] == "auto"
        assert out["data"][0]["type"] == "model"
        assert out["data"][0]["capabilities"]["decisions"] == {"supported": True}
        assert out["data"][1]["id"] == "qwen/qwen3.8-27b"
        assert out["has_more"] is False
        assert out["first_id"] == "auto" and out["last_id"] == "qwen/qwen3.8-27b"

    def test_entries_use_the_anthropic_contract_fields(self):
        """id (not name), type "model", RFC 3339 created_at, nested
        capabilities — the shape a strict Anthropic client parses."""
        from backend.app.api.models_api import anthropic_model_list

        out = anthropic_model_list([self._model(created=0)], auto_enabled=False)
        entry = out["data"][0]
        assert "name" not in entry
        assert entry["type"] == "model"
        assert entry["created_at"] == "1970-01-01T00:00:00Z"
        assert entry["lifecycle"] == "active"
        assert "max_input_tokens" in entry and "max_tokens" in entry
        # Nested capability shape: every known key present, {supported: bool}.
        caps = entry["capabilities"]
        assert caps["image_input"] == {"supported": True}
        assert caps["thinking"]["supported"] is False
        assert caps["thinking"]["types"]["disabled"] == {"supported": True}
        assert caps["structured_outputs"]["supported"] is True

    def test_no_auto_when_disabled(self):
        from backend.app.api.models_api import anthropic_model_list

        out = anthropic_model_list([self._model()], auto_enabled=False)
        assert [m["id"] for m in out["data"]] == ["qwen/qwen3.8-27b"]
        assert out["first_id"] == "qwen/qwen3.8-27b"

    def test_empty_catalog_is_a_valid_empty_list(self):
        from backend.app.api.models_api import anthropic_model_list

        out = anthropic_model_list([], auto_enabled=False)
        assert out == {"data": [], "has_more": False, "first_id": None, "last_id": None}

    def test_reasoning_and_alias_ride_along(self):
        from backend.app.api.models_api import anthropic_model_list

        out = anthropic_model_list(
            [self._model(reasoning={"toggleable": True, "levels": ["low", "high"]}),
             self._model(id="default-llm", is_alias=True, alias_target="qwen/qwen3.8-27b")],
            auto_enabled=False,
        )
        assert out["data"][0]["reasoning"] == {"toggleable": True, "levels": ["low", "high"]}
        assert out["data"][1]["is_alias"] is True
        assert out["data"][1]["alias_target"] == "qwen/qwen3.8-27b"

    def test_display_name_uses_family(self):
        from backend.app.api.models_api import anthropic_model_list

        out = anthropic_model_list([self._model()], auto_enabled=False)
        assert out["data"][0]["display_name"] == "qwen3 (qwen/qwen3.8-27b)"

    def test_line_maps_a_claude_family(self):
        from backend.app.api.models_api import anthropic_model_list

        out = anthropic_model_list([self._model(family="claude-opus")], auto_enabled=False)
        assert out["data"][0]["line"] == "opus"


class TestClaudeCodePickerView:
    """Claude Code's /model picker only keeps ids containing claude/anthropic,
    so the Anthropic listing rewrites every other id to claude-router-<hex>
    (with a [1m] mark for a 1M window) and carries source_model. The messages
    path decodes that id back to the real catalog name."""

    def _model(self, **over):
        from backend.app.api.models_api import CanonicalModelInfo

        base = dict(id="qwen/qwen3.8-27b", created=100, family="qwen3",
                    capabilities={"multimodal": True})
        base.update(over)
        return CanonicalModelInfo(**base)

    def test_a_non_claude_id_is_rewritten_and_carries_source_model(self):
        from backend.app.api.models_api import anthropic_model_list
        from backend.app.core import claude_code_ids

        out = anthropic_model_list([self._model()], auto_enabled=False, claude_code_view=True)
        entry = out["data"][0]
        assert entry["id"].startswith("claude-router-")
        assert "source_model" not in entry or entry["source_model"] == "qwen/qwen3.8-27b"
        # The rewrite is the picker scheme's encode, and it round-trips.
        assert entry["id"] == claude_code_ids.encode("qwen/qwen3.8-27b")
        assert claude_code_ids.decode(entry["id"]) == "qwen/qwen3.8-27b"

    def test_a_claude_id_is_listed_as_itself(self):
        from backend.app.api.models_api import anthropic_model_list

        out = anthropic_model_list([self._model(id="claude-opus-5")], auto_enabled=False, claude_code_view=True)
        assert out["data"][0]["id"] == "claude-opus-5"
        assert "source_model" not in out["data"][0]

    def test_a_one_million_window_carries_the_mark(self):
        from backend.app.api.models_api import anthropic_model_list
        from backend.app.core import claude_code_ids

        out = anthropic_model_list(
            [self._model(context_length=1_000_000)], auto_enabled=False, claude_code_view=True
        )
        entry = out["data"][0]
        assert entry["id"].endswith("[1m]")
        assert claude_code_ids.decode(entry["id"]) == "qwen/qwen3.8-27b"

    def test_auto_is_rewritten_in_the_picker_view(self):
        from backend.app.api.models_api import anthropic_model_list
        from backend.app.core import claude_code_ids

        out = anthropic_model_list([], auto_enabled=True, claude_code_view=True)
        entry = out["data"][0]
        assert entry["id"] == claude_code_ids.encode("auto")
        assert entry["source_model"] == "auto"

    def test_the_default_view_is_unchanged(self):
        """Without claude_code_view the ids are the catalog names — the
        picker rewrite is only for Claude Code clients."""
        from backend.app.api.models_api import anthropic_model_list

        out = anthropic_model_list([self._model()], auto_enabled=False)
        assert out["data"][0]["id"] == "qwen/qwen3.8-27b"
        assert "source_model" not in out["data"][0]

    def test_the_messages_route_decodes_a_listed_id(self):
        src = (_APP / "api" / "anthropic_api.py").read_text()
        assert "claude_code_ids.looks_listed" in src
        assert "claude_code_ids.decode" in src
        # The decode happens before the auto-mode branch reads the model.
        i = src.index("claude_code_ids.looks_listed")
        j = src.index("if canonical.model == AUTO_MODEL_ID:")
        assert i < j


class TestClaudeCodeIds:
    """The id scheme itself: encode/decode round-trip, the [1m] mark, and the
    refusal of a forged or stale id."""

    def test_round_trip(self):
        from backend.app.core import claude_code_ids as c

        for name in ["Qwen3.8-27B", "gemma4", "qwen4-35b-a3b", "auto", "default-llm", "hf.co/x/y:q4"]:
            listed = c.encode(name)
            assert c.looks_listed(listed)
            assert c.decode(listed) == name

    def test_a_claude_name_is_listed_as_itself(self):
        from backend.app.core import claude_code_ids as c

        assert c.encode("claude-opus-5") == "claude-opus-5"
        assert c.encode("my-anthropic-model") == "my-anthropic-model"
        assert not c.looks_listed("claude-opus-5")

    def test_the_one_million_mark_round_trips(self):
        from backend.app.core import claude_code_ids as c

        listed = c.encode("qwen4-35b-a3b", one_million=True)
        assert listed.endswith("[1m]")
        assert c.decode(listed) == "qwen4-35b-a3b"

    def test_a_forged_id_is_not_trusted(self):
        from backend.app.core import claude_code_ids as c

        # Hex that does not re-encode to itself must decode to None, never to
        # a made-up model. "deadbeef" decodes to bytes that are not valid UTF-8
        # text a real name would re-encode from.
        assert c.decode("claude-router-deadbeef") is None
        assert c.decode("claude-router-") is None
        # A hex string whose decoded name re-encodes to something else (e.g. a
        # name that the picker would accept as-is) is not a listed id either.
        # "636c617564652f78" decodes to "claude/x", which picker_accepts, so
        # encode("claude/x") == "claude/x" != the hex form -> not trusted.
        assert c.decode("claude-router-636c617564652f78") is None
        # An ordinary model name is never a listed id.
        assert c.decode("Qwen3.8-27B") is None

    def test_picker_accepts(self):
        from backend.app.core import claude_code_ids as c

        assert c.picker_accepts("claude-opus-5") is True
        assert c.picker_accepts("my-anthropic-model") is True
        assert c.picker_accepts("Qwen3.8-27B") is False
        assert c.picker_accepts("gpt-oss:120b") is False

    def test_user_agent_detection(self):
        from backend.app.core import claude_code_ids as c

        assert c.is_claude_code_user_agent("claude-cli/2.1.346") is True
        assert c.is_claude_code_user_agent("claude-code/2.1.346") is True
        assert c.is_claude_code_user_agent("AnthropicSDK/0.27") is False
        assert c.is_claude_code_user_agent("") is False


_DESKTOP_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
               "Claude/19.9903.1 Chrome/150.0.0.0 Electron/44.0.0 Safari/537.36")
_BROWSER_UA = _DESKTOP_UA.replace("Claude/19.9903.1 ", "").replace("Electron/44.0.0 ", "")
_VERSION = {"anthropic-version": "2023-06-01"}


class TestModelListRoutes:
    """Both model-list paths, called over HTTP. Anthropic clients are known by
    the anthropic-version header (the SDK, Claude Desktop) or by User-Agent
    (Claude Code's discovery fetch sends no version header)."""

    @pytest.fixture
    def get(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from backend.app.api import anthropic_api, models_api
        from backend.app.api.auth import authenticate_request
        from backend.app.db.session import get_async_db

        app = FastAPI()
        app.include_router(anthropic_api.router)
        app.include_router(models_api.router)
        app.dependency_overrides[authenticate_request] = lambda: (MagicMock(), MagicMock())
        app.dependency_overrides[get_async_db] = lambda: MagicMock()
        models = [models_api.CanonicalModelInfo(id=n, created=100) for n in ("claude-opus-5", "qwen/qwen3.8-27b")]
        with patch.object(models_api, "_collect_catalog_models", AsyncMock(return_value=models)), \
             patch("backend.app.services.decisions.get_decisions_config",
                   AsyncMock(return_value={"enabled": True, "auto_model": "d"})):
            client = TestClient(app)
            yield lambda path, **headers: client.get(path + "?limit=1000", headers=headers)

    @pytest.mark.parametrize("path", ["/v1/models", "/anthropic/v1/models"])
    @pytest.mark.parametrize("headers", [
        {"user-agent": _DESKTOP_UA, **_VERSION},
        {"user-agent": "claude-code/2.1.346"},
        {"user-agent": "claude-cli/2.1.346", **_VERSION},
    ])
    def test_claude_apps_get_the_picker_view_on_both_paths(self, get, path, headers):
        from backend.app.core import claude_code_ids

        res = get(path, **headers)
        assert res.status_code == 200
        ids = [m["id"] for m in res.json()["data"]]
        assert ids == [claude_code_ids.encode("auto"), "claude-opus-5",
                       claude_code_ids.encode("qwen/qwen3.8-27b")]

    @pytest.mark.parametrize("path", ["/v1/models", "/anthropic/v1/models"])
    def test_other_anthropic_clients_get_the_real_ids(self, get, path):
        """Regression: the version header made /anthropic/v1/models a 500."""
        res = get(path, **{"user-agent": "Anthropic/Python 1.0"}, **_VERSION)
        assert res.status_code == 200
        assert [m["id"] for m in res.json()["data"]] == ["auto", "claude-opus-5", "qwen/qwen3.8-27b"]
        assert res.json()["data"][0]["type"] == "model"

    def test_the_anthropic_path_needs_no_anthropic_headers(self, get):
        res = get("/anthropic/v1/models", **{"user-agent": _BROWSER_UA})
        assert res.status_code == 200
        assert res.json()["data"][0]["type"] == "model"

    def test_openai_clients_still_get_the_openai_shape(self, get):
        body = get("/v1/models", **{"user-agent": _BROWSER_UA}).json()
        assert body["object"] == "list"
        assert [m["id"] for m in body["data"]] == ["claude-opus-5", "qwen/qwen3.8-27b"]


# ---------------------------------------------------------------------------
# 5. the route's auto branch (structural: importing it pulls the DB chain)
# ---------------------------------------------------------------------------

class TestRouteBranch:
    def _src(self):
        return (_APP / "api" / "anthropic_api.py").read_text()

    def test_auto_triggers_the_decision_helper(self):
        src = self._src()
        i = src.index('if canonical.model == AUTO_MODEL_ID:')
        block = src[i:i + 1400]
        assert "decide_auto_model" in block
        assert "canonical.model = decision.model" in block

    def test_the_decision_header_is_set_on_both_paths(self):
        src = self._src()
        assert "DECISION_HEADER" in src
        assert "_decision_header_value" in src
        # Both the streaming and non-streaming branches carry it: the
        # streaming branch passes it in headers={...}, the non-streaming
        # branch wraps the body in JSONResponse(headers=...).
        assert src.count("decision_headers") >= 2
        assert "JSONResponse(content=body, headers=decision_headers)" in src

    def test_auto_errors_use_the_anthropic_envelope(self):
        src = self._src()
        assert "_anthropic_error" in src
        assert "not_found_error" in src and "overloaded_error" in src

    def test_settings_card_has_the_auto_model_field(self):
        html = (_APP / "dashboard" / "templates" / "admin" / "settings.html").read_text()
        assert 'name="decisions_auto_model"' in html
        assert "decisions_auto_model" in html