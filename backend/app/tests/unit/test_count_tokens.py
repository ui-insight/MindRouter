############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_count_tokens.py: counting a request's tokens without answering it
#
############################################################

"""/v1/messages/count_tokens, and the count it shares with /v1/tokenize (2.9.149).

Requests over HTTP to the real addresses. The model servers are faked below the
HTTP client: ``world.asked`` is everything that would have gone over the
network. Database, registry and quota are faked. How the RPM limits treat these
addresses is tested in test_rpm_limits.py.

The estimate is also what caps max_tokens of every chat request. It raised an
error for a text with the name of a special token, and such requests got a 500.
"""

import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from backend.app.db.models import BackendEngine

COUNT = ("/v1/messages/count_tokens", "/anthropic/v1/messages/count_tokens")
HELLO = {"messages": [{"role": "user", "content": "Hello"}]}
IMAGE = "iVBORw0KGgo="
THOUGHT = "First I look at the map."
SPECIAL = "What do <|endoftext|> and <|fim_prefix|> mean?"


@pytest.fixture
def world(monkeypatch):
    from backend.app.api import anthropic_api, v1_openai
    from backend.app.api.auth import authenticate_request
    from backend.app.db import crud
    from backend.app.db.session import get_async_db
    from backend.app.services import inference
    from backend.app.settings import get_settings

    monkeypatch.setattr(get_settings(), "secret_key", "k3" * 24)  # importing main starts the app
    from backend.app.main import app

    def server(number, engine):
        return NS(id=number, engine=engine, url=f"http://server-{number}", name=f"server-{number}")

    vllm, ollama = server(1, BackendEngine.VLLM), server(2, BackendEngine.OLLAMA)
    w = NS(app=app, asked=[], vllm=vllm, ollama=ollama, servers=[vllm], keep_reasoning=False, overrides=None,
           steps=[], broken=False)

    async def network(self, request):
        w.asked.append((str(request.url), json.loads(request.content)))
        w.steps.append("model server")
        if w.broken:
            return httpx.Response(500, json={"error": "no"})
        return httpx.Response(200, json={"count": 321, "max_model_len": 4096, "tokens": []})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)

    registry = MagicMock()
    registry.resolve_alias.side_effect = lambda m: ("org/Model" if m == "best" else m, None)
    registry.get_backends_with_model = AsyncMock(side_effect=lambda _model: w.servers)
    for module in (anthropic_api, v1_openai, inference):
        monkeypatch.setattr(module, "get_registry", lambda: registry)

    async def availability(_registry, model):
        return {"gone": anthropic_api.UNAVAILABLE, "never": "unknown"}.get(model, anthropic_api.AVAILABLE)

    for module in (anthropic_api, v1_openai):
        monkeypatch.setattr(module, "model_availability", availability)

    monkeypatch.setattr(crud, "get_models_for_backend", AsyncMock(side_effect=lambda _db, _id: [
        NS(name="another", context_length=99, reasoning_history_override=None),
        NS(name="org/model", context_length=4096, reasoning_history_override=w.keep_reasoning)]))
    monkeypatch.setattr(inference, "_get_reasoning_history_overrides",
                        AsyncMock(side_effect=lambda: {"org/model": w.overrides or {w.keep_reasoning}}))
    w.recorded = AsyncMock()
    for name in ("create_request", "update_quota_usage", "incr_quota_redis"):
        monkeypatch.setattr(crud, name, w.recorded)
    w.quota = AsyncMock()
    monkeypatch.setattr(inference.InferenceService, "_check_quota", w.quota)
    monkeypatch.setitem(app.dependency_overrides, authenticate_request, lambda: (NS(id=1), NS(id=1)))
    monkeypatch.setitem(app.dependency_overrides, get_async_db, lambda: AsyncMock(
        commit=AsyncMock(side_effect=lambda: w.steps.append("commit"))))

    async def post(path, body):
        kw = {"content": body} if isinstance(body, str) else {"json": body}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            return await client.post(path, **kw)

    w.post = post
    return w


def _after(path, thought):
    """A question after an answer with this reasoning, in the address's own format."""
    answer = ({"content": [{"type": "thinking", "thinking": thought, "signature": "s"}, {"type": "text", "text": "Left."}]}
              if path == COUNT[0] else {"content": "Left.", "reasoning_content": thought})
    return [{"role": "user", "content": "Where?"}, {"role": "assistant", **answer}, {"role": "user", "content": "Why?"}]


def _called(path, text):
    """The assistant called a tool with this text."""
    if path == COUNT[0]:
        call = {"content": [{"type": "tool_use", "id": "t1", "name": "write", "input": {"text": text}}]}
        result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}
    else:
        call = {"content": None, "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "write", "arguments": json.dumps({"text": text})}}]}
        result = {"role": "tool", "tool_call_id": "t1", "content": "ok"}
    return [{"role": "user", "content": "Go"}, {"role": "assistant", **call}, result]


@pytest.mark.parametrize("path", COUNT)
async def test_everything_the_model_would_read_is_counted(world, path):
    r = await world.post(path + "?beta=true", {
        "model": "org/Model",
        "system": [{"type": "text", "text": "Be brief."}],
        "tools": [{"name": "get_weather", "description": "The weather", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": IMAGE}}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"x": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "Sunny"}]},
        ],
    })
    assert (r.status_code, r.json()) == (200, {"input_tokens": 321})
    [(url, sent)] = world.asked  # one call, and none for an answer
    assert url == "http://server-1/tokenize"
    assert sent["model"] == "org/Model"
    text = json.dumps(sent)
    for part in ("Be brief.", "get_weather", "The weather", "What is this?", IMAGE, "Sunny"):
        assert part in text, part


async def test_nothing_is_recorded_or_charged(world):
    assert (await world.post(COUNT[0], {"model": "org/Model", **HELLO})).status_code == 200
    world.recorded.assert_not_awaited()
    world.quota.assert_awaited_once()


async def test_tokenize_also_says_how_long_the_context_is_and_if_it_estimates(world):
    body = {"model": "org/Model", **HELLO}
    assert (await world.post("/v1/tokenize", body)).json() == {"count": 321, "max_model_len": 4096, "is_estimate": False}
    world.servers = [world.ollama]
    estimate = (await world.post("/v1/tokenize", body)).json()
    assert (estimate["max_model_len"], estimate["is_estimate"]) == (4096, True)


@pytest.mark.parametrize("body", ["null", [], {"model": ["a"]}, {"model": {"a": 1}}, HELLO])
async def test_tokenize_refuses_what_it_cannot_read(world, body):
    assert (await world.post("/v1/tokenize", body)).status_code == 400


@pytest.mark.parametrize("engine", ["vllm", "ollama"])
@pytest.mark.parametrize("max_tokens", [5, None])
async def test_a_chat_request_may_contain_the_name_of_a_special_token(world, engine, max_tokens):
    """Every chat request is measured before it is sent, to cap max_tokens."""
    from backend.app.core.translators.openai_in import OpenAIInTranslator
    from backend.app.services.inference import InferenceService

    request = OpenAIInTranslator.translate_chat_request(
        {"model": "org/Model", "max_tokens": max_tokens, "messages": [{"role": "user", "content": SPECIAL}]})
    await InferenceService(None).cap_max_tokens(request, getattr(world, engine), 100_000)
    assert request.max_tokens == (max_tokens or 65536)


RUSSIAN = "Добрый день, это длинный текст. " * 100


@pytest.mark.parametrize("arguments", [json.dumps({"text": RUSSIAN}), json.dumps({"text": RUSSIAN}, ensure_ascii=False)],
                         ids=["escaped", "plain"])
def test_letters_in_the_inputs_of_tools_count_as_letters(arguments):
    """JSON often has six characters for each. Counted like that, max_tokens
    was cut for no reason, and old messages were dropped."""
    import tiktoken

    from backend.app.core.context_trim import estimate_messages_tokens
    from backend.app.core.translators.openai_in import OpenAIInTranslator
    from backend.app.services.inference import _tiktoken_estimate_sync, count_request_text_chars

    messages = _called("/v1/tokenize", "")
    messages[1]["tool_calls"][0]["function"]["arguments"] = arguments
    request = OpenAIInTranslator.translate_chat_request({"model": "m", "messages": messages})
    encoder = tiktoken.get_encoding("cl100k_base")
    real = len(encoder.encode(RUSSIAN))
    assert real < _tiktoken_estimate_sync(request, encoder, 2_000_000) < real + 40
    assert real < estimate_messages_tokens(request.messages, lambda text: len(encoder.encode(text))) < real + 40
    assert len(RUSSIAN) < count_request_text_chars(request) < len(RUSSIAN) + 40

    tool = {"type": "function", "function": {"name": "f", "description": RUSSIAN}}
    request = OpenAIInTranslator.translate_chat_request({"model": "m", "messages": _after("", "x"), "tools": [tool]})
    assert real < _tiktoken_estimate_sync(request, encoder, 2_000_000) < real + 80
    assert len(RUSSIAN) < count_request_text_chars(request) < len(RUSSIAN) + 200


def _measured(*arguments):
    """The texts that are measured for an answer that calls f with each of these."""
    from backend.app.core.canonical_schemas import CanonicalFunctionCall, CanonicalMessage, CanonicalToolCall

    return CanonicalMessage(role="assistant", tool_calls=[
        CanonicalToolCall(id="1", function=CanonicalFunctionCall(name="f", arguments=a)) for a in arguments]).tool_call_texts()


@pytest.mark.parametrize("value", [
    "Жук é 中 😀", 'a "Ж" b', "C:\\users\\Жук", "\\u0416 is Ж", "\\\\u0416 Ж\\", "one\nЖ\ttwo", "\x1b[31mЖ\x00\x1f",
    {"Ж": ["Ж", 1.50, None, {"é": True}]}], ids=ascii)
@pytest.mark.parametrize("indent", [None, 2])
def test_only_the_escapes_of_letters_are_rewritten(value, indent):
    """JSON has to escape quotes, backslashes and control characters. Some
    programs write quotes and backslashes as \\u0022 and \\u005c."""
    text, plain = json.dumps(value, indent=indent), json.dumps(value, indent=indent, ensure_ascii=False)
    for written in (text, text.replace("\\\\", "\\u005c").replace('\\"', "\\u0022"), text.replace("\\\\", "\\u005C")):
        assert _measured(written)[1] == plain


def test_every_call_of_an_answer_is_measured():
    assert _measured('"\\u0416"', "{}", '"\\u00e9"') == ["f", '"Ж"', "f", "{}", "f", '"é"']


@pytest.mark.parametrize("arguments", ["", "{not json \\u0", "[" * 100_000 + "\\u0041", '"\\ud800"'])
def test_odd_inputs_of_tools_are_measured_too(arguments):
    import tiktoken

    from backend.app.services.inference import _encoded_length

    assert _encoded_length(tiktoken.get_encoding("cl100k_base"), _measured(arguments)[1]) >= bool(arguments)


@pytest.mark.parametrize("blank", [" ", "\t", "\u00a0", "\u3000"], ids=ascii)
def test_a_million_blanks_in_a_row_can_be_measured(blank):
    """tiktoken raises an error if it gets them at once."""
    import tiktoken

    from backend.app.services.inference import _encoded_length

    encoder = tiktoken.get_encoding("cl100k_base")
    tenth = len(encoder.encode(blank * 100_000))
    assert 10 * tenth <= _encoded_length(encoder, blank * 1_000_000 + "x") <= 10 * tenth + 1


@pytest.mark.parametrize("arguments", [
    '{"a": "' + "x" * 201 + '", "a": "\\u0041"}', '{"a":' + " " * 201 + '"\\u0041"}', '{"a": "' + "x" * 201 + '\\u004"}',
    '"' + "\\u0001" * 40 + '"', '"' + "\\u0022\\u005c" * 60 + '"',
], ids=["repeated key", "spaces", "broken escape", "control characters", "quotes and backslashes"])
async def test_a_long_input_of_a_tool_cannot_hide(world, arguments, monkeypatch):
    """All of it goes to the model server, also what is lost when it is parsed."""
    from backend.app.settings import get_settings

    monkeypatch.setattr(get_settings(), "tokenize_max_input_chars", 200)
    messages = _called("/v1/tokenize", "")
    messages[1]["tool_calls"][0]["function"]["arguments"] = arguments
    assert (await world.post("/v1/tokenize", {"model": "org/Model", "messages": messages})).status_code == 413
    assert world.asked == []


@pytest.mark.parametrize("engine", ["vllm", "ollama"])
async def test_a_long_conversation_with_a_special_token_is_shortened(world, engine):
    from backend.app.core.translators.openai_in import OpenAIInTranslator
    from backend.app.services.inference import InferenceService

    world.broken = True  # the vLLM server cannot count: both get the estimate
    old = [{"role": "user", "content": SPECIAL + " word" * 5000}, {"role": "assistant", "content": SPECIAL}]
    request = OpenAIInTranslator.translate_chat_request(
        {"model": "org/Model", "max_tokens": 500, "messages": [*old, {"role": "user", "content": SPECIAL}]})
    request.auto_truncate = True
    await InferenceService(None).cap_max_tokens(request, getattr(world, engine), 4096)
    assert [m.content for m in request.messages] == [SPECIAL, SPECIAL]  # without the long one
    assert request.max_tokens == 500


@pytest.mark.parametrize("stream", [False, True])
async def test_an_answer_names_the_model_as_the_client_did(world, monkeypatch, stream):
    from backend.app.services.inference import InferenceService

    seen = []

    async def answer(self, canonical, *_a, **_kw):
        seen.append(canonical)
        return {"id": "x", "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}]}

    async def pieces(self, canonical, *_a, **_kw):
        seen.append(canonical)
        yield b'data: {"choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}]}\n\n'

    monkeypatch.setattr(InferenceService, "enforce_prompt_dlp", AsyncMock())
    monkeypatch.setattr(InferenceService, "chat_completion", answer)
    monkeypatch.setattr(InferenceService, "stream_chat_completion", pieces)
    r = await world.post("/v1/messages", {"model": "best", "max_tokens": 5, "stream": stream, **HELLO})
    message = json.loads(r.text.split("data: ")[1].split("\n")[0])["message"] if stream else r.json()
    assert message["model"] == "best"
    [sent] = seen
    assert (sent.model, sent.user_id, sent.api_key_id) == ("org/Model", 1, 1)
    assert sent.request_id.startswith("msg_")


@pytest.mark.parametrize("path,number", [(COUNT[0], "input_tokens"), ("/v1/tokenize", "count")])
class TestBothCounters:
    async def test_the_model_server_is_asked_for_the_real_name_not_the_alias(self, world, path, number):
        r = await world.post(path, {"model": "best", **HELLO})
        assert r.json()[number] == 321
        assert [sent["model"] for _, sent in world.asked] == ["org/Model"]
        assert world.quota.await_args.kwargs["model"] == "org/Model"

    async def test_a_vllm_server_is_preferred_because_it_can_count(self, world, path, number):
        world.servers = [world.ollama, world.vllm]
        r = await world.post(path, {"model": "org/Model", **HELLO})
        assert r.json()[number] == 321
        assert [url for url, _ in world.asked] == ["http://server-1/tokenize"]

    async def test_a_model_on_ollama_gets_an_estimate(self, world, path, number):
        world.servers = [world.ollama]
        r = await world.post(path, {"model": "org/Model", **HELLO})
        assert r.status_code == 200 and 0 < r.json()[number] < 50
        assert world.asked == []

    @pytest.mark.parametrize("keep", [True, False])
    async def test_earlier_reasoning_counts_only_if_the_model_gets_it(self, world, path, number, keep):
        world.keep_reasoning = keep
        await world.post(path, {"model": "org/Model", "messages": _after(path, THOUGHT)})
        [(_, sent)] = world.asked
        assert (THOUGHT in json.dumps(sent)) is keep

    async def test_the_row_of_the_chosen_server_decides_about_reasoning(self, world, path, number):
        """Rows can differ between servers. Then only the last step knows."""
        world.overrides = {True, False}
        await world.post(path, {"model": "org/Model", "messages": _after(path, THOUGHT)})
        [(_, sent)] = world.asked
        assert THOUGHT not in json.dumps(sent)

    @pytest.mark.parametrize("messages", [
        lambda path: [{"role": "user", "content": "x" * 201}], lambda path: _called(path, "x" * 201)], ids=["text", "tool call"])
    async def test_a_very_long_input_is_refused(self, world, path, number, messages, monkeypatch):
        from backend.app.settings import get_settings

        monkeypatch.setattr(get_settings(), "tokenize_max_input_chars", 200)
        r = await world.post(path, {"model": "org/Model", "messages": messages(path)})
        assert (r.status_code, r.json()) == (413, {"detail": "Input too large to tokenize"})
        assert world.asked == []

    async def test_reasoning_that_is_not_sent_does_not_make_the_input_too_long(self, world, path, number, monkeypatch):
        from backend.app.settings import get_settings

        monkeypatch.setattr(get_settings(), "tokenize_max_input_chars", 200)
        r = await world.post(path, {"model": "org/Model", "messages": _after(path, "x" * 201)})
        assert r.status_code == 200

    @pytest.mark.parametrize("server", ["ollama", "vllm that cannot count"])
    async def test_the_name_of_a_special_token_is_a_text_like_any_other(self, world, path, number, server):
        world.broken = True
        world.servers = [world.ollama if server == "ollama" else world.vllm]
        r = await world.post(path, {"model": "org/Model", "messages": [{"role": "user", "content": SPECIAL}]})
        assert r.status_code == 200, r.text
        assert 10 < r.json()[number] < 50

    async def test_an_estimate_includes_what_tools_were_called_with(self, world, path, number):
        world.servers = [world.ollama]
        short, long = [(await world.post(path, {"model": "org/Model", "messages": _called(path, "a word " * n)})).json()[number]
                       for n in (1, 1001)]
        assert 1000 <= long - short <= 2100

    async def test_no_database_connection_is_held_while_the_model_server_counts(self, world, path, number):
        await world.post(path, {"model": "org/Model", **HELLO})
        assert world.steps[:2] == ["commit", "model server"]

    async def test_thinking_is_set_as_for_a_real_request(self, world, path, number):
        """The chat template can depend on it. Models with a switch have it off
        unless the client asks for it."""
        from backend.app.core.translators import VLLMOutTranslator
        from backend.app.core.translators.anthropic_in import AnthropicInTranslator
        from backend.app.core.translators.openai_in import OpenAIInTranslator
        from backend.app.services.inference import apply_reasoning_policy
        from backend.app.settings import get_settings

        read = AnthropicInTranslator.translate_messages_request if path == COUNT[0] else OpenAIInTranslator.translate_chat_request
        on = {"thinking": {"type": "enabled", "budget_tokens": 20000}} if path == COUNT[0] else {"reasoning_effort": "high"}
        for body in ({"model": "qwen/qwen3.8-27b", **HELLO}, {"model": "qwen/qwen3.8-27b", **HELLO, **on}):
            assert (await world.post(path, body)).status_code == 200
            real = read(body)
            await apply_reasoning_policy(real, real.model, None, get_settings())
            real = VLLMOutTranslator.translate_chat_request(real)
            sent = world.asked[-1][1]
            for key in ("chat_template_kwargs", "reasoning_effort"):
                assert sent.get(key) == real.get(key), key
        assert world.asked[0][1]["chat_template_kwargs"] != world.asked[1][1].get("chat_template_kwargs")

    async def test_the_last_server_went_down_a_moment_ago(self, world, path, number):
        world.servers = []
        assert (await world.post(path, {"model": "org/Model", **HELLO})).status_code == 503


@pytest.mark.parametrize("path", [*COUNT, "/v1/messages"])
class TestErrors:
    @pytest.mark.parametrize("model,code,kind", [("gone", 503, "overloaded_error"), ("never", 404, "not_found_error")])
    async def test_a_model_no_server_has(self, world, path, model, code, kind):
        r = await world.post(path, {"model": model, "max_tokens": 5, **HELLO})
        assert r.status_code == code
        assert r.json()["type"] == "error" and r.json()["error"]["type"] == kind
        assert model in r.json()["error"]["message"]
        assert ("Retry-After" in r.headers) is (code == 503)
        world.quota.assert_not_awaited()

    @pytest.mark.parametrize("body,words", [
        ("{", "Invalid JSON body"), ([], "Invalid request format"), (HELLO, "Invalid request format"),
        ({"model": "org/Model", "messages": [{"content": "no role"}]}, "Invalid request format"),
    ])
    async def test_a_request_that_cannot_be_read(self, world, path, body, words):
        r = await world.post(path, body)
        assert r.status_code == 400 and r.json()["detail"].startswith(words)
        assert world.asked == []

    async def test_an_api_key_is_required(self, world, path):
        from backend.app.api.auth import authenticate_request

        del world.app.dependency_overrides[authenticate_request]
        assert (await world.post(path, {"model": "org/Model", **HELLO})).status_code == 401
