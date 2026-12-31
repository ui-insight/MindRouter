############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_stream_errors.py: errors and length limits that a model server reports
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""What a model server says at the end of an answer must reach the client.

* An error inside a stream that began with 200. The client used to see an
  answer that just ended, and the request was recorded as completed.
* A stream that just stops, without the server's end mark. The same.
* An Ollama server's "length". It was reported as a normal "stop".
* A tool call in an Ollama server's stream. That was a "stop" too, and two calls
  ran together into one.
* The blocks of an answer on /v1/messages: each with its own number, one at a time.
* A tool call that vLLM streams in pieces, on /api/chat. Each piece became a call
  of its own, without arguments.

Requests over HTTP to the real addresses. The model servers are faked at the
HTTP level, so routing's retries and the reading of the streams are real.
Login, database, quota, DLP gate and the choice of a server are faked.
"""

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from backend.app.core.text_stream import BackendStreamError, raise_for_stream_error, whole_tool_calls
from backend.app.db.models import BackendEngine

VLLM, OLLAMA = BackendEngine.VLLM, BackendEngine.OLLAMA
DIED = "The model server reported an error: engine died"
CALL = {"function": {"name": "look", "arguments": {"q": 1}}}
CALL_2 = {"id": "call_b", "function": {"name": "find", "arguments": {"q": 2}}}


def _sse(*events):
    return "".join(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in events)


def _chunk(delta, finish=None, **more):
    return {"id": "x", "object": "chat.completion.chunk", "created": 7, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **more}


def _lines(*lines):
    return "".join(json.dumps(line) + "\n" for line in lines)


def _line(content="", **more):
    return {"model": "m", "message": {"role": "assistant", "content": content}, "done": False, **more}


def _end(reason="stop", content="", **message):
    line = {**_line(content), "done": True, "done_reason": reason, "prompt_eval_count": 3, "eval_count": 2}
    line["message"].update(message)
    return line


VLLM_ERROR = {"error": {"message": "engine died", "type": "InternalServerError", "param": None, "code": 500}}
SAY = {VLLM: _sse(_chunk({"role": "assistant", "content": ""}), _chunk({"content": "The answer"})),
       OLLAMA: _lines(_line("The "), _line("answer"))}
ERROR = {VLLM: _sse(VLLM_ERROR, "[DONE]"), OLLAMA: _lines({"error": "engine died"})}
GOOD = {VLLM: _sse(_chunk({"role": "assistant", "content": ""}), _chunk({"content": "fine"}, "stop"), "[DONE]"),
        OLLAMA: _lines(_line("fine"), _end())}


@pytest.fixture
async def world(monkeypatch):
    from backend.app.api import anthropic_api, ollama_api, responses_api, v1_openai
    from backend.app.api.auth import authenticate_request
    from backend.app.db import crud
    from backend.app.db.session import get_async_db
    from backend.app.services import dlp_worker, inference
    from backend.app.settings import get_settings

    monkeypatch.setattr(get_settings(), "secret_key", "k3" * 24)  # importing main starts the app
    from backend.app.main import app

    w = NS(engine=VLLM, answers=[], asked=[], sent=[], completed=[], failed=[], released=[], charged=[], scanned=[])
    registry = MagicMock(report_live_success=AsyncMock(), latency_tracker=AsyncMock())
    registry.resolve_alias.side_effect = lambda m: (m, None)

    async def released(_job, backend_id):
        w.released.append(backend_id)

    async def scan(request_id):
        w.scanned.append((request_id, len(w.failed)))

    monkeypatch.setattr(dlp_worker, "enqueue_for_dlp", scan)
    scheduler = MagicMock(on_job_failed=released)
    monkeypatch.setattr(inference, "get_registry", lambda: registry)
    monkeypatch.setattr(inference, "get_scheduler", lambda: scheduler)
    monkeypatch.setattr(crud, "get_config_json", AsyncMock(side_effect=lambda _db, key, default=None: default))
    monkeypatch.setattr(crud, "create_request", AsyncMock(return_value=NS(
        id=1, request_uuid="req-1", user_id=1, api_key_id=1)))
    for name in ("apply_reasoning_history_policy", "apply_reasoning_policy", "apply_sampling_policy"):
        monkeypatch.setattr(inference, name, AsyncMock())

    async def route(self, _job, _user, _modality=None, exclude_backend_ids=None, max_wait=None):
        backend_id = 1 + len(exclude_backend_ids or ())
        return NS(id=backend_id, engine=w.engine, url=f"http://server-{backend_id}"), None

    def answer(request):
        w.asked.append(request.url.host)
        w.sent.append(request.content)
        body = w.answers.pop(0)
        return httpx.Response(200, json=body) if isinstance(body, dict) else httpx.Response(200, content=body.encode())

    async def complete_stream(self, _ids, _backend, content, _count, _job, **kw):
        w.completed.append((content, kw["finish_reason"]))

    async def fail(self, _row, message, request_ids=None):
        w.failed.append(message)

    async def charge(self, backend_id, _charged):
        w.charged.append(backend_id)

    for name, value in dict(
        _check_quota=AsyncMock(), enforce_prompt_dlp=AsyncMock(), _release_request_session=AsyncMock(),
        _route_request=route, _complete_request=AsyncMock(), _complete_streaming_request=complete_stream,
        _do_fail_db=fail, _charge_live_failure=charge,
        _make_inference_client=lambda self, **_kw: httpx.AsyncClient(transport=httpx.MockTransport(answer)),
    ).items():
        monkeypatch.setattr(inference.InferenceService, name, value)
    for module in (v1_openai, ollama_api, anthropic_api, responses_api):
        monkeypatch.setattr(module, "get_registry", lambda: registry)
        monkeypatch.setattr(module, "model_availability", AsyncMock(return_value=module.AVAILABLE))
    monkeypatch.setitem(app.dependency_overrides, authenticate_request, lambda: (NS(id=1), NS(id=1)))
    monkeypatch.setitem(app.dependency_overrides, get_async_db, lambda: AsyncMock())

    async def ask(path, engine, *answers, stream=True, **more):
        w.engine, w.answers = engine, list(answers)
        body = {"model": "m", "stream": stream}
        if path == "/v1/responses":
            body.update(input="p", store=False)
        elif path in ("/v1/completions", "/api/generate"):
            body.update(prompt="p")
        else:
            body.update(messages=[{"role": "user", "content": "p"}], max_tokens=50)
        body.update(more)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            r = await client.post(path, json=body)
        assert r.status_code == 200, r.text
        if not stream:
            return r.json()
        lines = [line.removeprefix("data:").strip() for line in r.text.split("\n")
                 if line.startswith("data:") or path.startswith("/api/")]
        return [json.loads(line) for line in lines if line and line != "[DONE]"]

    w.ask = ask
    return w


def _text(events):
    """The text in a stream, in any of the formats."""
    out = ""
    for e in events:
        if e.get("choices"):
            choice = e["choices"][0]
            out += choice.get("text") or choice.get("delta", {}).get("content") or ""
        elif "done" in e:
            out += e["response"] if "response" in e else e["message"]["content"]
        elif e.get("type") == "content_block_delta":
            out += e["delta"]["text"]
        elif e.get("type") == "response.output_text.delta":
            out += e["delta"]
    return out


OPENAI_ERROR = {"error": {"message": DIED, "type": "backend_error", "code": 502}}
LAST_EVENT = {
    "/v1/chat/completions": OPENAI_ERROR,
    "/v1/completions": OPENAI_ERROR,
    "/v1/messages": {"type": "error", "error": {"type": "api_error", "message": DIED}},
    "/api/chat": {"error": DIED},
    "/api/generate": {"error": DIED},
}


@pytest.mark.parametrize("engine", [VLLM, OLLAMA])
@pytest.mark.parametrize("path", [*LAST_EVENT, "/v1/responses"])
async def test_an_error_during_the_answer_reaches_the_client(world, path, engine):
    events = await world.ask(path, engine, SAY[engine] + ERROR[engine])
    assert _text(events) == "The answer"
    if path == "/v1/responses":
        assert (events[-1]["type"], events[-1]["response"]["status"]) == ("response.failed", "failed")
        assert events[-1]["response"]["error"]["message"] == DIED
    else:
        assert events[-1] == LAST_EVENT[path]
    assert (world.completed, world.failed, world.released) == ([], [DIED], [1])
    assert world.asked == ["server-1"], "an answer that has begun is not started again"


@pytest.mark.parametrize("engine", [VLLM, OLLAMA])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/api/chat"])
async def test_an_error_before_the_answer_is_tried_on_another_server(world, path, engine):
    events = await world.ask(path, engine, ERROR[engine], GOOD[engine])
    assert _text(events) == "fine" and not any("error" in e for e in events)
    assert world.asked == ["server-1", "server-2"]
    assert (world.released, world.charged, world.failed) == ([1], [1], [])
    assert world.completed == [("fine", "stop")]


async def test_a_fault_of_the_request_is_not_tried_again(world):
    refused = _sse({"error": {"message": "too long", "type": "BadRequestError", "code": 400}}, "[DONE]")
    [event] = await world.ask("/v1/chat/completions", VLLM, refused)
    assert event["error"] == {"message": "too long", "type": "backend_error", "code": 400}
    assert (world.asked, world.charged, len(world.failed)) == (["server-1"], [], 1)

    assert await world.ask("/api/chat", VLLM, refused) == [{"error": "too long"}]
    *_, event = await world.ask("/v1/messages", VLLM, SAY[VLLM] + refused)
    assert event["error"] == {"type": "invalid_request_error", "message": "The model server reported an error: too long"}


@pytest.mark.parametrize("engine,servers,kind,text", [
    # The same detailed error twice counts as the request's fault, a short one does not.
    (VLLM, 2, "invalid_request_error", "This request could not be processed"),
    (OLLAMA, 3, "api_error", DIED),
])
async def test_an_error_before_the_answer_on_every_server(world, engine, servers, kind, text):
    """As for answers with status 500. On /v1/messages, such a request looked
    like an empty answer that ended normally."""
    events = await world.ask("/v1/messages", engine, *[ERROR[engine]] * 3)
    assert [e["type"] for e in events] == ["message_start", "error"]
    assert events[1]["error"]["type"] == kind and text in events[1]["error"]["message"]
    assert len(world.asked) == servers and len(world.failed) == 1


@pytest.mark.parametrize("code,kind", [
    (400, "invalid_request_error"), (422, "invalid_request_error"), (429, "rate_limit_error"),
    (502, "api_error"), (503, "overloaded_error"), (None, "api_error"),
])
def test_the_error_types_of_anthropic(code, kind):
    from backend.app.api.anthropic_api import _stream_error

    assert _stream_error({"message": "bad", "code": code}) == {"type": "error", "error": {"type": kind, "message": "bad"}}


def test_the_chat_page_keeps_the_error_out_of_the_answer():
    """In the answer's text, an open code block or the normalized text would hide it."""
    page = (Path(__file__).parents[2] / "dashboard" / "templates" / "chat.html").read_text()
    handler = page[page.index("if (chunk.error) {"):page.index("if (chunk.normalized_content) {")]
    assert "chunk.error.message" in handler and "streamError = msg;" in handler
    assert "appendStreamDelta" not in handler and "break;" not in handler
    assert "if (streamError) showStreamError(streamError);" in page
    assert "el.textContent = `Error: ${message}`" in page, "never as HTML"


def test_the_chat_page_writes_an_answer_into_its_own_conversation():
    """It wrote into the last answer on the screen, whichever conversation that was."""
    page = (Path(__file__).parents[2] / "dashboard" / "templates" / "chat.html").read_text()
    assert "querySelectorAll('.message-assistant" not in page
    switch = page[page.index("async function switchConversation(id)"):page.index("function selectModel(model)")]
    assert switch.index("showKeptAnswer(kept);") < switch.index("await fetch(")
    assert switch.count("if (currentLoad !== load) return;") == 2, "after loading, and when that failed"
    send = page[page.index("async function sendMessage()"):page.index("appendMessageEl('user', text")]
    assert send.index("if (isStreaming || currentLoad) return;") < send.index("isStreaming = true;") < send.index("await createConversation()")
    streaming = page[page.index("function initStreamingEls()"):page.index("function addCopyButtons(")]
    assert "scrollToBottom" not in streaming, "a background answer must not scroll another conversation"
    remove = page[page.index("async function deleteConversation(id)"):page.index("async function switchConversation(id)")]
    assert remove.index("method: 'DELETE'") < remove.index("abortController.abort()"), "saving could block it"


def _part(page, start, end):
    return page[page.index(start):page.index(end, page.index(start))]


def test_the_chat_page_keeps_what_the_user_chose_and_typed():
    page = (Path(__file__).parents[2] / "dashboard" / "templates" / "chat.html").read_text()
    switch = _part(page, "async function switchConversation(id)", "function selectModel(model)")
    assert "activeConvId = null;" in switch[switch.index("} catch (e) {"):], "it looks like a new chat then"
    assert "updateThinkingControls();" in _part(page, "function selectModel(model)", "function showKeptAnswer(")
    controls = _part(page, "function updateThinkingControls()", "modelSelect.addEventListener('change'")
    assert "levels.includes(chosenLevel) ? chosenLevel" in controls and "chosenLevel = e.target.value" in controls
    changed = _part(page, "modelSelect.addEventListener('change'", "attachBtn.addEventListener(")
    assert "liveAnswer.model = modelSelect.value;" in changed and "newChatModel = modelSelect.value;" in changed
    send = _part(page, "async function sendMessage()", "// Event listeners")
    assert send.index("querySelector('.uploading-overlay')") < send.index("inputEl.value = '';") < send.index("await createConversation()")
    assert "[text, inputEl.value]" in _part(send, "if (!conv) {", "activeConvId = conv.id;"), "the text comes back"
    assert "selectModel(newChatModel);" in send
    upload = _part(page, "async function uploadFiles(", "pendingFiles.push(data);")
    assert upload.index("of queue) addFileChip(") < upload.index("await fetch("), "Send waits for every file"
    assert "removed before its turn" in upload and "removed meanwhile" in upload
    assert "if (!el.querySelector('.uploading-overlay')) el.remove();" in _part(page, "function clearPendingFiles()", "Drag and drop")
    assert "const files = Array.from(fileList);" in page, "the input empties its own list"


def test_the_chat_page_keeps_what_the_user_can_see():
    page = (Path(__file__).parents[2] / "dashboard" / "templates" / "chat.html").read_text()
    load = _part(page, "async function loadConversations()", "async function createConversation()")
    assert "if (!res.ok) throw" in load and "conversations = [];" not in load
    assert "if (e.detail < 2) deleteConversation(conv.id);" in page, "a double click would delete two"
    remove = _part(page, "async function deleteConversation(id)", "async function switchConversation(id)")
    assert remove.index("if (!res.ok) throw") < remove.index("conversations.splice(index, 0, conv);")
    assert "if (!res.ok) throw" in _part(page, "async function createConversation()", "async function deleteConversation(id)")
    send = _part(page, "async function sendMessage()", "// Event listeners")
    assert "streamError = e.message;" in send and "unseenFailures.set(liveAnswer.convId, liveAnswer);" in send
    final = _part(page, "function finalizeAssistantMessage(content)", "// Finalize thinking block")
    assert "if (content) addCopyResponseButton(" in final and "if (content && voiceTtsEnabled) addTTSButton(" in final


STOPPED = "The model server stopped before the answer was complete"


@pytest.mark.parametrize("engine", [VLLM, OLLAMA])
@pytest.mark.parametrize("path", [*LAST_EVENT, "/v1/responses"])
async def test_an_answer_that_just_stops_is_an_error(world, path, engine):
    events = await world.ask(path, engine, SAY[engine])
    assert _text(events) == "The answer"
    if path == "/v1/responses":
        assert events[-1]["type"] == "response.failed" and events[-1]["response"]["error"]["message"] == STOPPED
    else:
        assert events[-1] == json.loads(json.dumps(LAST_EVENT[path]).replace(DIED, STOPPED))
    assert (world.completed, world.failed, world.released) == ([], [STOPPED], [1])


@pytest.mark.parametrize("engine", [VLLM, OLLAMA])
@pytest.mark.parametrize("path,empty", [
    ("/v1/chat/completions", ""), ("/v1/chat/completions", "\n"), ("/v1/chat/completions", _sse("[DONE]")),
    ("/api/chat", ""), ("/api/chat", "\n"),
])
async def test_an_empty_stream_is_tried_on_another_server(world, path, engine, empty):
    """It was neither completed nor failed, and kept its place on the server."""
    events = await world.ask(path, engine, empty, GOOD[engine])
    assert _text(events) == "fine" and world.completed == [("fine", "stop")]
    assert (world.asked, world.released, world.failed) == (["server-1", "server-2"], [1], [])

    world.asked.clear()
    [event] = await world.ask(path, engine, empty, empty, empty)
    assert STOPPED in json.dumps(event) and len(world.failed) == 1
    assert world.asked == ["server-1", "server-2", "server-3"], "not blamed on the request"


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/api/chat"])
@pytest.mark.parametrize("end", [_sse(_chunk({}, "stop")), _sse("[DONE]"), _sse(_chunk({}, "stop"), "[DONE]")])
async def test_either_end_mark_of_vllm_is_enough(world, path, end):
    assert _text(await world.ask(path, VLLM, SAY[VLLM] + end)) == "The answer"
    assert [text for text, _ in world.completed] == ["The answer"] and world.failed == []


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
@pytest.mark.parametrize("reason", ["load", "unload"])
async def test_loading_a_model_is_a_complete_answer(world, path, reason):
    """Ollama answers a request without messages in one line, without a line break."""
    line = json.dumps({"model": "m", "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": reason})
    [event] = await world.ask(path, OLLAMA, line, messages=[])
    assert event == json.loads(line) if path == "/api/chat" else event["choices"][0]["finish_reason"] == "stop"
    assert (len(world.completed), world.asked, world.failed, world.charged) == (1, ["server-1"], [], [])


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
@pytest.mark.parametrize("engine,end", [
    (VLLM, "data: [DONE]"), (VLLM, "data: " + json.dumps(_chunk({}, "stop"))), (OLLAMA, _lines(_end()).rstrip()),
])
async def test_the_last_line_counts_without_a_line_break(world, path, engine, end):
    assert _text(await world.ask(path, engine, SAY[engine] + end)) == "The answer"
    assert len(world.completed) == 1 and world.failed == []
    # A line that was cut in the middle is no end.
    events = await world.ask(path, engine, SAY[engine] + end[:-3])
    assert STOPPED in json.dumps(events[-1]) and len(world.failed) == 1


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/api/chat"])
@pytest.mark.parametrize("engine", [VLLM, OLLAMA])
async def test_dlp_still_scans_what_the_server_broke_off(world, path, engine):
    """It did when these counted as completed. After the failure is recorded."""
    await world.ask(path, engine, SAY[engine] + ERROR[engine])
    await world.ask(path, engine, SAY[engine])
    assert world.scanned == [(1, 1), (1, 2)]
    refused = _sse({"error": {"message": "too long", "code": 400}})
    await world.ask(path, VLLM, refused)
    assert len(world.scanned) == 2, "nothing was processed"


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/api/chat"])
@pytest.mark.parametrize("odd", ['{"error": {"message": "bad", "x": Infinity}}', '{"error": "bad \\ud800"}'])
async def test_an_error_that_is_not_strict_json_is_retried(world, path, odd):
    assert _text(await world.ask(path, OLLAMA, odd + "\n", GOOD[OLLAMA])) == "fine"
    [event] = await world.ask(path, OLLAMA, *[odd + "\n"] * 3)
    assert event["error"] and len(world.failed) == 1


async def test_an_empty_error_field_is_not_an_error(world):
    body = _sse(_chunk({"content": "fine"}, error=None), _chunk({}, "stop", error=None), "[DONE]")
    assert _text(await world.ask("/v1/chat/completions", VLLM, body)) == "fine"
    assert (world.completed, world.failed) == ([("fine", "stop")], [])


@pytest.mark.parametrize("error,message,code", [
    ({"message": "bad", "code": 400}, "bad", 400),
    ({"message": "bad", "code": 500}, "bad", 502),
    ({"message": "bad", "code": "context_length_exceeded"}, "bad", 502),
    ({"kind": "odd"}, '{"kind": "odd"}', 502),
    ("bad", "bad", 502),
    ("x" * 5000, "x" * 2000, 502),
])
def test_what_an_error_becomes(error, message, code):
    with pytest.raises(BackendStreamError) as e:
        raise_for_stream_error({"error": error})
    assert e.value.body == {"error": error}, "the retry logic reads the server's own error"
    assert (str(e.value), e.value.status_code) == (f"The model server reported an error: {message}", code)


# -- an Ollama server's "length" ----------------------------------------------

@pytest.mark.parametrize("path,stream,read,want", [
    ("/v1/chat/completions", True, lambda r: r[-1]["choices"][0]["finish_reason"], "length"),
    ("/v1/chat/completions", False, lambda r: r["choices"][0]["finish_reason"], "length"),
    ("/v1/completions", True, lambda r: r[-1]["choices"][0]["finish_reason"], "length"),
    ("/v1/completions", False, lambda r: r["choices"][0]["finish_reason"], "length"),
    ("/v1/messages", True, lambda r: r[-2]["delta"]["stop_reason"], "max_tokens"),
    ("/v1/messages", False, lambda r: r["stop_reason"], "max_tokens"),
    ("/v1/responses", True, lambda r: r[-1]["response"]["incomplete_details"], {"reason": "max_output_tokens"}),
    ("/v1/responses", False, lambda r: r["incomplete_details"], {"reason": "max_output_tokens"}),
    ("/api/chat", True, lambda r: r[-1]["done_reason"], "length"),
    ("/api/generate", False, lambda r: r["done_reason"], "length"),
])
async def test_a_cut_off_answer_says_so(world, path, stream, read, want):
    answer = _lines(_line("The "), _end("length")) if stream else _end("length", "The ")
    assert read(await world.ask(path, OLLAMA, answer, stream=stream)) == want
    if stream:
        assert world.completed == [("The ", "length")]


@pytest.mark.parametrize("end,want", [
    (_end("stop", "a"), "stop"),
    (_end("load", "a"), "stop"),                        # not a reason OpenAI's clients know
    ({**_line("a"), "done": True}, "stop"),             # older servers give no reason
    (_end("stop", tool_calls=[CALL]), "tool_calls"),
    (_end("length", tool_calls=[CALL]), "length"),      # the call may be incomplete
])
@pytest.mark.parametrize("stream", [True, False])
async def test_the_other_reasons(world, end, want, stream):
    r = await world.ask("/v1/chat/completions", OLLAMA, _lines(end) if stream else end, stream=stream)
    assert (r[-1] if stream else r)["choices"][0]["finish_reason"] == want


# -- tool calls in an Ollama server's stream -----------------------------------

ONE_LINE = [{**_line(), "message": {"role": "assistant", "content": "", "tool_calls": [CALL, CALL_2]}}]
TWO_LINES = [{**_line(), "message": {"role": "assistant", "content": "", "tool_calls": [call]}} for call in (CALL, CALL_2)]


@pytest.mark.parametrize("lines", [ONE_LINE, TWO_LINES])
@pytest.mark.parametrize("reason,want", [("stop", ("tool_calls", "tool_use")), ("length", ("length", "max_tokens"))])
async def test_streamed_tool_calls_stay_apart_and_say_so(world, lines, reason, want):
    """Ollama sends the calls before the line that ends the answer."""
    body = _lines(*lines, _end(reason))
    events = await world.ask("/v1/chat/completions", OLLAMA, body)
    calls = [call for e in events for call in e["choices"][0]["delta"].get("tool_calls", [])]
    assert [(c["index"], c["id"], c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == [
        (0, "call_0", "look", {"q": 1}), (1, "call_b", "find", {"q": 2})]
    assert [e["choices"][0].get("finish_reason") for e in events] == [None] * len(lines) + [want[0]]

    events = await world.ask("/v1/messages", OLLAMA, body)
    blocks = {e["index"]: [e["content_block"]["name"], ""] for e in events if e["type"] == "content_block_start"}
    for e in events:
        if e["type"] == "content_block_delta":
            blocks[e["index"]][1] += e["delta"]["partial_json"]
    assert [(name, json.loads(args)) for name, args in blocks.values()] == [("look", {"q": 1}), ("find", {"q": 2})]
    assert events[-2]["delta"]["stop_reason"] == want[1]


async def test_streamed_tool_calls_in_the_responses_format(world):
    events = await world.ask("/v1/responses", OLLAMA, _lines(*TWO_LINES, _end()))
    assert events[-1]["type"] == "response.completed"
    assert [(o["name"], json.loads(o["arguments"])) for o in events[-1]["response"]["output"]] == [
        ("look", {"q": 1}), ("find", {"q": 2})]


async def test_a_call_in_the_last_line_and_none_at_all(world):
    r = await world.ask("/v1/chat/completions", OLLAMA, _lines(_line("Let me look."), _end(tool_calls=[CALL])))
    assert r[-1]["choices"][0]["finish_reason"] == "tool_calls"
    r = await world.ask("/v1/chat/completions", OLLAMA, _lines(_line("Hi"), _end()))
    assert r[-1]["choices"][0]["finish_reason"] == "stop", "the count starts anew for each answer"


# -- the blocks of an answer on /v1/messages -----------------------------------

def _delta(**delta):
    return _chunk(delta)


def _pieces(index, name, *arguments):
    """A call as vLLM streams it: the name first, then the arguments bit by bit."""
    first = {"index": index, "id": f"c{index}", "type": "function", "function": {"name": name, "arguments": ""}}
    return [_chunk({"content": None, "tool_calls": [piece]}) for piece in (
        first, *({"index": index, "function": {"arguments": a}} for a in arguments))]


THINK, TEXT = _delta(reasoning_content="hm"), _delta(content="Look:")
TOOL, TOOL_2 = (_delta(tool_calls=[{"index": i, "id": f"c{i}", "type": "function",
                                    "function": {"name": name, "arguments": json.dumps({"q": i})}}])
                for i, name in enumerate(("look", "find")))
LOOK, FIND = _pieces(0, "look", '{"q": "}', '"}'), _pieces(1, "find", '{"q"', ": 1}")


@pytest.mark.parametrize("pieces,want", [
    ([THINK, TOOL], ["thinking hm", 'look {"q": 0}']),
    ([THINK, TOOL, TOOL_2], ["thinking hm", 'look {"q": 0}', 'find {"q": 1}']),
    ([THINK, TEXT, TOOL], ["thinking hm", "text Look:", 'look {"q": 0}']),
    ([TEXT, THINK, TOOL], ["text Look:", "thinking hm", 'look {"q": 0}']),
    ([THINK, TEXT, THINK, TEXT], ["thinking hm", "text Look:", "thinking hm", "text Look:"]),
    ([THINK, THINK], ["thinking hmhm"]),
    ([TOOL, TEXT], ['look {"q": 0}', "text Look:"]),
    ([TOOL, THINK, TOOL_2, TEXT], ['look {"q": 0}', "thinking hm", 'find {"q": 1}', "text Look:"]),
    ([*LOOK, *FIND], ['look {"q": "}"}', 'find {"q": 1}']),
    ([*LOOK[:2], *FIND[:2]], ['look {"q": "}', 'find {"q"']),                # both cut off
    ([*_pieces(0, "now"), *FIND, TEXT], ["now ", 'find {"q": 1}', "text Look:"]),
])
@pytest.mark.parametrize("end", [[_chunk({}, "stop")], []])
async def test_every_block_has_its_own_index_and_ends_before_the_next(world, pieces, want, end):
    """A tool call right after thinking had the thinking's index, so the
    official client gave its arguments to the wrong block. And tool calls all
    stayed open until the end of the answer."""
    events = await world.ask("/v1/messages", VLLM, _sse(*pieces, *end, "[DONE]"))
    blocks, is_open = [], False
    for e in events[1:-2]:
        if e["type"] == "content_block_start":
            assert e["index"] == len(blocks) and not is_open
            is_open = True
            blocks.append([e["content_block"].get("name") or e["content_block"]["type"], ""])
        else:
            assert e["index"] == len(blocks) - 1 and is_open
        if e["type"] == "content_block_stop":
            is_open = False
        elif e["type"] == "content_block_delta":
            blocks[-1][1] += next(v for k, v in e["delta"].items() if k != "type")
    assert [" ".join(block) for block in blocks] == want
    assert not is_open and [e["type"] for e in events[-2:]] == ["message_delta", "message_stop"]


@pytest.mark.parametrize("pieces,want", [
    ([p for pair in zip(LOOK, FIND) for p in pair], ['look {"q": "}"}', 'find {"q": 1}']),
    ([*LOOK[:2], TEXT, LOOK[2], TEXT], ['look {"q": "}"}', "text Look:Look:"]),
    ([TOOL, TEXT, _delta(tool_calls=[{"index": 0, "id": "c0", "function": {"name": "look", "arguments": ""}}])],
     ['look {"q": 0}', "text Look:"]),
])
async def test_a_late_piece_reaches_its_own_call(world, pieces, want):
    """No server is known to mix the pieces of two calls. Nothing is lost then."""
    events = await world.ask("/v1/messages", VLLM, _sse(*pieces, _chunk({}, "tool_calls"), "[DONE]"))
    starts = [e["content_block"] for e in events if e["type"] == "content_block_start"]
    assert [" ".join([block.get("name") or block["type"], "".join(
        next(v for k, v in e["delta"].items() if k != "type")
        for e in events if e["type"] == "content_block_delta" and e["index"] == i)]) for i, block in enumerate(starts)] == want
    assert [e["index"] for e in events if e["type"] == "content_block_stop"] == list(range(len(want)))


# -- text in the middle of a tool call, as vLLM can send it ---------------------

BREAK, REST = _delta(content="\n"), LOOK[2]["choices"][0]["delta"]["tool_calls"]


def _order(events):
    """What came in which order, on /v1/messages or /v1/responses: a call when it ends."""
    order, blocks = [], {}
    for e in events:
        kind = e["type"]
        if kind == "content_block_start":
            blocks[e["index"]] = [e["content_block"].get("name") or e["content_block"]["type"], ""]
        elif kind == "content_block_delta":
            blocks[e["index"]][1] += next(v for k, v in e["delta"].items() if k != "type")
        elif kind == "content_block_stop":
            order.append(" ".join(blocks[e["index"]]))
        elif kind == "response.output_item.done":
            item = e["item"]
            order.append({"function_call": lambda: f"{item['name']} {item['arguments']}",
                          "message": lambda: "text " + item["content"][0]["text"],
                          "reasoning": lambda: "thinking " + item["content"][0]["text"]}[item["type"]]())
    return order


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/responses"])
@pytest.mark.parametrize("pieces,want", [
    # The line break between two calls, in the middle of the second one.
    ([TOOL, *_pieces(1, "find", '{"q": "a'), BREAK, _delta(tool_calls=[{"index": 1, "function": {"arguments": 'b"}'}}]), TEXT],
     ['look {"q": 0}', 'find {"q": "ab"}', "text \nLook:"]),
    ([*LOOK[:2], _delta(reasoning_content="hm", tool_calls=REST), *FIND], ['look {"q": "}"}', "thinking hm", 'find {"q": 1}']),
    ([*LOOK[:2], TEXT, _delta(tool_calls=[*REST, *FIND[0]["choices"][0]["delta"]["tool_calls"]]), *FIND[1:]],
     ['look {"q": "}"}', "text Look:", 'find {"q": 1}']),
    ([*LOOK[:2], THINK, BREAK, LOOK[2]], ['look {"q": "}"}', "thinking hm", "text \n"]),
])
@pytest.mark.parametrize("end", [[_chunk({}, "tool_calls")], []])
async def test_a_call_does_not_end_in_the_middle(world, path, pieces, want, end):
    """The call ended there, with half of its arguments. On /v1/responses, the
    other half became a second call, without a name."""
    events = await world.ask(path, VLLM, _sse(*pieces, *end, "[DONE]"))
    assert _order(events) == want


async def test_the_last_piece_beside_text_and_the_finish_reason(world):
    last = _chunk({"content": "Look:", "tool_calls": REST}, "tool_calls", usage={"prompt_tokens": 3, "completion_tokens": 9})
    events = await world.ask("/v1/messages", VLLM, _sse(*LOOK[:2], last, "[DONE]"))
    assert _order(events) == ['look {"q": "}"}', "text Look:"]
    assert events[-2]["delta"]["stop_reason"] == "tool_use" and events[-2]["usage"]["output_tokens"] == 9


@pytest.mark.parametrize("more,seen", [(1, 0), (3, 0), (4, 4), (9, 9)])
async def test_at_most_three_pieces_wait_for_a_call(more, seen):
    """A call that is never completed must not hold back the answer."""
    async def chunks():
        for chunk in (*LOOK[:2], *[TEXT] * more):
            yield json.loads(json.dumps(chunk))
        sent.append("end")

    sent = []
    async for chunk in whole_tool_calls(chunks()):
        sent.append(chunk["choices"][0]["delta"].get("content"))
    assert sent == [None, None, *["Look:"] * seen, "end", *["Look:"] * (more - seen)]


async def test_what_waits_comes_before_an_error(world):
    events = await world.ask("/v1/messages", VLLM, _sse(*LOOK[:2], TEXT, VLLM_ERROR, "[DONE]"))
    assert [e["type"] for e in events[-2:]] == ["content_block_delta", "error"] and events[-2]["delta"]["text"] == "Look:"


async def test_what_waits_comes_before_a_broken_connection():
    async def chunks():
        for chunk in (*LOOK[:2], TEXT):
            yield json.loads(json.dumps(chunk))
        raise httpx.ReadTimeout("silent")

    sent = []
    with pytest.raises(httpx.ReadTimeout):
        async for chunk in whole_tool_calls(chunks()):
            sent.append(chunk["choices"][0]["delta"].get("content"))
    assert sent == [None, None, "Look:"]


async def test_the_results_follow_the_calls_in_the_next_request():
    """Text after the calls became a message between them and their results, and
    chat templates such as Gemma 4's leave the results out then."""
    from backend.app.core.translators.responses_in import ResponsesInTranslator

    def call(n):
        return {"type": "function_call", "call_id": n, "name": "look", "arguments": "{}"}

    def said(text):
        return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}

    def result(n):
        return {"type": "function_call_output", "call_id": n, "output": f"result {n}"}

    def translate(*items):
        request = ResponsesInTranslator.translate_responses_request({"model": "m", "input": list(items)})
        return [(m.role.value, m.content, [c.id for c in m.tool_calls or ()]) for m in request.messages]

    results = [("tool", "result a", []), ("tool", "result b", [])]
    assert translate(said("Both."), call("a"), call("b"), said("\n"), result("a"), result("b")) == [
        ("assistant", "Both.\n", ["a", "b"]), *results]
    assert translate(call("a"), said("Look:"), call("b"), result("a"), result("b"), said("Done.")) == [
        ("assistant", "Look:", ["a", "b"]), *results, ("assistant", "Done.", [])]
    assert translate(said("One."), said("Two."), {"role": "user", "content": "p"}) == [
        ("assistant", "One.", []), ("assistant", "Two.", []), ("user", "p", [])]


async def test_other_answers_of_the_same_request_do_not_wait():
    """With n=2, the pieces of both arrive in turn."""
    async def chunks():
        for chunk in (*LOOK[:2], {**TEXT, "choices": [{**TEXT["choices"][0], "index": 1}]}, {**TEXT, "choices": []}, LOOK[2]):
            yield chunk

    assert [c async for c in whole_tool_calls(chunks())] == [c async for c in chunks()]


@pytest.mark.parametrize("pieces,want", [
    ([_delta(content="<p>One</p>"), _delta(content="\n<"), _chunk({}, "length")], ("", "<p>One</p>\n<")),
    ([_delta(content="a <th"), TOOL, _chunk({}, "tool_calls")], ("", "a <th")),
    ([_delta(content="<think>b</"), _chunk({}, "length")], ("b</", "")),
    ([_delta(content="<thi"), _delta(content="nk>b</th"), _delta(content="ink>c"), _chunk({}, "stop")], ("b", "c")),
])
async def test_the_start_of_a_tag_at_the_end_is_text(world, pieces, want):
    """It was held back in case it became <think>, and then forgotten."""
    events = await world.ask("/v1/chat/completions", VLLM, _sse(*pieces, "[DONE]"))
    deltas = [e["choices"][0]["delta"] for e in events if e["choices"]]
    assert ("".join(d.get("reasoning_content") or "" for d in deltas), "".join(d.get("content") or "" for d in deltas)) == want


@pytest.mark.parametrize("other", [_chunk({}, "stop"), TOOL, _delta(content="yes")])
async def test_each_answer_keeps_its_own_start_of_a_tag(world, other):
    """With n=2, the "<" of one answer went to the other."""
    other = {**other, "choices": [{**other["choices"][0], "index": 1}]}
    events = await world.ask("/v1/chat/completions", VLLM, _sse(
        _delta(content="a <"), other, _delta(content=" b <thi"), other, _delta(content="nk>hm</think>c"),
        _chunk({}, "stop"), "[DONE]"), n=2)
    deltas = [e["choices"][0]["delta"] for e in events if e["choices"] and e["choices"][0]["index"] == 0]
    assert "".join(d.get("content") or "" for d in deltas) == "a < b c"
    assert "".join(d.get("reasoning_content") or "" for d in deltas) == "hm"


@pytest.mark.parametrize("arguments,status", [('{"q": 1}', "completed"),("", "completed"), ('{"q": "}', "incomplete")])
@pytest.mark.parametrize("reason", ["tool_calls", "length"])
async def test_a_call_that_was_cut_off_is_not_completed_on_v1_responses(world, arguments, status, reason):
    """vLLM says "tool_calls" for that too, so the reason does not show it."""
    events = await world.ask("/v1/responses", VLLM, _sse(*_pieces(0, "look", arguments), _chunk({}, reason), "[DONE]"))
    call = {"id": "c0", "type": "function", "function": {"name": "look", "arguments": arguments}}
    whole = await world.ask("/v1/responses", VLLM, stream=False, *[{**_chunk({}), "choices": [{
        "index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [call]}, "finish_reason": reason}]}])
    done = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    assert [item["status"] for item in (*done, *events[-1]["response"]["output"], *whole["output"])] == [status] * 3


# -- vLLM's tool calls for Ollama's clients ------------------------------------

USAGE = {**_chunk({}), "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
BOTH = [*_pieces(0, "look", '{"q', '": 1}'), *_pieces(1, "find", '{"q": ', "2", "}")]


@pytest.mark.parametrize("pieces,reason,want,done_reason", [
    (BOTH, "tool_calls", [("look", {"q": 1}), ("find", {"q": 2})], "tool_calls"),
    (_pieces(0, "now"), "tool_calls", [("now", {})], "tool_calls"),          # takes no arguments
    # Cut off by the token limit. vLLM says "tool_calls" for that, too.
    (BOTH[:-1], "tool_calls", [("look", {"q": 1})], "length"),
    (_pieces(0, "look", '{"q'), "tool_calls", [], "length"),
    (_pieces(0, "look", '{"q'), "length", [], "length"),
    (_pieces(0, "look"), "length", [], "length"),                            # right after the name
    ([*_pieces(0, "now"), *_pieces(1, "look", '{"q')], "length", [("now", {})], "length"),
    (_pieces(0, "now", "null"), "tool_calls", [("now", {})], "tool_calls"),
    (_pieces(0, "odd", "[1]"), "tool_calls", [], "length"),                  # Ollama's client would fail
    (_pieces(0, "run", '{"code": "a\nb"}'), "tool_calls", [("run", {"code": "a\nb"})], "tool_calls"),
])
@pytest.mark.parametrize("done", [["[DONE]"], []])
async def test_ollama_clients_get_whole_tool_calls_from_vllm(world, pieces, reason, want, done_reason, done):
    events = await world.ask("/api/chat", VLLM, _sse(_chunk({"content": "Look:"}), *pieces, _chunk({}, reason), USAGE, *done))
    calls = [e["message"]["tool_calls"] for e in events if "tool_calls" in e["message"]]
    assert calls == ([[{"function": {"name": name, "arguments": args}} for name, args in want]] if want else [])
    assert _text(events) == "Look:" and [e["done"] for e in events] == [False] * (len(events) - 1) + [True]
    assert (events[-1]["done_reason"], events[-1]["prompt_eval_count"], events[-1]["eval_count"]) == (done_reason, 3, 2)
    assert all("name" not in e and e["message"]["content"] is not None for e in events)


async def test_text_beside_a_piece_and_empty_fields_are_kept(world):
    first, second = BOTH[0]["choices"][0]["delta"]["tool_calls"][0], BOTH[1]["choices"][0]["delta"]["tool_calls"][0]
    events = await world.ask("/api/chat", VLLM, _sse(
        _chunk({"reasoning": "hm", "tool_calls": [first]}),
        _chunk({"content": "Look:", "tool_calls": [{**second, "function": {"name": None, "arguments": '{"q": 1}'}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"name": "", "arguments": None}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": None}]}),
        _chunk({"content": None, "tool_calls": None}), _chunk(None, "tool_calls"), "[DONE]"))
    assert "".join(e["message"].get("thinking", "") for e in events) == "hm" and _text(events) == "Look:"
    assert [e["message"]["tool_calls"] for e in events if "tool_calls" in e["message"]] == [
        [{"function": {"name": "look", "arguments": {"q": 1}}}]]
    assert all(e["message"]["content"] is not None for e in events)
    assert len(events) == 6, "no lines for pieces alone"


async def test_a_call_is_the_same_streamed_and_complete(world):
    call = {"id": "c0", "type": "function", "function": {"name": "look", "arguments": '{"q": 1}'}}
    whole = {**_chunk({}), "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                                        "finish_reason": "tool_calls"}]}
    complete = await world.ask("/api/chat", VLLM, whole, stream=False)
    streamed = await world.ask("/api/chat", VLLM, _sse(*BOTH[:3], _chunk({}, "tool_calls"), "[DONE]"))
    assert [e["message"]["tool_calls"] for e in streamed if "tool_calls" in e["message"]] == [complete["message"]["tool_calls"]]
