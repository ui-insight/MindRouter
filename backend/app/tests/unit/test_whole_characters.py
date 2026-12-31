############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_whole_characters.py: half an emoji in requests and answers
#
############################################################

"""Half an emoji in a request, an answer or a tool call must not fail it (2.9.150).

JSON can write an emoji as two codes. If a program cuts a text between them,
the half that is left cannot be written as UTF-8. Such a request got a 500, or a
stream that was empty or just ended. Now the half becomes U+FFFD.

Requests over HTTP to the real addresses. The model servers are faked at the
HTTP level (see test_stream_errors.py).
"""

import json
import random

import httpx
import pytest

from backend.app.core.text_stream import read_event
from backend.app.core.whole_characters import WholeCharactersMiddleware, whole_characters
from backend.app.tests.unit.test_stream_errors import (  # noqa: F401 (world is a fixture)
    GOOD, OLLAMA, VLLM, _chunk, _end, _line, _lines, _sse, _text, world,
)

HALF = "a \ud83d b"
WHOLE = "a \ufffd b"


def _expected(value):
    """What Python reads, with U+FFFD for each half. The slow and obvious way."""
    if isinstance(value, str):
        return "".join("\ufffd" if "\ud800" <= c <= "\udfff" else c for c in value)
    if isinstance(value, list):
        return [_expected(v) for v in value]
    if isinstance(value, dict):
        return {_expected(k): _expected(v) for k, v in value.items()}
    return value


def _random_json(rng):
    parts = ["\\ud83d", "\\ude00", "\\uD83D", "\\uDE00", "\\ud83d\\ude00", "\\\\", "\\n", '\\"', "\\u0416",
             "\\ufffd", "ud83d", "u", "d83d", "a", "Ж", "😀", " "]

    def text():
        return '"' + "".join(rng.choice(parts) for _ in range(rng.randint(0, 9))) + '"'
    return "[" + ",".join(rng.choice([text, lambda: "{" + text() + ":" + text() + "}"])() for _ in range(4)) + "]"


async def _through(pieces, content_type="application/json", path="/v1/chat/completions", root_path="", **options):
    """What the app receives of a body that arrives in these pieces."""
    waiting = [{"type": "http.request", "body": p, "more_body": i < len(pieces) - 1} for i, p in enumerate(pieces)]
    got = []

    async def app(_scope, receive, _send):
        while True:
            message = await receive()
            got.append(message["body"])
            if not message["more_body"]:
                break

    async def receive():
        return waiting.pop(0)

    scope = {"type": "http", "path": path, "root_path": root_path, "headers": [(b"content-type", content_type.encode())] if content_type else []}
    await WholeCharactersMiddleware(app, **options)(scope, receive, None)
    return got


@pytest.mark.parametrize("text, whole", [
    (r'"\ud83d"', '"\\ufffd"'),
    (r'"\uDE00x"', '"\\ufffdx"'),
    (r'"\ud83d\ude00"', r'"\ud83d\ude00"'),
    (r'"\ud83d\ud83d\ude00"', r'"\ufffd\ud83d\ude00"'),
    (r'"\ude00\ud83d"', r'"\ufffd\ufffd"'),
    (r'"\\ud83d"', r'"\\ud83d"'),
    (r'"\\\ud83d"', r'"\\\ufffd"'),
    (r'"\ud83d\n"', r'"\ufffd\n"'),
    (r'"\ud7ff \ue000"', r'"\ud7ff \ue000"'),
    (r'{"\ud83d": 1}', r'{"\ufffd": 1}'),
], ids=["first half", "second half", "whole emoji", "half, then a whole one", "wrong order", "a backslash and a word",
        "after a backslash", "before another escape", "codes next to the range", "a key"])
async def test_a_half_is_replaced_and_nothing_else(text, whole):
    assert whole_characters(text) == whole
    assert await _through([text.encode()]) == [whole.encode()]


async def test_random_texts_in_random_pieces():
    """The same as reading first and replacing then, wherever the body is cut."""
    rng = random.Random(7)
    for _ in range(3000):
        text = _random_json(rng)
        expected = _expected(json.loads(text))
        assert json.loads(whole_characters(text)) == expected, text
        body = text.encode()
        cuts = sorted(rng.randint(0, len(body)) for _ in range(rng.randint(0, 6)))
        pieces = [body[a:b] for a, b in zip([0, *cuts], [*cuts, len(body)])]
        got = await _through(pieces)
        assert json.loads(b"".join(got)) == expected, pieces
        assert len(b"".join(got)) == len(body), "the Content-Length must stay right"


async def test_every_cut_and_little_is_kept_back():
    body = r'"\\\ud83d\ude00\ud83d\\ud83d\ude00"'.encode()
    for cut in range(len(body) + 1):
        first, second = await _through([body[:cut], body[cut:]])
        assert cut - len(first) <= 11
        assert first + second == rb'"\\\ud83d\ude00\ufffd\\ud83d\ufffd"'
    pieces = await _through([b"\\" * 1001, b"\\" * 1001, b'"'])
    assert [len(p) for p in pieces] == [1000, 1002, 1], "only a backslash without a partner waits"


async def test_what_is_not_json_is_left_alone():
    file = rb'--x ... "\ud83d" ...'
    assert await _through([file], "Multipart/form-data; boundary=x") == [file]
    form = rb"name=C:\udeadbeef"
    assert await _through([form], "application/x-www-form-urlencoded") == [form]
    assert await _through([b'\xff\xfe "\\ud83d']) == [b'\xff\xfe "\\ufffd'], "broken bytes stay as they are"
    # Three characters whose bytes, in this encoding, look like the code \\udffe
    other = json.dumps({"a": "\u755c\u6664\u6566"}, ensure_ascii=False).encode("utf-16-le")
    assert b"\\udffe" in other
    assert b"".join(await _through([other])) == other
    assert b"".join(await _through([other[i:i + 1] for i in range(len(other))])) == other
    for path, root_path in (("/x", ""), ("/gw/x", "/gw"), ("/x", "/gw")):
        got = await _through([b'"\\ud83d"'], path=path, root_path=root_path, not_for=("/x",))
        assert got == [b'"\\ud83d"'], (path, root_path)
    assert await _through([b'"\\ud83d"'], None) == [b'"\\ufffd"'], "the addresses read JSON without a content type"


@pytest.mark.parametrize("text", [
    '{"a": NaN}', '{"a": -Infinity}', '{"a": 1e999}', "9" * 400, "9" * 5000, "[" * 200_000, '{"a"', "",
])
def test_an_event_that_nobody_could_use_is_an_error(text):
    with pytest.raises(json.JSONDecodeError):
        read_event(text)


def test_an_event_is_read_as_always():
    assert read_event('{"a": [18446744073709551616, -9223372036854775809]}') == {"a": [2.0**64, -(2.0**63)]}
    assert read_event('{"a": [18446744073709551615, -9223372036854775808, -5, 1.5, 1e3, true, null, "\\ud83d\\ude00", "\\ude00"]}') == {
        "a": [2**64 - 1, -2**63, -5, 1.5, 1000.0, True, None, "😀", "\ufffd"]}


# ── The real addresses ──────────────────────────────────────

ANSWER = {
    VLLM: {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
           "choices": [{"index": 0, "message": {"role": "assistant", "content": "fine"}, "finish_reason": "stop"}],
           "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    OLLAMA: _end(content="fine"),
}
USER = {"messages": [{"role": "user", "content": HALF}], "max_tokens": 50}
ARGUMENTS = '{"q": "a \\ud83d b"}'
OPENAI_CALL = {"id": "c1", "type": "function", "function": {"name": "look", "arguments": ARGUMENTS}}
OLLAMA_CALL = {"function": {"name": "look", "arguments": {"q": HALF}}}
ASK = {"role": "user", "content": "p"}
REQUESTS = {
    "chat": ("/v1/chat/completions", USER),
    "chat, a tool": ("/v1/chat/completions", {"messages": [ASK], "tools": [{"type": "function", "function": {
        "name": "look", "description": HALF, "parameters": {"type": "object", "properties": {HALF: {"type": "string"}}}}}]}),
    "chat, an earlier tool call": ("/v1/chat/completions", {"messages": [
        ASK, {"role": "assistant", "content": "", "tool_calls": [OPENAI_CALL]},
        {"role": "tool", "tool_call_id": "c1", "content": HALF}]}),
    "completions": ("/v1/completions", {"prompt": HALF}),
    "messages": ("/v1/messages", {**USER, "system": HALF}),
    "responses": ("/v1/responses", {"input": HALF, "store": False}),
    "ollama chat": ("/api/chat", USER),
    "ollama chat, an earlier tool call": ("/api/chat", {"messages": [
        ASK, {"role": "assistant", "content": "", "tool_calls": [OLLAMA_CALL]}, {"role": "tool", "content": "r"}]}),
    "ollama generate": ("/api/generate", {"prompt": HALF}),
}


async def _post(path, body):
    from backend.app.main import app

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        # json.dumps writes the half as its code, as a client would
        return await client.post(path, content=json.dumps({"model": "m", **body}))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("engine", [VLLM, OLLAMA])
@pytest.mark.parametrize("name", REQUESTS)
async def test_a_request_with_half_an_emoji_is_answered(world, name, engine, stream):  # noqa: F811
    path, body = REQUESTS[name]
    world.engine, world.answers = engine, [(GOOD if stream else ANSWER)[engine]]
    r = await _post(path, {**body, "stream": stream})
    assert r.status_code == 200, r.text
    assert "fine" in r.text and "error" not in r.text.replace('"error":null', "")
    assert len(world.sent) == 1 and not world.failed
    # Sent as text, or, in tool arguments for vLLM, still as the code of U+FFFD or of the half
    sent = world.sent[0].decode()
    assert "\ufffd" in sent or "\\\\ufffd" in sent or "\\\\ud83d" in sent


STREAMS = {
    VLLM: _sse(_chunk({"content": "x "}), _chunk({"content": HALF}), _chunk({"content": " z"}, "stop"), "[DONE]"),
    OLLAMA: _lines(_line("x "), _line(HALF), _end(content=" z")),
}


@pytest.mark.parametrize("engine", [VLLM, OLLAMA])
@pytest.mark.parametrize("path", [
    "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/api/chat", "/api/generate"])
async def test_an_answer_with_half_an_emoji_arrives_and_is_recorded(world, path, engine):  # noqa: F811
    events = await world.ask(path, engine, STREAMS[engine])
    assert _text(events) == f"x {WHOLE} z"
    # The record goes to the database as UTF-8. With a half in it, nothing was
    # recorded or charged.
    assert [content for content, _ in world.completed] == [f"x {WHOLE} z"]
    assert not world.failed


@pytest.mark.parametrize("engine", [VLLM, OLLAMA])
@pytest.mark.parametrize("path", ["/v1/messages", "/api/chat"])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_tool_call_with_half_an_emoji_arrives(world, path, engine, stream):  # noqa: F811
    if engine == VLLM:
        whole = json.loads(json.dumps(ANSWER[VLLM]))
        whole["choices"][0] |= {"message": {"role": "assistant", "content": None, "tool_calls": [OPENAI_CALL]},
                                "finish_reason": "tool_calls"}
        pieces = _sse(_chunk({"tool_calls": [{"index": 0, **OPENAI_CALL}]}), _chunk({}, "tool_calls"), "[DONE]")
    else:
        whole = _end(tool_calls=[OLLAMA_CALL])
        pieces = _lines(whole)
    # As a text, because httpx cannot write a half
    answer = await world.ask(path, engine, pieces if stream else json.dumps(whole), stream=stream)
    if path == "/api/chat":
        calls = [c for line in (answer if stream else [answer]) for c in line["message"].get("tool_calls", [])]
        assert [c["function"]["arguments"] for c in calls] == [{"q": WHOLE}]
    elif stream:
        written = "".join(e["delta"].get("partial_json", "") for e in answer if e["type"] == "content_block_delta")
        assert _expected(json.loads(written)) == {"q": WHOLE}
    else:
        assert [b["input"] for b in answer["content"] if b["type"] == "tool_use"] == [{"q": WHOLE}]


async def test_an_error_with_half_an_emoji_is_recorded(world):  # noqa: F811
    error = {"error": {"message": HALF, "type": "BadRequestError", "code": 400}}
    events = await world.ask("/v1/chat/completions", VLLM, _sse(_chunk({"content": "x"}), error, "[DONE]"))
    assert WHOLE in events[-1]["error"]["message"]
    assert len(world.failed) == 1 and WHOLE in world.failed[0]


# ── What must stay as it was ────────────────────────────────


@pytest.mark.parametrize("path", ["/v1/decisions", "/v1/systemone"])
async def test_the_decisions_api_still_refuses_a_half(world, monkeypatch, path):  # noqa: F811
    """It answers with the caller's own names for the options. If they changed, the
    answer would have a name that the caller never sent."""
    from unittest.mock import AsyncMock

    from backend.app.api import decisions_api

    monkeypatch.setattr(decisions_api, "get_decisions_config", AsyncMock(return_value={"enabled": True}))
    question = {"type": "choice", "instructions": "Which?", "criteria": {"icon \ud83d": "a", "icon \ud83e": "b"}}
    r = await _post(path, {"state": "s", "questions": {"q": question}})
    assert r.status_code == 422, r.text
    assert "unpaired surrogate" in r.text


BIG = 51090942171709440000   # 21 factorial, more than 64 bits


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/api/chat"])
async def test_a_tool_call_with_a_very_large_number_arrives(world, path):  # noqa: F811
    """Ollama sends arguments as JSON, so the reader of its stream must take any number."""
    call = {"function": {"name": "store", "arguments": {"n": BIG}}}
    line = _line()
    line["message"]["tool_calls"] = [call]
    events = await world.ask(path, OLLAMA, _lines(line, _end()))
    assert str(BIG) in json.dumps(events)
    assert len(world.completed) == 1 and not world.failed


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/api/chat", "/api/generate"])
@pytest.mark.parametrize("count", [10**20, 2**31 - 1, float("nan"), float("inf"), -1])
async def test_an_impossible_count_does_not_fail_a_stream(world, path, count):  # noqa: F811
    events = await world.ask(path, OLLAMA, _lines(_line("Hello"), {**_end(), "eval_count": count}))
    assert _text(events) == "Hello"
    assert world.completed == [("Hello", "stop")] and not world.failed
    if path == "/v1/chat/completions":
        assert events[-1]["usage"]["completion_tokens"] == 0 and events[-1]["usage"]["prompt_tokens"] == 3


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("count", [10**20, float("nan"), None])
async def test_an_impossible_count_does_not_fail_a_whole_answer(world, path, count):  # noqa: F811
    answer = await world.ask(path, OLLAMA, json.dumps({**_end(content="Hello"), "eval_count": count}), stream=False)
    assert "Hello" in json.dumps(answer)
    usage = answer["usage"]
    assert (usage.get("prompt_tokens", usage.get("input_tokens")), usage.get("completion_tokens", usage.get("output_tokens"))) == (3, 0)


@pytest.mark.parametrize("body, content_type", [
    ("\ufeff%s".encode(), "application/json"),
    (b"%s", "application/json; charset=iso-8859-1"),
    (b"%s", "application/json; charset=us-ascii"),
    ("utf-16", "application/json"),
], ids=["byte order mark", "wrong charset", "another wrong charset", "UTF-16"])
def test_a_whole_answer_is_decoded_as_before(body, content_type):
    from backend.app.services.inference import _answer_json

    text = json.dumps({"a": "café Ж 😀"}, ensure_ascii=False)
    content = text.encode(body) if isinstance(body, str) else body.replace(b"%s", text.encode())
    response = httpx.Response(200, content=content, headers={"content-type": content_type})
    assert _answer_json(response) == response.json() == {"a": "café Ж 😀"}
    for broken in (b"", b"<html>", b'{"a"', b'{"a": "\xff"}'):
        response = httpx.Response(200, content=broken)
        with pytest.raises(ValueError) as before:
            response.json()
        with pytest.raises(type(before.value)):
            _answer_json(response)


def test_the_words_of_a_web_search_are_whole():
    from backend.app.services.responses_websearch import _parse_query

    assert _parse_query('{"query": "a \\ud83d b"}') == WHOLE
