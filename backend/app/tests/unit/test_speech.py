############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_speech.py: speech requests go through the scheduler and
#     into the request log like those of any other model
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""The real endpoints, service and scheduler; see voice_harness.py for what is
faked. ``Servers`` plays every speech server and can hold or break an answer."""

import asyncio

import httpx
import pytest

from backend.app.tests.voice_harness import STT_MODEL, TTS_NAMES, client_for, make_voice_env, server

SPEECH, TRANSCRIPTIONS = "/v1/audio/speech", "/v1/audio/transcriptions"


class Body(httpx.AsyncByteStream):
    """Audio in two pieces. ``gate`` holds the second one back, ``error`` breaks it off."""

    def __init__(self, servers):
        self.servers = servers

    async def __aiter__(self):
        yield b"ID3-first"
        self.servers.streaming += 1
        if self.servers.gate is not None:
            await self.servers.gate.wait()
        if self.servers.error is not None:
            raise self.servers.error
        yield b"-second"

    async def aclose(self):
        self.servers.closed += 1


class Servers:
    """``answers``: host -> status, an exception, or (status, text)."""

    def __init__(self):
        self.answers, self.requests, self.gate, self.error = {}, [], None, None
        self.streaming = self.closed = 0

    async def __call__(self, request):
        self.requests.append(request)
        answer = self.answers.get(request.url.host, 200)
        if isinstance(answer, Exception):
            raise answer
        status, text = answer if isinstance(answer, tuple) else (answer, "boom")
        if status != 200:
            return httpx.Response(status, text=text)
        if request.url.path == TRANSCRIPTIONS:
            if self.gate is not None:
                await self.gate.wait()
            return httpx.Response(200, json={"text": "hello"})
        return httpx.Response(200, stream=Body(self))

    @property
    def hosts(self):
        return [r.url.host for r in self.requests]


@pytest.fixture
def servers():
    return Servers()


@pytest.fixture
def env(monkeypatch, servers):
    return make_voice_env(monkeypatch, upstream=servers)


async def _say(env, url=SPEECH, **body):
    body = {"input": "Good morning.", **body} if url == SPEECH else {"text": "Good morning.", **body}
    async with client_for(env.app) as client:
        return await client.post(url, json=body)


async def _hear(env, url=TRANSCRIPTIONS, audio=b"audio-bytes", **fields):
    async with client_for(env.app) as client:
        return await client.post(url, files={"file": ("clip.mp3", audio, "audio/mpeg")}, data=fields)


async def _until(condition):
    for _ in range(400):
        if condition():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("it never happened")


def _two_tts(**second):
    return [server(55, "tts", TTS_NAMES), server(57, "tts", TTS_NAMES, **second)]


# -- a request that goes well -------------------------------------------------


async def test_speech_is_streamed_recorded_and_charged(env, servers):
    r = await _say(env, voice="af_bella", speed=1.5, response_format="wav")
    assert (r.status_code, r.content, r.headers["content-type"]) == (200, b"ID3-first-second", "audio/wav")
    import json
    assert json.loads(servers.requests[0].content) == {
        "model": "kokoro", "input": "Good morning.", "voice": "af_bella", "speed": 1.5, "response_format": "wav"}
    row, = env.rows
    assert (row["endpoint"], row["model"], row["modality"], row["backend_id"], row["status"], row["tokens"]) == (
        SPEECH, "kokoro", "tts", 55, "completed", 100)
    assert env.charged == [(1, 100)] and env.cluster == [(100, 0, 100)]
    env.crud.incr_quota_redis.assert_awaited_once_with(1, 100)
    assert env.slots(55) == 0 and env.successes == [55] and servers.closed == 1


async def test_a_transcription_is_recorded_and_charged(env):
    r = await _hear(env, model="whisper-1", language="en")
    assert (r.status_code, r.json()) == (200, {"text": "hello"})
    row, = env.rows
    assert (row["endpoint"], row["model"], row["modality"], row["backend_id"], row["status"], row["tokens"]) == (
        TRANSCRIPTIONS, STT_MODEL, "stt", 54, "completed", 200)
    assert env.charged == [(1, 200)] and env.slots(54) == 0


async def test_what_was_said_is_not_stored(env):
    await _say(env, input="my secret")
    await _hear(env, audio=b"0123456789")
    assert [row["parameters"] for row in env.rows] == [{"input_chars": 9}, {"audio_bytes": 10}]
    assert "secret" not in repr(env.rows) and "hello" not in repr(env.rows)


async def test_the_configured_costs_and_key_are_used(env, servers):
    env.config.update({"voice_api.tts_quota_tokens": 7, "voice.tts_api_key": "k-tts",
                       "voice_api.stt_quota_tokens": 9, "voice.stt_api_key": "k-stt"})
    await _say(env)
    await _hear(env)
    assert env.charged == [(1, 7), (1, 9)]
    assert [r.headers["authorization"] for r in servers.requests] == ["Bearer k-tts", "Bearer k-stt"]


async def test_an_alias_is_the_model_it_points_to_everywhere(env, servers):
    """For the limit, the server and the log: a server does not know the alias."""
    assert (await _say(env, model="my-voice")).status_code == 200
    assert env.quota_check.await_args.kwargs == {"model": "kokoro"}
    assert b'"model":"kokoro"' in servers.requests[0].content.replace(b" ", b"")
    assert env.rows[0]["model"] == "kokoro"
    env.registry.resolve_alias.side_effect = lambda m: ({"my-ears": STT_MODEL}.get(m, m), None)
    assert (await _hear(env, model="my-ears")).status_code == 200
    assert env.quota_check.await_args.kwargs == {"model": STT_MODEL} and env.rows[1]["model"] == STT_MODEL


async def test_a_name_in_other_case_is_the_servers_name(env, servers):
    assert (await _say(env, model="Kokoro")).status_code == 200
    assert env.rows[0]["model"] == "kokoro" and b"Kokoro" not in servers.requests[0].content


# -- waiting and sharing servers ----------------------------------------------


async def test_the_slot_is_held_until_the_audio_ends(monkeypatch, servers):
    """max_concurrent counts requests that are being spoken, not only started."""
    env = make_voice_env(monkeypatch, upstream=servers, servers=[server(55, "tts", TTS_NAMES, max_concurrent=1)])
    servers.gate = asyncio.Event()
    first = asyncio.create_task(_say(env))
    await _until(lambda: servers.streaming == 1)
    second = asyncio.create_task(_say(env))
    await _until(lambda: len(env.rows) == 2)
    await asyncio.sleep(0.05)
    assert len(servers.requests) == 1 and env.slots(55) == 1
    assert [row["status"] for row in env.rows] == ["processing", "queued"]      # as the queue page shows it
    servers.gate.set()
    assert [(await t).status_code for t in (first, second)] == [200, 200]
    assert env.slots(55) == 0 and [row["status"] for row in env.rows] == ["completed"] * 2


async def test_two_servers_share_the_work(monkeypatch, servers):
    env = make_voice_env(monkeypatch, upstream=servers, servers=_two_tts(max_concurrent=2))
    servers.gate = asyncio.Event()
    tasks = [asyncio.create_task(_say(env)) for _ in range(4)]
    await _until(lambda: servers.streaming == 4)
    assert (env.slots(55), env.slots(57)) == (2, 2)
    servers.gate.set()
    await asyncio.gather(*tasks)


@pytest.mark.parametrize("ask,kind", [(_say, "tts"), (_hear, "stt")])
async def test_when_all_stay_busy_the_answer_is_503(monkeypatch, servers, ask, kind):
    env = make_voice_env(monkeypatch, upstream=servers, servers=[
        server(55, "tts", TTS_NAMES, max_concurrent=1), server(54, "stt", [STT_MODEL], max_concurrent=1)])
    import dataclasses
    name = kind.upper()
    monkeypatch.setattr(env.speech, name, dataclasses.replace(getattr(env.speech, name), max_wait=0.05))
    servers.gate = asyncio.Event()
    first = asyncio.create_task(ask(env))
    await _until(lambda: len(servers.requests) == 1)
    r = await ask(env)
    assert r.status_code == 503 and "busy" in r.json()["detail"] and r.headers["retry-after"] == "30"
    assert env.rows[1]["status"] == "failed" and env.rows[1]["code"] == "503"
    servers.gate.set()
    assert (await first).status_code == 200
    assert len(env.charged) == 1


# -- failures -----------------------------------------------------------------


@pytest.mark.parametrize("broken", [
    httpx.ConnectError("refused"), httpx.ConnectTimeout("no route"), httpx.RemoteProtocolError("closed"), 500, 502, 503])
async def test_another_server_takes_over(monkeypatch, servers, broken):
    env = make_voice_env(monkeypatch, upstream=servers, servers=_two_tts())
    servers.answers["tts-55.test"] = broken
    for _ in range(4):
        assert (await _say(env)).status_code == 200
    assert "tts-55.test" in servers.hosts       # it was tried, and the caller did not notice
    assert {row["backend_id"] for row in env.rows} == {57} and len(env.charged) == 4
    # A 503 is a busy server. The others count against it, a 500 because the
    # other server answered the same request.
    assert set(env.failures) == (set() if broken == 503 else {55})
    assert env.slots(55) == env.slots(57) == 0


@pytest.mark.parametrize("ask,kind,ids", [(_say, "tts", (55, 57)), (_hear, "stt", (54, 58))])
@pytest.mark.parametrize("status", [401, 403, 404])
async def test_a_server_that_lost_its_model_or_our_key_is_passed_over(monkeypatch, servers, ask, kind, ids, status):
    """It is idle, so it was chosen again and again while the other one worked."""
    models = TTS_NAMES if kind == "tts" else [STT_MODEL]
    env = make_voice_env(monkeypatch, upstream=servers, servers=[server(i, kind, models) for i in ids])
    servers.answers[f"{kind}-{ids[0]}.test"] = status
    for _ in range(3):
        assert (await ask(env)).status_code == 200
    assert set(env.failures) == {ids[0]}
    servers.answers[f"{kind}-{ids[1]}.test"] = status       # both: it may be the request
    env.failures.clear()
    r = await ask(env)
    assert r.status_code == (400 if (kind, status) == ("stt", 404) else 502) and env.failures == []


@pytest.mark.parametrize("ask", [_say, _hear])
@pytest.mark.parametrize("broken,detail", [(500, "error"), (502, "error"), (httpx.ConnectError("refused"), "unavailable"),
                                           (httpx.ReadTimeout("slow"), "timed out")])
async def test_a_failure_is_a_502_recorded_and_free(env, servers, ask, broken, detail):
    servers.answers.update({"tts-55.test": broken, "stt-54.test": broken})
    r = await ask(env)
    assert r.status_code == 502 and detail in r.json()["detail"]
    row, = env.rows
    assert row["status"] == "failed" and row["error"] and row["code"] == "502"
    assert env.charged == [] and env.cluster == [] and env.slots(55) == env.slots(54) == 0
    # A 500 alone can be the request's fault.
    assert bool(env.failures) == (broken != 500)


async def test_a_timeout_is_not_tried_again(monkeypatch, servers):
    """The caller waited that long already, and the next server would be as slow."""
    env = make_voice_env(monkeypatch, upstream=servers, servers=_two_tts())
    servers.answers.update({"tts-55.test": httpx.ReadTimeout("slow"), "tts-57.test": httpx.ReadTimeout("slow")})
    assert (await _say(env)).status_code == 502 and len(servers.requests) == 1


async def test_the_callers_text_is_not_logged(env, servers, monkeypatch):
    """An error of the server can quote it."""
    lines = []

    class Log:
        def __getattr__(self, _level):
            return lambda *a, **k: lines.append((a, k))

    monkeypatch.setattr(env.speech, "logger", Log())
    servers.answers["tts-55.test"] = (422, "bad input: 123-45-6789")
    r = await _say(env, input="123-45-6789")
    assert r.status_code == 502 and lines and "123-45-6789" not in repr(lines) + r.text + repr(env.rows)


@pytest.mark.parametrize("answer", [(415, "unsupported"), (500, "Failed to decode audio")])
async def test_audio_that_cannot_be_decoded_is_the_callers_error(monkeypatch, servers, answer):
    env = make_voice_env(monkeypatch, upstream=servers, servers=[
        server(54, "stt", [STT_MODEL]), server(58, "stt", [STT_MODEL])])
    servers.answers.update({"stt-54.test": answer, "stt-58.test": answer})
    r = await _hear(env)
    assert r.status_code == 400 and "could not be decoded" in r.json()["detail"]
    assert len(servers.requests) == 1 and env.failures == [] and env.charged == []
    assert env.rows[0]["error"] == "STT rejected the audio: could not decode"


async def test_an_empty_recording_is_refused_before_a_server_is_asked(env, servers):
    r = await _hear(env, audio=b"")
    assert r.status_code == 400 and "No audio detected" in r.json()["detail"]
    assert servers.requests == [] and env.rows == []


async def test_a_short_recording_is_judged_by_the_server(env):
    assert (await _hear(env, audio=b"x")).status_code == 200


async def test_audio_that_breaks_off_is_recorded_as_failed_and_free(env, servers):
    servers.error = httpx.ReadError("connection lost")
    r = await _say(env)
    assert (r.status_code, r.content) == (200, b"ID3-first")      # the header was sent already
    assert env.rows[0]["status"] == "failed" and "broke off" in env.rows[0]["error"]
    assert env.charged == [] and env.slots(55) == 0 and servers.closed == 1


# -- the caller leaves --------------------------------------------------------


async def _call_app(env, leave, gone=None):
    """One speech request as the web server makes it. The caller is gone at the
    message for which ``leave`` is true, or when ``gone`` is set. The web server
    only reports that: it does not cancel the request."""
    import json
    gone, sent = gone or asyncio.Event(), []
    body = [{"type": "http.request", "body": json.dumps({"input": "Hello"}).encode()}]

    async def receive():
        if body:
            return body.pop()
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if leave(message):
            gone.set()
            await asyncio.sleep(0.01)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "path": SPEECH, "raw_path": SPEECH.encode(), "root_path": "", "scheme": "http",
             "query_string": b"", "headers": [(b"content-type", b"application/json")],
             "client": ("10.0.0.9", 1), "server": ("test", 80)}
    await env.app(scope, receive, send)
    return sent


@pytest.mark.parametrize("leave", [
    lambda m: m["type"] == "http.response.start", lambda m: m.get("body") == b"ID3-first"])
async def test_a_caller_who_leaves_gives_the_slot_back_and_is_charged(env, servers, leave):
    servers.gate = asyncio.Event()                  # the rest of the audio never comes
    await asyncio.wait_for(_call_app(env, leave), 5)
    await _until(lambda: env.rows[0]["status"] == "completed")
    assert env.slots(55) == 0 and servers.closed == 1 and env.charged == [(1, 100)]


async def test_a_response_that_is_never_sent_gives_the_slot_back(env):
    """Something in between can fail before the first byte goes out."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    response = await env.speech.speak(
        AsyncMock(), user=SimpleNamespace(id=1), api_key=SimpleNamespace(id=2), endpoint=SPEECH,
        http_request=SimpleNamespace(client=None, headers={}), payload={"model": "kokoro", "input": "Hi"})
    assert env.slots(55) == 1

    async def broken(_message):
        raise OSError("socket gone")

    with pytest.raises(BaseException):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, broken)
    assert env.slots(55) == 0 and env.rows[0]["status"] == "completed"


@pytest.mark.parametrize("how", ["leaves", "is cancelled"])
async def test_a_caller_who_leaves_the_queue_uses_no_server(monkeypatch, servers, how):
    """Stop on the chat page drops the requests for the remaining sentences.
    They kept their turn, and everyone else waited behind them."""
    env = make_voice_env(monkeypatch, upstream=servers, servers=[server(55, "tts", TTS_NAMES, max_concurrent=1)])
    monkeypatch.setattr(env.speech, "LEFT_POLL_SECONDS", 0.02)
    servers.gate, gone = asyncio.Event(), asyncio.Event()
    first = asyncio.create_task(_say(env))
    await _until(lambda: servers.streaming == 1)
    second = asyncio.create_task(_call_app(env, lambda _message: False, gone))
    await _until(lambda: len(env.rows) == 2)
    if how == "leaves":
        gone.set()
        assert (await asyncio.wait_for(second, 5))[0]["status"] == 499
    else:
        second.cancel()
        await asyncio.gather(second, return_exceptions=True)
    await _until(lambda: env.rows[1]["status"] == "failed")
    assert env.rows[1]["code"] == "499" and first.done() is False
    servers.gate.set()
    assert (await first).status_code == 200 and env.slots(55) == 0
    assert len(servers.requests) == 1 and env.charged == [(1, 100)]
    assert await env.scheduler.router.queue.get_all_jobs() == []


async def test_a_recording_a_server_works_on_is_finished(env, servers, monkeypatch):
    """The server would work on for a while, beyond its limit."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    monkeypatch.setattr(env.speech, "LEFT_POLL_SECONDS", 0.01)
    servers.gate = asyncio.Event()
    left = SimpleNamespace(client=None, headers={}, is_disconnected=AsyncMock(return_value=True))
    task = asyncio.create_task(env.speech.transcribe(
        AsyncMock(), user=SimpleNamespace(id=1), api_key=SimpleNamespace(id=2), endpoint=TRANSCRIPTIONS,
        http_request=left, file=("a.mp3", b"x", "audio/mpeg"), data={"model": STT_MODEL}, default=STT_MODEL, timeout=9))
    await _until(lambda: len(servers.requests) == 1)
    await asyncio.sleep(0.05)
    assert env.slots(54) == 1 and not task.done()
    servers.gate.set()
    await task
    assert env.rows[0]["status"] == "completed" and env.charged == [(1, 200)] and env.slots(54) == 0


async def test_a_cancelled_request_does_not_keep_what_it_got(env, servers):
    """The server stops while the first audio arrives."""
    from types import SimpleNamespace
    call = env.speech._Call(env.speech.TTS, None, "kokoro", None, None, None,
                            SimpleNamespace(id=1, request_uuid="u"), 100, True)
    env.rows.append({})
    closed = []

    class Audio:
        async def aclose(self):
            closed.append(True)

    async def answered():
        return Audio()

    await call._drop(asyncio.ensure_future(answered()))
    assert closed == [True] and env.rows[0]["status"] == "failed" and env.charged == []


async def test_a_format_that_cannot_be_a_header_is_refused_first(env, servers):
    """It took a place that only the answer gives back, and then the answer
    could not be built."""
    r = await _say(env, response_format="\u97f3")
    assert r.status_code == 400 and servers.requests == [] and env.rows == [] and env.slots(55) == 0


async def test_a_response_that_cannot_be_built_gives_the_slot_back(env, servers):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    with pytest.raises(UnicodeEncodeError):
        await env.speech.speak(
            AsyncMock(), user=SimpleNamespace(id=1), api_key=SimpleNamespace(id=2), endpoint=SPEECH,
            http_request=SimpleNamespace(client=None, headers={}),
            payload={"model": "kokoro", "input": "Hi", "response_format": "\u97f3"})
    assert env.slots(55) == 0 and servers.closed == 1 and env.rows[0]["status"] == "failed"


async def test_the_callers_address_is_recorded_not_the_proxys(env):
    async with client_for(env.app) as client:
        await client.post(SPEECH, json={"input": "Hi"}, headers={"x-forwarded-for": "1.1.1.1, 192.0.2.7"})
    assert env.rows[0]["client_ip"] == "192.0.2.7"


# -- which server -------------------------------------------------------------


async def test_a_model_nobody_has_is_refused(env, servers):
    from backend.app.db.models import Modality
    env.registry.model_kind.side_effect = lambda m: Modality.CHAT if m == "qwen" else None
    r = await _say(env, model="nope")
    assert r.status_code == 404 and r.json()["detail"]["error"]["code"] == "model_not_found"
    r = await _say(env, model="qwen")
    assert r.status_code == 404 and "is a chat model" in r.json()["detail"]["error"]["message"]
    r = await _hear(env, model="Systran/other")
    assert r.status_code == 400 and "Systran/other" in r.json()["detail"] and STT_MODEL in r.json()["detail"]
    assert servers.requests == [] and env.rows == []


async def test_only_servers_with_the_model_are_asked(monkeypatch, servers):
    env = make_voice_env(monkeypatch, upstream=servers, servers=[
        server(54, "stt", [STT_MODEL]), server(58, "stt", ["Systran/small"])])
    for _ in range(3):
        assert (await _hear(env, model="Systran/small")).status_code == 200
    assert set(servers.hosts) == {"stt-58.test"}


async def test_the_configured_model_is_asked_for_even_if_no_server_listed_it(monkeypatch, servers):
    """A server is asked for its models only now and then: one installed since
    then, and set on Admin > Voice Config, stopped all transcription."""
    env = make_voice_env(monkeypatch, upstream=servers, servers=[server(54, "stt", ["Systran/small"])])
    assert (await _hear(env)).status_code == (await _hear(env, "/chat/api/stt")).status_code == 200
    assert [row["model"] for row in env.rows] == [STT_MODEL] * 2
    assert (await _hear(env, model="made/up")).status_code == 400 and len(servers.requests) == 2


async def test_a_server_that_lists_no_models_is_asked(monkeypatch, servers):
    env = make_voice_env(monkeypatch, upstream=servers, servers=[server(54, "stt", [])])
    assert (await _hear(env, model="any/thing")).status_code == 200
    servers.answers["stt-54.test"] = (404, "Model not installed")
    r = await _hear(env, model="any/thing")
    assert r.status_code == 400 and "Unknown STT model 'any/thing'" in r.json()["detail"]


async def test_the_configured_url_alone_works_without_the_scheduler(monkeypatch, servers):
    env = make_voice_env(monkeypatch, upstream=servers, servers=[], config={
        "voice.tts_url": "http://plain.test/", "voice.stt_url": "http://plain.test"})
    assert (await _say(env)).status_code == (await _hear(env)).status_code == 200
    assert [str(r.url) for r in servers.requests] == ["http://plain.test" + SPEECH, "http://plain.test" + TRANSCRIPTIONS]
    assert [(row["backend_id"], row["status"]) for row in env.rows] == [(None, "completed")] * 2


async def test_the_configured_url_is_the_last_resort(monkeypatch, servers):
    env = make_voice_env(monkeypatch, upstream=servers, config={"voice.tts_url": "http://spare.test"})
    await _say(env)
    env.open_circuits.add(55)
    await _say(env)
    assert servers.hosts == ["tts-55.test", "spare.test"]


@pytest.mark.parametrize("status", ["disabled", "unhealthy", "draining"])
async def test_a_server_taken_down_stays_down_when_its_url_is_configured(monkeypatch, servers, status):
    """Disabling every speech server must stop speech."""
    env = make_voice_env(monkeypatch, upstream=servers, config={"voice.tts_url": "http://TTS-55.test/"},
                         servers=[server(55, "tts", TTS_NAMES, status=status)])
    r = await _say(env)
    assert r.status_code == 503 and r.headers["retry-after"] == "30" and "unavailable" in r.json()["detail"]
    assert servers.requests == [] and env.rows == []


async def test_nothing_configured_is_a_500(monkeypatch, servers):
    env = make_voice_env(monkeypatch, upstream=servers, servers=[])
    for ask in (_say, _hear):
        r = await ask(env)
        assert r.status_code == 500 and "not configured" in r.json()["detail"]


async def test_switched_off_is_a_404(env):
    env.config.update({"voice.tts_enabled": False, "voice.stt_enabled": False})
    for ask, url in ((_say, SPEECH), (_hear, TRANSCRIPTIONS), (_say, "/chat/api/tts"), (_hear, "/chat/api/stt")):
        assert (await ask(env, url)).status_code == 404


# -- the chat page ------------------------------------------------------------


async def test_the_chat_page_is_scheduled_and_recorded_but_not_charged(env, servers):
    r = await _say(env, "/chat/api/tts", text="**Good** morning.")
    assert (r.status_code, r.content, r.headers["content-type"]) == (200, b"ID3-first-second", "audio/mpeg")
    assert b"**" not in servers.requests[0].content
    r = await _hear(env, "/chat/api/stt")
    assert r.json() == {"text": "hello"}
    assert [(row["endpoint"], row["model"], row["backend_id"], row["status"], row["tokens"]) for row in env.rows] == [
        ("/chat/api/tts", "kokoro", 55, "completed", 0), ("/chat/api/stt", STT_MODEL, 54, "completed", 0)]
    assert env.charged == [] and env.quota_check.await_count == 0 and env.slots(55) == env.slots(54) == 0


async def test_the_openedai_provider_means_its_model(env, servers):
    env.config["voice.tts_provider"] = "openedai"
    assert (await _say(env, "/chat/api/tts")).status_code == 200 and env.rows[0]["model"] == "tts-1"


async def test_the_chat_page_hears_about_failures(env, servers):
    """Read-aloud answered 200 with no sound."""
    servers.answers.update({"tts-55.test": 500, "stt-54.test": 500})
    assert (await _say(env, "/chat/api/tts")).status_code == 502
    assert (await _hear(env, "/chat/api/stt")).status_code == 502


async def test_the_chat_page_needs_a_login(env):
    from fastapi import HTTPException
    env.chat_user.side_effect = HTTPException(status_code=401, detail="Not authenticated")
    assert (await _say(env, "/chat/api/tts")).status_code == 401
    assert (await _hear(env, "/chat/api/stt")).status_code == 401
