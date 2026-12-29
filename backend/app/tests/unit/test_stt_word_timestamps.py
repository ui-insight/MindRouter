############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_stt_word_timestamps.py: timestamp_granularities[] on
#     POST /v1/audio/transcriptions
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Word timestamps were documented but unreachable: the route declared four
form fields, FastAPI ignored the rest, and the upstream (Speaches) was never
asked, so ``words`` was always null.

Real multipart parsing and the real route; only the upstream is a mock, and
what reaches it is parsed back out of the raw request body.
"""

import email
import json
from pathlib import Path

import httpx
import pytest

from backend.app.tests.voice_harness import STT_MODEL, client_for, make_voice_app

FIELD = "timestamp_granularities[]"
WORDS = [{"start": 0.0, "end": 0.16, "word": " The"},
         {"start": 0.16, "end": 0.74, "word": " derivative", "probability": 0.98}]
VERBOSE = {"duration": 6.384, "language": "en", "text": " The derivative",
           "segments": [{"id": 1, "start": 0.0, "end": 6.384, "text": " The derivative", "words": None}],
           "usage": None, "words": WORDS}


class Upstream:
    """A mock STT service that keeps the form fields it received, in order."""

    def __init__(self, body=VERBOSE, status=200, content_type="application/json"):
        self.body, self.status, self.content_type, self.calls = body, status, content_type, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        raw = b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n" + request.content
        parts = email.message_from_bytes(raw).get_payload()
        self.calls.append([(p.get_param("name", header="content-disposition"), p.get_payload(decode=True))
                           for p in parts])
        content = self.body if isinstance(self.body, (bytes, str)) else json.dumps(self.body)
        return httpx.Response(self.status, content=content, headers={"content-type": self.content_type})

    def fields(self, name):
        return [value.decode() for key, value in self.calls[-1] if key == name]

    @property
    def names(self):
        return [key for key, _ in self.calls[-1]]


@pytest.fixture
def stt(monkeypatch):
    upstream = Upstream()
    app, recorded = make_voice_app(monkeypatch, upstream_transport=httpx.MockTransport(upstream))
    upstream.app, upstream.recorded = app, recorded
    return upstream


async def _post(stt, fields=(), url="/v1/audio/transcriptions"):
    """``fields``: (name, value) pairs, repeats allowed, as curl -F sends them."""
    files = [("file", ("clip.mp3", b"audio-bytes", "audio/mpeg"))] + [(k, (None, v)) for k, v in fields]
    async with client_for(stt.app) as client:
        return await client.post(url, files=files)


VJ = ("response_format", "verbose_json")


class TestForwarding:
    async def test_one_value(self, stt):
        r = await _post(stt, [VJ, (FIELD, "word")])
        assert r.status_code == 200 and stt.fields(FIELD) == ["word"]

    @pytest.mark.parametrize("values", [["word", "segment"], ["segment", "word"]])
    async def test_two_values_survive_as_a_repeated_field_in_order(self, stt, values):
        r = await _post(stt, [VJ] + [(FIELD, v) for v in values])
        assert r.status_code == 200 and stt.fields(FIELD) == values

    async def test_segment_alone(self, stt):
        r = await _post(stt, [VJ, (FIELD, "segment")])
        assert r.status_code == 200 and stt.fields(FIELD) == ["segment"]

    async def test_duplicates_are_dropped_because_the_upstream_asserts_on_them(self, stt):
        r = await _post(stt, [VJ, (FIELD, "word"), (FIELD, "word"), (FIELD, "segment"), (FIELD, "word")])
        assert r.status_code == 200 and stt.fields(FIELD) == ["word", "segment"]

    async def test_case_and_spaces_are_normalized_as_response_format_is(self, stt):
        r = await _post(stt, [("response_format", "Verbose_JSON"), (FIELD, " Word ")])
        assert r.status_code == 200 and stt.fields(FIELD) == ["word"]

    async def test_the_other_fields_still_arrive(self, stt):
        await _post(stt, [VJ, (FIELD, "word"), ("language", "en"), ("model", "whisper-1")])
        assert stt.fields("model") == [STT_MODEL] and stt.fields("language") == ["en"]
        assert stt.fields("response_format") == ["verbose_json"]
        assert dict(stt.calls[-1])["file"] == b"audio-bytes"

    async def test_the_openai_sdk_works(self, stt):
        openai = pytest.importorskip("openai")
        sdk = openai.AsyncOpenAI(base_url="http://mindrouter.test/v1", api_key="k", max_retries=0,
                                 http_client=client_for(stt.app))
        t = await sdk.audio.transcriptions.create(model="whisper-1", file=("clip.mp3", b"audio"),
                                                  response_format="verbose_json", timestamp_granularities=["word"])
        assert stt.fields(FIELD) == ["word"]
        assert [(w.word, w.start, w.end) for w in t.words] == [(" The", 0.0, 0.16), (" derivative", 0.16, 0.74)]
        await sdk.audio.transcriptions.create(model="whisper-1", file=("clip.mp3", b"audio"),
                                              response_format="verbose_json",
                                              timestamp_granularities=["word", "segment"])
        assert stt.fields(FIELD) == ["word", "segment"]


class TestOmitted:
    @pytest.mark.parametrize("fmt", [None, "json", "text", "srt", "vtt", "verbose_json"])
    async def test_nothing_new_is_sent_when_the_caller_omits_it(self, stt, fmt):
        r = await _post(stt, [("response_format", fmt)] if fmt else [])
        assert r.status_code == 200
        assert sorted(stt.names) == ["file", "model", "response_format"]

    async def test_an_empty_value_counts_as_omitted(self, stt):
        r = await _post(stt, [("response_format", "json"), (FIELD, "")])
        assert r.status_code == 200 and FIELD not in stt.names

    @pytest.mark.parametrize("name", ["timestamp_granularities", "word_timestamps"])
    async def test_other_spellings_are_ignored_as_before(self, stt, name):
        r = await _post(stt, [("response_format", "json"), (name, "word")])
        assert r.status_code == 200 and sorted(stt.names) == ["file", "model", "response_format"]


class TestRejected:
    @pytest.mark.parametrize("values", [["bogus"], ["word", "bogus"], ["words"], ["word,segment"], ['["word"]']])
    async def test_invalid_value_is_400_and_never_reaches_the_upstream(self, stt, values):
        r = await _post(stt, [VJ] + [(FIELD, v) for v in values])
        assert r.status_code == 400
        assert "timestamp_granularities[]" in r.json()["detail"] and "word, segment" in r.json()["detail"]
        assert stt.calls == [] and stt.recorded == [], "like a bad response_format: not dialed, not recorded"

    async def test_a_long_value_is_not_echoed_whole(self, stt):
        r = await _post(stt, [VJ, (FIELD, "x" * 5000)])
        assert r.status_code == 400 and len(r.json()["detail"]) < 200

    @pytest.mark.parametrize("fmt", [None, "json", "text", "srt", "vtt"])
    @pytest.mark.parametrize("value", ["word", "segment"])
    async def test_it_needs_verbose_json(self, stt, fmt, value):
        r = await _post(stt, ([("response_format", fmt)] if fmt else []) + [(FIELD, value)])
        assert r.status_code == 400 and "verbose_json" in r.json()["detail"]
        assert stt.calls == []


class TestResponse:
    async def test_words_and_everything_else_pass_through_unchanged(self, stt):
        r = await _post(stt, [VJ, (FIELD, "word")])
        assert r.json() == VERBOSE, "including a probability the upstream may add"

    async def test_null_words_stay_null(self, stt):
        stt.body = {**VERBOSE, "words": None}
        assert (await _post(stt, [VJ])).json()["words"] is None

    @pytest.mark.parametrize("fmt,body,content_type", [
        ("json", {"text": "hi"}, "application/json"),
        ("text", "hi\n", "text/plain; charset=utf-8"),
        ("srt", "1\n00:00:00,000 --> 00:00:01,000\nhi\n", "text/plain; charset=utf-8"),
        ("vtt", "WEBVTT\n\n00:00.000 --> 00:01.000\nhi\n", "text/vtt; charset=utf-8"),
        ("verbose_json", VERBOSE, "application/json"),
    ])
    async def test_every_format_without_the_field_is_as_before(self, stt, fmt, body, content_type):
        stt.body = body
        r = await _post(stt, [("response_format", fmt)])
        assert r.status_code == 200 and r.headers["content-type"] == content_type
        assert (r.json() if "json" in fmt else r.text) == body

    async def test_accounting_is_the_same_with_and_without_words(self, stt):
        await _post(stt, [VJ])
        await _post(stt, [VJ, (FIELD, "word")])
        assert stt.recorded[0] == stt.recorded[1]
        assert stt.recorded[0]["tokens"] == 200 and stt.recorded[0]["status"] == "completed"

    async def test_upstream_failure_is_still_a_502_and_costs_nothing(self, stt):
        stt.status, stt.body = 500, "boom"
        r = await _post(stt, [VJ, (FIELD, "word")])
        assert r.status_code == 502 and stt.recorded[0]["status"] == "failed" and "tokens" not in stt.recorded[0]


class TestSurface:
    async def test_openapi_lists_the_field(self, stt):
        schema = stt.app.openapi()
        body = next(v for k, v in schema["components"]["schemas"].items() if k.startswith("Body_stt_transcriptions"))
        assert FIELD in body["properties"] and "verbose_json" in body["properties"][FIELD]["description"]
        assert set(body["properties"]) == {"file", "model", "language", "response_format", FIELD}
        assert body["required"] == ["file"]

    def test_the_chat_microphone_is_unchanged(self):
        """It shows plain text and never asks for word times."""
        src = (Path(__file__).resolve().parents[2] / "dashboard" / "chat.py").read_text()
        proxy = src[src.index('@chat_router.post("/chat/api/stt")'):]
        assert 'data={"model": real_model_name(stt_model)}' in proxy and "timestamp_granularities" not in proxy
