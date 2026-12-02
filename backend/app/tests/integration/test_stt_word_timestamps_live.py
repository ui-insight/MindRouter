############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_stt_word_timestamps_live.py: word timestamps from a real
#     speech-to-text service, through the real route.
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Run against real services (skipped otherwise):

    STT_TEST_URL=https://stt-host:8006 TTS_TEST_URL=https://tts-host:8008 \\
        pytest backend/app/tests/integration/test_stt_word_timestamps_live.py

The clip is synthesized, so no recording of a person is involved.
STT_TEST_AUDIO=/path/to/clip.mp3 uses a file instead of TTS_TEST_URL.
"""

import os
import re

import httpx
import pytest

from backend.app.tests.voice_harness import client_for, make_voice_app

STT_URL, TTS_URL = os.environ.get("STT_TEST_URL"), os.environ.get("TTS_TEST_URL")
AUDIO = os.environ.get("STT_TEST_AUDIO")
FIELD = "timestamp_granularities[]"
SPOKEN = ("The derivative of x squared is two x. Next, we integrate both sides. "
          "Finally, we check the answer by substituting it back into the equation.")

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not (STT_URL and (TTS_URL or AUDIO)), reason="needs STT_TEST_URL and TTS_TEST_URL or STT_TEST_AUDIO")]


@pytest.fixture(scope="module")
def clip():
    if AUDIO:
        with open(AUDIO, "rb") as f:
            return f.read()
    r = httpx.post(f"{TTS_URL.rstrip('/')}/v1/audio/speech", timeout=60,
                   json={"model": "kokoro", "voice": "af_heart", "input": SPOKEN, "response_format": "mp3"})
    r.raise_for_status()
    return r.content


@pytest.fixture
def app(monkeypatch):
    return make_voice_app(monkeypatch, stt_url=STT_URL)[0]


async def _transcribe(app, clip, fields):
    files = [("file", ("clip.mp3", clip, "audio/mpeg"))] + [(k, (None, v)) for k, v in fields]
    async with client_for(app) as client:
        return await client.post("/v1/audio/transcriptions", files=files)


def _normal(text):
    return re.sub(r"[^\w]+", " ", text).strip().lower()


VJ = [("response_format", "verbose_json"), ("language", "en")]


@pytest.mark.parametrize("values", [["word"], ["word", "segment"], ["segment", "word"]])
async def test_words_are_real_and_consistent(app, clip, values):
    r = await _transcribe(app, clip, VJ + [(FIELD, v) for v in values])
    assert r.status_code == 200, r.text
    body = r.json()
    words = body["words"]
    assert words and all({"word", "start", "end"} <= set(w) for w in words)
    assert all(w["start"] <= w["end"] for w in words)
    starts = [w["start"] for w in words]
    assert starts == sorted(starts)
    assert starts[0] >= 0 and words[-1]["end"] <= body["duration"] + 0.5
    assert _normal("".join(w["word"] for w in words)) == _normal(body["text"])


async def test_times_are_measured_not_spread_evenly(app, clip):
    words = (await _transcribe(app, clip, VJ + [(FIELD, "word")])).json()["words"]
    assert len({round(w["end"] - w["start"], 2) for w in words}) > 3


async def test_duplicates_do_not_reach_the_upstream_assertion(app, clip):
    r = await _transcribe(app, clip, VJ + [(FIELD, "word"), (FIELD, "word")])
    assert r.status_code == 200 and r.json()["words"]


async def test_openai_sdk(app, clip):
    openai = pytest.importorskip("openai")
    sdk = openai.AsyncOpenAI(base_url="http://mindrouter.test/v1", api_key="k", max_retries=0, http_client=client_for(app))
    t = await sdk.audio.transcriptions.create(model="whisper-1", file=("clip.mp3", clip), language="en",
                                              response_format="verbose_json", timestamp_granularities=["word"])
    assert t.words and t.words[0].start <= t.words[0].end


async def test_formats_without_the_field_are_unchanged(app, clip):
    """Byte for byte what the service itself answers for the same request."""
    for fmt in ("json", "text", "srt", "vtt", "verbose_json"):
        mine = await _transcribe(app, clip, [("response_format", fmt), ("language", "en")])
        async with httpx.AsyncClient(timeout=120) as c:
            from backend.app.tests.voice_harness import STT_MODEL
            direct = await c.post(f"{STT_URL.rstrip('/')}/v1/audio/transcriptions",
                                  files={"file": ("clip.mp3", clip, "audio/mpeg")},
                                  data={"model": STT_MODEL, "response_format": fmt, "language": "en"})
        assert mine.status_code == direct.status_code == 200
        if "json" in fmt:
            assert mine.json() == direct.json(), fmt
            assert fmt == "json" or mine.json()["words"] is None
        else:
            assert mine.content == direct.content, fmt
