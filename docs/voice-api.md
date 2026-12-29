# MindRouter Voice API (Audio)

Last updated: 2026-12-28

Base URL: `https://mindrouter.uidaho.edu`

This is the public reference for MindRouter's **voice** primitives: text-to-speech
(TTS) and speech-to-text (STT). Both endpoints are OpenAI-compatible.

## Where this fits

MindRouter is a **provider of single-shot generative primitives**. The voice API
turns **one block of text into one audio utterance** (TTS), or **one uploaded audio
file into one transcript** (STT). It does **not** do multi-clip audio assembly,
mixing, timeline editing, subtitle burn-in, dubbing sync, or cross-shot coherence.
That orchestration belongs to the *separate* studio/storyboarding app that consumes
these APIs and does its own ffmpeg assembly. Treat MindRouter as the raw
speech-in / speech-out engine and keep the composition logic in your app.

Internally, `/v1/audio/speech` forwards to a Kokoro-family TTS server and
`/v1/audio/transcriptions` to a Whisper-family STT server, chosen by the scheduler
like the server of a chat request: the least busy one, and another one if it fails.
The shapes below are what MindRouter accepts and returns to you.

`GET /v1/models?type=tts` and `?type=stt` list the speech models you can name.
MindRouter records each request, but not what was said: only the length of the text
or the size of the audio file.

## Authentication

Every request requires an API key, sent as **either** header:

- `Authorization: Bearer <key>`
- `X-API-Key: <key>`

If the key is missing you get `401` with detail
`"Missing API key. Provide via 'Authorization: Bearer <key>' or 'X-API-Key: <key>'"`.
An invalid, inactive, or expired key also returns `401`.

Requests are subject to the per-user token quota and to requests-per-minute limits: each request counts
toward the caller's aggregate limit, and toward the speech model's own limit if it has one. Reaching any of
these returns `429 Too Many Requests`, and the body says which (see [The 429 response](index.md#the-429-response)).
An administrator sets a speech model's limit on Admin → Models, like any other model's (for a server set only by
URL, see [Rate Limiting](index.md#rate-limiting)). Transcription requests for `whisper-1` or without a `model`
count for the configured Whisper model.
A model's limit covers only the name it is set on. Where the speech server lists one engine under several
names (`kokoro`, `tts-1`, `tts-1-hd`), set it on each, or make the others aliases of one name so that they
share a limit and a count.

---

## POST /v1/audio/speech — Text-to-Speech (TTS)

Converts text into spoken audio. The response is the **raw audio byte stream** (not
JSON), streamed back with an audio `Content-Type`.

### Request

- Method: `POST`
- Path: `/v1/audio/speech`
- Content-Type: `application/json`

Body fields:

| Field | Type | Required | Default | Notes |
|-------|------|----------|---------|-------|
| `input` | string | **yes** | — | The text to synthesize. Must be non-empty after trimming whitespace, or you get `400 "No text provided"`. |
| `model` | string | no | `"kokoro"` | A text-to-speech model from `GET /v1/models?type=tts`, or an alias of one. |
| `voice` | string | no | `"af_heart"` | Voice identifier passed through to the TTS engine. |
| `response_format` | string | no | `"mp3"` | Output audio container/codec. Passed through to the engine; `mp3` maps to `Content-Type: audio/mpeg`, any other value maps to `audio/<response_format>`. |
| `speed` | number | no | `1.0` | Playback speed multiplier. Constrained to the range `0.25`–`4.0` (inclusive); out-of-range values are rejected with `422`. |

Notes on voices/formats: MindRouter does not validate or enumerate `voice` or
`response_format` values itself — it forwards them to the backing Kokoro TTS
service, which is the source of truth for the supported voice catalog and output
formats. `af_heart` is the default Kokoro voice and `mp3` the default format.
There is no `/v1/audio/voices` discovery endpoint; consult your Kokoro deployment
for the full voice list.

### Response

- `200 OK` with a streamed audio body.
- `Content-Type`: `audio/mpeg` when `response_format` is `mp3`, otherwise
  `audio/<response_format>` (e.g. `audio/wav`, `audio/opus`).
- The body is the audio bytes — write them straight to a file.

### Error cases

| Status | When |
|--------|------|
| `400` | `input` is empty/whitespace-only (`"No text provided"`), or `response_format` is not a plain word such as `mp3`. |
| `401` | Missing/invalid/inactive/expired API key. |
| `404` | TTS is not enabled on this MindRouter instance (`"TTS is not enabled"`), or no TTS server has the model (`model_not_found`). |
| `422` | `speed` outside `0.25`–`4.0`, or a malformed body. |
| `429` | Token quota or RPM rate limit exceeded. |
| `500` | No TTS server is configured. |
| `502` | The TTS servers failed (another one is tried first, if there is one), or one timed out (not tried again). |
| `503` | All TTS servers stayed busy for 30 seconds, or are down. Retry after the seconds in `Retry-After`. |

Note: these errors come before any audio. If a server breaks off in the middle, the
stream simply ends, because the `200` was already sent: check what you receive. Such a
request is recorded as failed and costs nothing.

### curl example

```bash
curl -sS -X POST "https://mindrouter.uidaho.edu/v1/audio/speech" \
  -H "Authorization: Bearer $MINDROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
        "model": "kokoro",
        "input": "Storyboard shot 3: the lighthouse beam sweeps across the harbor.",
        "voice": "af_heart",
        "response_format": "mp3",
        "speed": 1.0
      }' \
  --output shot3_vo.mp3
```

### Python example

```python
import os
import requests

BASE_URL = "https://mindrouter.uidaho.edu"
API_KEY = os.environ["MINDROUTER_API_KEY"]

resp = requests.post(
    f"{BASE_URL}/v1/audio/speech",
    headers={
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    },
    json={
        "model": "kokoro",
        "input": "Storyboard shot 3: the lighthouse beam sweeps across the harbor.",
        "voice": "af_heart",
        "response_format": "mp3",
        "speed": 1.0,
    },
    stream=True,
)
resp.raise_for_status()

with open("shot3_vo.mp3", "wb") as f:
    for chunk in resp.iter_content(chunk_size=4096):
        f.write(chunk)

print("wrote shot3_vo.mp3")
```

---

## POST /v1/audio/transcriptions — Speech-to-Text (STT)

Transcribes an uploaded audio file to text. This endpoint takes
**`multipart/form-data`**, not JSON.

### Request

- Method: `POST`
- Path: `/v1/audio/transcriptions`
- Content-Type: `multipart/form-data`

Form fields:

| Field | Type | Required | Default | Notes |
|-------|------|----------|---------|-------|
| `file` | file upload | **yes** | — | The audio file to transcribe. Sent as a multipart file part. The original filename and content-type are forwarded to the STT engine; a missing filename defaults to `audio.webm`. |
| `model` | string | no | `whisper-large-v3-turbo` | STT model name. When omitted, the server default (config key `voice.stt_model`) is used. OpenAI-dialect names (`whisper-1`, `whisper`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `default`, `default-stt`) are treated as **aliases for the server default**, so stock OpenAI SDK code works unchanged. Any other explicit name is forwarded verbatim (for installations with multiple installed models); an unknown name returns `400` naming the configured default. |
| `language` | string | no | (auto-detect) | Optional ISO language hint (e.g. `en`). Only forwarded to the engine when provided; otherwise the engine auto-detects. |
| `response_format` | string | no | `json` | One of `json`, `text`, `verbose_json`, `srt`, `vtt`. Case-insensitive. An unsupported value returns `400`. |
| `timestamp_granularities[]` | string, repeatable | no | — | `word` and/or `segment`, one field per value (the brackets are part of the name, as in OpenAI's API; `timestamp_granularities` without them is ignored). `word` fills `words`. Segments are always returned, so `segment` alone changes nothing. Requires `response_format=verbose_json`. Case-insensitive, duplicates dropped, empty values ignored. Forwarded to the engine under the same name. |

### Response

The response shape depends on `response_format`:

- `json` (default) and `verbose_json` → `200 OK`, `Content-Type: application/json`.
  The JSON body is passed through from the STT engine unchanged. For `json` this is
  `{"text": "..."}`. `verbose_json` is `{duration, language, text, segments, words, usage}`:
  `language` is the ISO code (`en`), there is no `task` key, and `usage` is `null`.
  `words` is `null` unless `timestamp_granularities[]=word` was sent; then it is
  `[{"word", "start", "end"}]`, times in seconds from the start of the uploaded file,
  each word with Whisper's leading space and attached punctuation (`" equation."`), no
  probability. Segments cover chunks of up to ~30 s of detected speech (the engine merges
  speech-detector output into 30 s chunks and returns one segment per chunk), so a segment
  can hold several sentences; silences between chunks appear as gaps.
- `text` → `200 OK`, `Content-Type: text/plain` — the raw transcript text.
- `srt` → `200 OK`, `Content-Type: text/plain` — SubRip subtitle text.
- `vtt` → `200 OK`, `Content-Type: text/vtt` — WebVTT subtitle text.

### Error cases

| Status | When |
|--------|------|
| `400` | `response_format` is not one of `json`, `text`, `verbose_json`, `srt`, `vtt`. |
| `400` | `timestamp_granularities[]` has a value other than `word` or `segment`, or is sent with a `response_format` other than `verbose_json`. |
| `401` | Missing/invalid/inactive/expired API key. |
| `404` | STT is not enabled on this MindRouter instance (`"STT is not enabled"`). |
| `422` | Missing required `file` part. |
| `429` | Token quota or RPM rate limit exceeded. |
| `500` | No STT server is configured. |
| `400` | Unknown STT model name — the response names the configured default to use instead (or omit `model`). |
| `502` | Upstream STT service returned an error, was unavailable, or timed out. The timeout message notes the model may still be loading — retry after a short delay. |
| `503` | All STT servers stayed busy for 120 seconds, or are down. Retry after the seconds in `Retry-After`. |

The upstream request has a generous 600-second timeout to accommodate long audio and
cold model loads, so large files may take a while.

### curl example

```bash
curl -sS -X POST "https://mindrouter.uidaho.edu/v1/audio/transcriptions" \
  -H "X-API-Key: $MINDROUTER_API_KEY" \
  -F "file=@narration_take2.wav" \
  -F "model=whisper-large-v3-turbo" \
  -F "language=en" \
  -F "response_format=json"
```

Word-level timestamps:

```bash
curl -sS -X POST "https://mindrouter.uidaho.edu/v1/audio/transcriptions" \
  -H "X-API-Key: $MINDROUTER_API_KEY" \
  -F "file=@narration_take2.wav" \
  -F "response_format=verbose_json" \
  -F "timestamp_granularities[]=word"
```

```json
{"duration": 9.072, "language": "en", "text": "The derivative of x squared is 2x next. ...",
 "segments": [{"id": 1, "start": 0.0, "end": 8.58, "text": " The derivative of x squared is 2x next. ...", "...": "..."}],
 "words": [{"word": " The", "start": 0.0, "end": 0.16}, {"word": " derivative", "start": 0.16, "end": 0.56}, "..."],
 "usage": null}
```

Get subtitles directly for a storyboard clip:

```bash
curl -sS -X POST "https://mindrouter.uidaho.edu/v1/audio/transcriptions" \
  -H "X-API-Key: $MINDROUTER_API_KEY" \
  -F "file=@shot3_dialogue.mp3" \
  -F "response_format=srt" \
  --output shot3_dialogue.srt
```

### Python example

```python
import os
import requests

BASE_URL = "https://mindrouter.uidaho.edu"
API_KEY = os.environ["MINDROUTER_API_KEY"]

with open("narration_take2.wav", "rb") as audio:
    resp = requests.post(
        f"{BASE_URL}/v1/audio/transcriptions",
        headers={"X-API-Key": API_KEY},
        files={"file": ("narration_take2.wav", audio, "audio/wav")},
        data={
            "model": "whisper-large-v3-turbo",
            "language": "en",
            "response_format": "json",
        },
    )
resp.raise_for_status()

# response_format=json -> parse JSON; for text/srt/vtt use resp.text
print(resp.json()["text"])
```

With the OpenAI SDK (`base_url="https://mindrouter.uidaho.edu/v1"`):

```python
with open("narration_take2.wav", "rb") as audio:
    t = client.audio.transcriptions.create(
        model="whisper-1", file=audio,
        response_format="verbose_json", timestamp_granularities=["word"],
    )
for w in t.words:
    print(w.start, w.end, w.word)
```

Word timestamps add little: in our tests a one-hour file took 54 s with them and 52 s without,
with no extra GPU memory.

---

## Quick reference

| Endpoint | Method | Body | Returns |
|----------|--------|------|---------|
| `/v1/audio/speech` | POST | JSON (`input`, `voice`, `model`, `response_format`, `speed`) | Streamed audio bytes (`audio/mpeg` for mp3) |
| `/v1/audio/transcriptions` | POST | multipart (`file`, `model`, `language`, `response_format`, `timestamp_granularities[]`) | JSON or plain text/SRT/VTT transcript |

Both endpoints must be **enabled** on the target MindRouter instance (server config
keys `voice.tts_enabled` / `voice.stt_enabled`); if disabled you receive `404`.
