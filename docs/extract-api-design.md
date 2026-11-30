# System One: Extract in MindRouter — design

**Status:** implemented in release 2.9.106 (2026-11-29); the reference is
[extract-api.md](extract-api.md). This file keeps the design and the decisions
behind it. The model server it fronts (`clairic_service/`) runs on marten GPU0.

**Changed in 2.9.110:** the audit row is no longer shape only. Like LLM requests,
both System One endpoints now keep the original request (`requests.messages`)
and answer (`responses.content`) under `AUDIT_LOG_PROMPTS` / `AUDIT_LOG_RESPONSES`
(see extract-api.md, Metering and privacy). The "shape only" and "nothing is
stored" statements below describe 2.9.106 to 2.9.109.

## 1. What it is for

`POST /v1/systemone` answers *decisions*: the caller lists the options and gets a
probability for each. Clairic answers *extraction*: the caller names typed fields
(a total, a date, a list of line items, an estimate) and gets each value with a
confidence, a null probability and, for text, the span it came from. Options cannot
be listed in advance, so this is a separate endpoint, not more question types.

Two compatibility targets:

1. **Cloudflare Clairic.** The request and response are Clairic's own
   ("System One: Extract", as used by `env.AI.run("@cf/cloudflare/clairic", …)`
   and the Hugging Face `systemone()` helper). Code written for Clairic should work
   against MindRouter by changing the base URL and the key.
2. **MindRouter's decisions API.** Same operational shape: enabled flag, default
   model, admin-managed upstreams with masked keys, fallbacks, a monitored backend
   with a circuit breaker, quota and RPM before any GPU work, an audit row that
   records shape only, a request id, Prometheus metrics and FastAPI-style 422s.

## 2. Endpoints

| Method and path | Purpose |
|---|---|
| `POST /v1/systemone/extract` | Canonical. Sits beside `/v1/systemone` (decisions). |
| `POST /v1/extract` | Plain-English alias, like `/v1/decisions` is for `/v1/systemone`. |
| `GET /v1/extract/models` | The extraction models a caller may name, with their limits (precedent: `/v1/meshes/models`). |

Auth is the normal MindRouter API key (`Authorization: Bearer` or `X-API-Key`),
the same as every other `/v1` route. Disabled → **404** (as decisions: a client
that retries 5xx should not retry a feature that is off).

An optional later addition, if users bring Workers AI code verbatim:
`POST /v1/ai/run/@cf/cloudflare/{clairic|clairic-flash}` returning Cloudflare's REST
envelope `{"result": …, "success": true, "errors": [], "messages": []}`. Not in v1.

## 3. Request (Clairic's wire format, accepted as is)

```json
{
  "model": "clairic",
  "state": "Invoice from Northwind Supply. Issued 2026-09-02. Total: $1080.00.",
  "fields": {
    "vendor": {"type": "text", "instructions": "The invoice vendor."},
    "total":  {"type": "number", "decimals": 2},
    "issued": {"type": "date"},
    "items":  {"type": "list", "items": "text"}
  },
  "images": [],
  "documents": [],
  "reference_date": "2026-11-29",
  "options": {"include_quantiles": false, "return_state_text": false}
}
```

| Key | Rule (gateway) | Notes |
|---|---|---|
| `model` | optional string | `null`, `extract-latest` → `extract.default_model`. A leading `@cf/cloudflare/` is stripped, so Workers AI names work. Anything else must be a configured upstream name. |
| `state` | string, object or array | Objects/arrays are rendered to JSON text the way Clairic's Python helper does (`json.dumps(…, ensure_ascii=False)`), and the way `/v1/systemone` renders `state`. Capped at `extract.max_state_chars`. |
| `fields` | non-empty object, ≤ `extract.max_fields` | Names match Clairic's rule `^[A-Za-z_][A-Za-z0-9_.\-]{0,63}$`. Each spec is an object whose `type` is one of `text number date time datetime duration boolean enum object list compute estimate forecast`. The whole `fields` block ≤ 256k characters (the decisions cap on `questions`). |
| `images` | ≤ 4 | Data URL or `{content_type, base64[, rotation]}`; PNG/JPEG/WebP; 4 MiB each. Reuses `services/decisions/images.py`, extended to pass `rotation` through. |
| `documents` | ≤ 4 | PDF data URL or `{content_type: "application/pdf", base64}`; starts with `%PDF-`; 4 MiB each. New check beside the image one. |
| media total | images + documents ≤ 4 items, ≤ 8 MiB decoded | Clairic also caps *rendered pages + images* at 4; only the server can count pages, so that one is its 422. |
| `reference_date` | optional ISO `YYYY-MM-DD` | |
| `options` | only `include_quantiles`, `return_state_text` (booleans) | |
| anything else | 422 | Clairic forbids unknown keys; refusing them here keeps the answer identical whichever upstream serves it. |

The gateway checks only what is cheap and model-independent. Deep field-spec rules
(`decimals` 0–6, `horizon` 1–64, `interval`, list item types, enum options, estimate
bounds, `source_only` / `knowledge` combinations) belong to the model server, whose
422 is passed back (see §6). This mirrors how `/v1/systemone` forwards to Clef.

## 4. Response (Clairic's, plus MindRouter's id and metadata)

```json
{
  "model": "clairic",
  "answers": {
    "vendor": {"type": "text", "value": "Northwind Supply", "confidence": 0.9991, "p_null": 1.5e-07,
               "span": [13, 29], "valid": true, "complete": true},
    "total":  {"type": "number", "value": 1080.0, "confidence": 0.9998, "p_null": 1.2e-06, "span": [77, 85],
               "valid": true, "complete": true},
    "issued": {"type": "date", "value": "2026-09-02", "guess": "2026-09-02", "confidence": 0.9527, "p_null": 0.0043},
    "items":  {"type": "list", "value": ["Pens", "Paper"], "confidences": [0.998, 0.999], "spans": [[57, 61], [63, 68]],
               "confidence": 0.9975, "p_null": 0.00018, "p_nulls": [0.00018, 0.0003], "valid": true, "complete": true}
  },
  "truncated": false,
  "usage": {"state_tokens": 37, "image_tokens": 0, "schema_tokens": 1601, "input_tokens": 2008,
            "output_tokens": 31, "passes": 6},
  "id": "ext-7d1c…",
  "metadata": {"backend": "systemone_extract_upstream", "upstream_model": "clairic", "seconds": 0.41}
}
```

(The answer values above are from a real request to the marten server.)

- **Passed through:** `model` (the name that answered), `answers`, `truncated`,
  `usage`, and `state_text` when asked for.
- **Added, as `/v1/systemone` adds them:** `id` (also in the `x-typesafe-request-id`
  header, so one client helper reads both APIs) and `metadata`, with
  `metadata.fallback = {requested, reason}` when another model answered.
- **Checked, not trusted** (as `upstream._checked` does for decisions): `answers`
  must be an object whose keys are exactly the requested field names; every
  `confidence` / `p_null` a finite number in [0, 1]; `usage` counts non-negative
  integers below `MAX_PLAUSIBLE_TOKENS`. Anything else → 502, nothing billed.
- **Runtime diagnostics stripped by default.** The local runtime adds keys the
  hosted API does not document (`decoder`, `raw`, `tokens`, `log_probability`,
  `*_method`, `grounding_method`). Removing them keeps the public contract equal
  to Cloudflare's and lets the runtime change without breaking callers.
  `extract.diagnostics: true` keeps them (for debugging).

## 5. Settings (Admin → Settings, a card beside Decisions)

Mirrors `decisions.*`; read in one query (`key LIKE 'extract.%'`).

| Key | Default | Meaning |
|---|---|---|
| `extract.enabled` | `false` | Off → 404. |
| `extract.default_model` | `"clairic"` | Used for no `model`, `extract-latest`. |
| `extract.upstreams` | `{}` | `{name: {url, api_key, model, timeout, images, documents}}`. Same parser, masking (`(stored)`) and restore logic as `decisions.upstreams`, plus the `documents` flag. Timeout cap raised to 300 s (PDF pages, first request of a new field shape). |
| `extract.fallbacks` | `{}` | `{model: alternative}`, one hop, as decisions. E.g. `{"clairic": "clairic-flash"}` once a flash server exists. |
| `extract.max_state_chars` | `262144` | About 65k tokens, Clairic's input limit. |
| `extract.max_fields` | `64` | Gateway cap. The runtime decodes up to 32 fields in parallel and runs larger sets in more passes. |
| `extract.backend_concurrency` | `4` | Requests one gateway worker sends to one upstream at a time (as decisions). |
| `extract.diagnostics` | `false` | Keep the runtime's diagnostic keys in answers. |

Upstream entry for the marten server:
`{"clairic": {"url": "https://marten.hpc.uidaho.edu:8001", "api_key": "…", "model": "clairic",
"timeout": 120, "images": true, "documents": true}}`. The service answers
`POST {url}/v1/extract` (`clairic_service`), so the gateway appends `/v1/extract`.

## 6. Request flow (same order as `/v1/systemone`)

1. Authenticate; parse JSON (bad JSON → 422 `json_invalid`).
2. `extract.enabled`, else 404.
3. Validate the wire (§3) → 422 with `loc` in the FastAPI shape.
4. Resolve the model; prepare the target: refuse media the upstream does not take
   (`images` / `documents` flags) with a 422; if its monitored backend is unhealthy,
   disabled, draining or circuit-open → the fallback at once, or 503 + `Retry-After`.
4a. **Inline DLP** (§7a): block → audit row marked failed + 422; redact → the
   outbound text is masked and an offset map kept for step 8.
5. `_check_quota` (quota + RPM) **before** any GPU work.
6. Create the audit row (shape only), commit it **before** dialing out (the 2.9.81
   lock-order rule), mark it started with the monitored backend id.
7. Forward the body, with `model` set to the upstream's configured name and `state`
   rendered to text. 500/502/503/504 or a timeout → record the failure, report
   500/502/504 to the circuit breaker (503 is "busy", not sick), then try the
   fallback once. Upstream 422 → its message passed back as
   `[{"loc": ["body"], "msg": …, "type": "value_error"}]`; the audit row gets a fixed
   summary, never the message (it can quote the request). Client gone → row closed
   as 499.
8. Check the reply (§4), strip diagnostics, map spans back to the caller's
   original state if it was redacted, add `id` / `metadata`.
9. In one transaction: `update_request_completed(prompt_tokens=input_tokens,
   completion_tokens=output_tokens)` and `update_quota_usage`; then the Redis quota
   counter.
10. Hand the request text to the DLP alert worker in memory (§7a); nothing is stored.

## 7. Monitoring, audit, billing, metrics

- **Backend engine `extract` (decided)** (migration 092, appended to the `backends.engine`
  enum; modelless, as `dlp`, `decision` and `matting` are). Its adapter is the
  decision adapter (`GET /health`, `"loading"` = not ready). `registry.extract_server_state(url)`
  mirrors `decision_server_state`. A separate engine keeps Clairic out of decision
  capacity on the Queue page and makes the Backends page say what it is. Register:
  `marten-gpu0-clairic`, engine `extract`, `https://marten.hpc.uidaho.edu:8001`,
  node marten, GPU [0], `max_concurrent` 1.
- **Audit row** (`requests`): endpoint, model, `Modality.CHAT` (as decisions; no
  enum change), `parameters` = shape only: number of fields, the set of field
  types, state characters, image and document counts, the two option flags,
  `model_requested`, fallback info. **Never** the state, field names, instructions
  or media; nothing about a request is logged either.
- **Billing (decided):** MindRouter's usual rule, input plus output, with cached
  input charged once (as decisions discount prefix-cached tokens): quota =
  `state_tokens + image_tokens + schema_tokens + output_tokens`; the row records
  `input_tokens` (which repeats the state per field task). (Cloudflare bills input only.)
- **Metrics:** `mindrouter_extract_requests_total{model,backend,status}`,
  `mindrouter_extract_fields_total{model,type}`, `mindrouter_extract_latency_seconds{model}`,
  `mindrouter_extract_tokens_total{model,kind}`, `mindrouter_extract_fallbacks_total{requested,answered_by}`.

## 7a. DLP for System One (decided: both `/v1/systemone` and extraction)

Today neither `/v1/systemone` nor `/v1/decisions` is scanned: the inline gate runs
only on chat, completions and `/api/chat`, and the alert worker reads stored
content, which System One never stores. This release brings both System One
endpoints under the **same Admin → DLP policy** as chat: same scanners (regex +
GLiNER on the off-host GPU pool), severity rules, ignore list, and per-severity
Block / Redact / Alert. No second rule set.

**What is scanned.** The rendered `state`, plus the caller's own words in the
schema: question `instructions` and `criteria` (decisions), field `instructions`
and enum options (extraction). PDFs: their text layer, extracted in the gateway
(digital PDFs; a scanned PDF has none). Images are **not** scanned (the scanners
read text); the audit row records `dlp_unscanned_media: n`. An admin who wants a
strict posture sets `dlp.systemone.unscanned_media = "block"` (default `"allow"`),
and an OCR pre-pass through dots.MOCR is a later option.

**Block** (severity set to Block, scope prompt or both): the request is refused
before any GPU work (for extraction after the quota/RPM check, so PDFs are parsed
only for callers within quota; for decisions before it), and charged nothing. The audit row is recorded and marked failed,
the alert worker gets the text (below), and the caller gets a 422 in the System One
error shape, so TypeSafe's SDK and Clairic clients parse it:
`{"detail": [{"loc": ["body", "state"], "msg": "<DLP's non-leaking message: categories, never values>", "type": "dlp_blocked"}]}`.

**Redact**: each offending value is replaced with `[REDACTED: category]` in what
is sent upstream. Decisions need nothing more. For extraction, Clairic's spans
point into the text it saw, so the gateway keeps an offset map and translates
every `span` / `spans` back to the caller's original `state`; a span that falls
inside a redacted value becomes `null`. The response says what happened:
`metadata.dlp = {"action": "redacted", "categories": [...]}`. A field that asked
for the redacted value (an SSN) gets back the placeholder text, which is the honest
answer.

**Alerts** (the async path): after the answer (or the block), the gateway hands the
request id and the scanned text to the DLP worker **in memory**
(`enqueue_text_for_dlp`, a variant of `enqueue_for_dlp(request_id)` whose queue item
carries the text). The worker scans it and records the alert with masked values,
exactly as for chat. System One still never writes the state to the database.

**Failure and cost.** As the chat gate: no Block/Redact severity enabled → no inline
scan and zero added latency (the 5 s gate cache); scanner outage → fail open,
logged. With inline actions on, expect regex in milliseconds plus GLiNER on the GPU
pool (~100–220 ms). The response side is not scanned for System One: decisions
return labels and probabilities, and extraction values come from the input that was
already scanned.

## 8. Errors

| Status | When |
|---|---|
| 401 | no or bad API key |
| 404 | feature disabled |
| 413 | body over 16 MiB |
| 422 | wire validation (gateway), the model server's refusal, or a DLP block (`type: dlp_blocked`); FastAPI `detail` list |
| 429 | quota or RPM |
| 499 | client closed the connection (audit only) |
| 502 | upstream unreachable or a reply that fails the checks |
| 503 | model unavailable or busy (`Retry-After`), no usable fallback |
| 504 | upstream timeout |

## 9. Model-server side (`clairic_service`, already built)

One process per GPU; one request at a time (the runtime's rule) with a bounded
queue (`CLAIRIC_MAX_QUEUE`, default 32 → 503); bearer key; 13 MiB body cap;
`/health` (open liveness; with the key: revision, queue, GPU memory); `/v1/models`;
content never logged. Two follow-ups for it:

- **Warm-up at start.** The first request of a new field-type combination took
  3–11 s on marten (one-time compilation), warm requests 0.41 s. Run one synthetic
  request covering every type at startup, before `/health` reports `ok`.
- **Fast path.** The log says transformers' Qwen fast path is off (`causal-conv1d`
  not installed). For Clef that was a 2.5x speed-up; measure it for Clairic.

## 10. Later

- **An LLM extraction backend** like decisions' letter scoring: guided JSON on a vLLM
  model (qwen3.8-27b) with token logprobs, giving `confidence` (sequence probability)
  and `p_null` (probability of `null` as the first token) for text, number, date,
  time, datetime, duration, boolean, enum and list fields. It would make
  `extract.fallbacks = {"clairic": "qwen/qwen3.8-27b"}` possible; requests with
  `estimate`, `forecast` or `compute` fields would not fit it (as images do not fit a
  blind model) and get Clairic's error instead.
- Several URLs per upstream (a second Clairic GPU) with health-aware choice.
- The Workers AI REST envelope path (§2).
- A cascade recipe in the docs: Clairic extracts, Clef checks each value, a
  reasoning model only when a check fires (Cloudflare's own example).

## 11. Decisions

Decided 2026-11-29: billing = input + output tokens (MindRouter's usual rule); a new
`extract` backend engine (migration 092); DLP on all System One calls, decisions
included (§7a).

Still open:
1. Paths: `/v1/systemone/extract` canonical + `/v1/extract` alias (mirrors Clef's
   `/v1/systemone` + `/v1/decisions`)?
2. Strip the runtime's diagnostic keys from answers by default (§4)?
3. `dlp.systemone.unscanned_media` default: `allow` (images pass unscanned, counted
   in the audit row) or `block`?
