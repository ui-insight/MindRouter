# Extraction API (System One: Extract)

`POST /v1/systemone/extract` (alias `POST /v1/extract`) pulls typed values out
of content: a `state` (text, JSON, up to four images or PDF pages) and a schema
of named, typed `fields` in; one value per field out, with a `confidence`, a
null probability `p_null` and, for text, the character span it came from. The
[decisions API](decisions-api.md) picks among options the caller lists; this
one answers when the values cannot be listed in advance.

The request and response are **Cloudflare Clairic's** ("System One: Extract",
`@cf/cloudflare/clairic` on Workers AI, `systemone()` in the Hugging Face
release). Code written for either works against MindRouter by changing the base
URL and the key. The model runs on MindRouter's GPUs behind
[`clairic_service/`](../clairic_service/README.md). Design notes:
[extract-api-design.md](extract-api-design.md).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/systemone/extract` | Extract. Also served at `/v1/extract`. |
| GET | `/v1/extract/models` | The models a caller may name, the default, and whether each takes images and documents. Also `/v1/systemone/extract/models`. |

Normal MindRouter API key auth. Disabled → `404`.

## Request

```json
{
  "model": "clairic",
  "state": "Invoice from Northwind Supply. Issued 2026-09-02. Items: Pens; Paper. Total: $1080.00.",
  "fields": {
    "vendor": {"type": "text", "instructions": "The invoice vendor."},
    "total":  {"type": "number", "decimals": 2},
    "issued": {"type": "date"},
    "items":  {"type": "list", "items": "text", "instructions": "The purchased item names, in order."}
  },
  "reference_date": "2026-11-29",
  "options": {"include_quantiles": false, "return_state_text": false}
}
```

| Key | Rule at the gateway |
|---|---|
| `fields` | Required, non-empty object, at most `extract.max_fields` (default 64, hard cap 256). Names match `^[A-Za-z_][A-Za-z0-9_.\-]{0,63}$`. Each spec is an object whose `type` is one of `text number date time datetime duration boolean enum object list compute estimate forecast` (enums list their values in `enum`, objects their members in `properties`, durations need a `unit`). The whole block ≤ 256,000 characters as JSON, nested ≤ 32 levels, no NaN or Infinity. |
| `state` | String, object or array (nested ≤ 64 levels). Objects and arrays are rendered as JSON text (`json.dumps(..., ensure_ascii=False)`, as Cloudflare's helper does). ≤ `extract.max_state_chars` (default 262,144). Required unless images or documents are sent. |
| `model` | Optional. `null` or `extract-latest` → `extract.default_model`. A leading `@cf/cloudflare/` is dropped; `clairic-27b` means `clairic`. Otherwise a name in `extract.upstreams`. |
| `images` | ≤ 4: data URL or `{content_type, base64, rotation}` (rotation the integer 0/90/180/270). PNG, JPEG or WebP, checked to really be that type; 4 MiB and 16 MP each. A multi-picture phone JPEG (MPO) is sent as a plain JPEG of its first picture. No remote URLs. |
| `documents` | ≤ 4 PDFs: `data:application/pdf;base64,…` or `{content_type: "application/pdf", base64}`; must start `%PDF-`; 4 MiB each. |
| media together | Images + documents ≤ 4 items and ≤ 8 MiB decoded, and **images + PDF pages ≤ 4** (the model reads each page as a picture). The gateway counts the pages (page tree only, off the event loop, 5 s at most, up to 100) before quota or the model, and refuses a longer PDF with a 422 that says what to do instead: send its text layer as `state` (up to `extract.max_state_chars`), or run a scanned PDF through `POST /v1/ocrmd` first (it returns the text as Markdown; `POST /v1/ocr` returns the same text inside a JSON object) and send that as `state`, or send only the pages that hold the answer. A PDF it cannot count goes on; the model server's own refusal for the same reason gets the same advice. |
| `reference_date` | Optional ISO date `YYYY-MM-DD`. |
| `options` | Only `include_quantiles` and `return_state_text`, booleans. |
| anything else | `422` (`extra_forbidden`), as Clairic does. |

The field specifications' own rules (`decimals` 0–6, `horizon` 1–64,
`interval`, list item types `text`/`number`/`date`, enum options, estimate
bounds, `nullable`, `source_only`, `knowledge`) are checked by the model
server; its `422` is passed back as `[{"loc": ["body"], "msg": "rejected by
extraction model 'clairic': …", "type": "value_error"}]`.

## Response

```json
{
  "model": "clairic",
  "answers": {
    "vendor": {"type": "text", "value": "Northwind Supply", "confidence": 0.9991, "p_null": 1.5e-07,
               "span": [13, 29], "valid": true, "complete": true},
    "total":  {"type": "number", "value": 1080.0, "confidence": 0.9998, "p_null": 1.2e-06,
               "span": [77, 85], "valid": true, "complete": true},
    "issued": {"type": "date", "value": "2026-09-02", "guess": "2026-09-02", "confidence": 0.9527, "p_null": 0.0043},
    "items":  {"type": "list", "value": ["Pens", "Paper"], "confidences": [0.998, 0.999],
               "spans": [[57, 61], [63, 68]], "confidence": 0.9975, "p_null": 0.00018,
               "p_nulls": [0.00018, 0.0003], "valid": true, "complete": true}
  },
  "truncated": false,
  "usage": {"state_tokens": 37, "image_tokens": 0, "schema_tokens": 1601, "input_tokens": 2008,
            "output_tokens": 31, "passes": 6},
  "id": "ext-…",
  "metadata": {"backend": "systemone_extract_upstream", "upstream_model": "clairic", "seconds": 0.41}
}
```

- `model` is the configured name that answered; `metadata.upstream_model` is
  what the server called itself; `metadata.fallback = {requested, reason}`
  appears when another server answered; `metadata.dlp` when DLP masked
  something.
- `id` is also returned in the `x-typesafe-request-id` header (the header
  `/v1/systemone` uses).
- The reply is checked before it is returned: answers must be exactly the
  requested fields, `confidence` / `p_null` / `p_below` / `p_above` /
  `confidences` / `p_nulls` probabilities, `usage` counts within the INT range
  (`input_tokens` legitimately runs to millions: Clairic counts the state once
  per field task), else `502`.
- **Only documented answer keys are returned** unless `extract.diagnostics` is
  on: `type`, `value`, `guess`, `valid`, `complete`, `confidence`,
  `confidences`, `p_null`, `p_nulls`, `span`, `spans`, `steps`, `quantiles`,
  `mean`, `median`, `p10`, `p90`, `p_below`, `p_above`, `unit`. Everything else
  the runtime attaches (`decoder`, `raw`, `tokens`, `log_probability`, the
  `*_method` keys, `identifier_spelling_attempt`, `failure_reason` …) is how it
  reached the answer, and is removed from each answer and from nested answers
  (`steps`), never from inside a `value`.
- The first request with a new combination of field types takes seconds (the
  server compiles for it); repeated shapes take about 0.4 s for a few fields.

## Errors

| Status | When |
|---|---|
| 401 | No or bad API key |
| 404 | API disabled |
| 413 | Body too large |
| 422 | Gateway validation (including a PDF longer than 4 pages, with what to send instead), the model server's refusal, or a DLP block (`type: "dlp_blocked"`) |
| 429 | Quota or RPM; the body says which limit ([The 429 response](index.md#the-429-response)) |
| 502 | Server unreachable, failed, or a reply that fails the checks |
| 503 | Unavailable (down, disabled, circuit open) or busy, with `Retry-After`, and no usable fallback |
| 504 | Server timed out |

## Data-loss prevention

Requests go through the site's DLP policy (Admin → DLP), the same scanners,
severity rules, ignore list and per-severity Block / Redact / Alert as chat and
`/v1/systemone` (`services/systemone_dlp.py`).

- **Scanned before the model:** the state, the caller's text inside the field
  specifications (instructions, enum values …; not field names, object keys or
  schema words such as `type`, `unit`, `interval`), and the text layer of PDFs
  (first 4 pages; `pdfplumber`, 15 s at most). PDFs are parsed only while DLP is
  on, and only after the quota / RPM check.
- **Pictures cannot be masked.** Images and PDF pages reach the model as
  pictures, so for every request with `images` or `documents` the **extracted
  values** are scanned after the answer as well (every string in an answer, and
  the numbers in `value` / `guess`), under the same prompt-side actions. The
  audit row counts images and text-less PDFs as `dlp_unscanned_media`.
- **Block:** input → refused before any model runs (after the quota / RPM
  check), `422` with `loc: ["body", "state"]`; output → the answer is
  withheld, `422` with `loc: ["body", "images"]` (or `"documents"`) and a
  message about "the response". The row is recorded as failed and nothing is
  charged (as a blocked chat response).
- **Redact:** input values are replaced with `[REDACTED: category]` in the
  state and field text before the model sees them (overlapping findings are
  merged into one placeholder); spans in the answer are translated back to
  offsets in the caller's original state (a span inside a masked value becomes
  `null`), and `state_text` is the caller's original text. With media, values
  read from the pictures that match a finding are masked in the answer too.
  Output findings are masked wherever they appear in an answer, and that
  answer's spans cleared. `metadata.dlp = {"action": "redacted", "categories": [...]}`.
- **Alert:** the scanned text (and, with media, the extracted values) is handed
  to the DLP worker in memory (`enqueue_text_for_dlp`, cut to
  `dlp.max_scan_chars`, within a per-process budget); only the masked finding
  is written.
- DLP off → none of this runs. No Block or Redact severity enabled → no inline
  scan, no added latency. A scanner outage fails open, as on chat.

## Metering and privacy

Every request writes a `requests` row (endpoint, model, backend, token counts,
timing, status). `parameters` holds the shape: number of fields, the set of
field types, state length, image and document counts, option flags, the
requested model name, fallback and DLP outcome.

These requests are recorded with `modality` `extract` (`GET /api/admin/audit/{id}` returns it); before
2.9.139 it was `chat`. On Admin > Audit, recognize them by their endpoint.

**The audit log keeps the request and the answer under the same policy as LLM
requests** (`AUDIT_LOG_ENABLED` with `AUDIT_LOG_PROMPTS` / `AUDIT_LOG_RESPONSES`,
`services/systemone_audit.py`):

- **Request** (`requests.messages`): the caller's original body as a JSON
  object (`{"systemone": "extract", "state", "fields", "reference_date",
  "options", "model"}`), before any DLP redaction. Images and PDFs are written
  to `<artifact_storage_path>/request_images/<dir>/` and referenced by path
  (`file`, `content_type`, `bytes`, `rotation`), exactly as chat's inline images
  are, so `retention.request_images_days` governs them. Kept for completed,
  failed and DLP-blocked requests; a request refused by validation or quota
  writes no row and no files.
- **Answer** (`responses.content`): JSON text with `model`, `upstream_model`,
  `answers` (diagnostics stripped unless `extract.diagnostics` is on),
  `truncated` and `usage`: the model's original answer, before any DLP output
  masking. A completed request has `finish_reason` `stop`; an answer DLP
  blocked is kept with `finish_reason` `dlp_blocked`.
- Building the record is best effort: if the media cannot be written or the
  body cannot be serialized, the failure is logged by type, `messages` is left
  empty and the request goes on. Logs still never carry request text.

The row records every token the server processed (`input_tokens`, `output_tokens`).
Quota is charged by MindRouter's usual rule, input plus output with repeated
input charged once: `state_tokens + image_tokens + schema_tokens +
output_tokens`. (`input_tokens` counts the state and images again for each
pass, one per field or list item, because Cloudflare's runtime reads them again
for each. The server's optional prefix reuse reads a shared image or PDF prefix
once; the reported `usage` and the charge are the same either way.) Without
that breakdown, all of `input_tokens`. A failed or blocked request is charged
nothing.

Prometheus: `mindrouter_extract_requests_total{model,backend,status}`,
`mindrouter_extract_fields_total{model,type}`,
`mindrouter_extract_latency_seconds{model}`,
`mindrouter_extract_tokens_total{model,type=input|output}`,
`mindrouter_extract_fallbacks_total{requested,answered_by}`. Log event
`extract_request`.

## Operations

Admin → Settings → "Extraction API (System One: Extract)", or `app_config`:

| Key | Default | Meaning |
|---|---|---|
| `extract.enabled` | `false` | Master switch (404 when off) |
| `extract.default_model` | `clairic` | What `extract-latest` and a missing `model` resolve to |
| `extract.upstreams` | `{}` | `{"clairic": {"url": "https://aspen4.hpc.uidaho.edu:8011", "api_key": "…", "model": "clairic", "timeout": 120, "images": true, "documents": true, "replicas": [{"url": "https://marten.hpc.uidaho.edu:8001", "api_key": "…"}]}}`. `/v1/extract` is appended to `url`; `timeout` ≤ 300 s. `replicas` (up to 16) lists more copies of the same model; the other keys are shared. Keys, replicas' too, are masked as `(stored)` in the form. |
| `extract.fallbacks` | `{}` | `{"clairic": "clairic-flash"}`: one hop, both names must be servers above. Not used for a caller who has reached the alternative's own [RPM limit](index.md#rate-limiting): the original error is returned |
| `extract.max_state_chars` | `262144` | Longest state (hard cap 262,144) |
| `extract.max_fields` | `64` | Most fields per request (hard cap 256) |
| `extract.backend_concurrency` | `4` | Requests one app worker sends one server at a time, for a server that is not scheduled. A scheduled copy uses its backend's `max_concurrent` across all workers instead. |
| `extract.diagnostics` | `false` | Keep the runtime's diagnostic keys in answers |

### Monitoring an extraction server

Register it on Admin → Backends (or `POST /api/admin/backends/register`) with
engine `extract` (migration 092), the same URL as its `extract.upstreams`
entry, and its node and GPU. It is then health-polled (`GET /health`, not
`loading`), shown with GPU telemetry, never in the model catalog, and skipped
while unhealthy, disabled, draining or circuit-open (the fallback answers, or
`503`). Live 500/502/504 answers count against its circuit breaker; `503` is
"busy" and does not.

### Several copies: scheduling and failover

Since 2.9.135 the copies of a model (its `url` and its `replicas`) that are
registered as healthy `extract` backends go through the same scheduler as LLM
requests (`core/scheduler/upstream_dispatch.py`), as for decision servers
(docs/decisions-api.md, "Several copies of a decision server"):

* the request joins the fair-share queue with the caller's group weight, and
  the tokens charged are charged to the caller's share;
* the least busy healthy, circuit-closed copy answers;
* each copy takes at most its backend's `max_concurrent` requests at once,
  across all app workers. **Set it to what the server runs at once:** the
  Clairic server runs one request at a time and queues the rest (up to 32,
  60 s), so `1` keeps requests queued fairly in the gateway, and `2` keeps one
  waiting on the server so it never idles between requests. While every copy is
  full a request waits up to the upstream's `timeout`, then is busy (`503` with
  `Retry-After`, or the fallback answers);
* a copy that answers 500/502/503 or cannot be reached is left out and the next
  copy is tried in the same request and audit row; a timeout (504) is not
  retried on another copy; when every copy has failed the model fallback
  answers.

An unregistered copy is only used when no registered copy can answer, and is
dialed directly under `extract.backend_concurrency`, as before. The admin queue
monitor lists every registered copy under the model's name.

### The Clairic server

`clairic_service/` wraps Cloudflare's runtime: one request at a time (the
runtime's rule) with a bounded queue (`503` when full), a bearer key, a 13 MiB
body cap and `/health`. See its README for the venv and the systemd unit.

With `CLAIRIC_PREFIX_REUSE=1` the server prefills the image or PDF tokens a
request's passes share once instead of once per pass. On marten's H200 that
took receipt photos from 5.4 s to 1.35 s and four PDF pages from 30 s to 4.9 s,
with text unchanged and 99% of fields identical to the runtime's own path
(README: Behaviour). It is off by default; `/health` with the key reports it.
