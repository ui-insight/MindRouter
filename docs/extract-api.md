# Extraction API (System One: Extract)

**Status: experimental.** Off unless `extract.enabled`.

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
| `fields` | Required, non-empty object, at most `extract.max_fields` (default 64, hard cap 256). Names match `^[A-Za-z_][A-Za-z0-9_.\-]{0,63}$`. Each spec is an object whose `type` is one of `text number date time datetime duration boolean enum object list compute estimate forecast`. The whole block ≤ 256,000 characters as JSON. |
| `state` | String, object or array. Objects and arrays are rendered as JSON text (`json.dumps(..., ensure_ascii=False)`, as Cloudflare's helper does). ≤ `extract.max_state_chars` (default 262,144). Required unless images or documents are sent. |
| `model` | Optional. `null` or `extract-latest` → `extract.default_model`. A leading `@cf/cloudflare/` is dropped; `clairic-27b` means `clairic`. Otherwise a name in `extract.upstreams`. |
| `images` | ≤ 4: data URL or `{content_type, base64, rotation}` (rotation 0/90/180/270). PNG, JPEG or WebP, checked to really be that type; 4 MiB and 16 MP each. No remote URLs. |
| `documents` | ≤ 4 PDFs: `data:application/pdf;base64,…` or `{content_type: "application/pdf", base64}`; must start `%PDF-`; 4 MiB each. |
| media together | Images + documents ≤ 4 items and ≤ 8 MiB decoded. (Clairic also caps rendered pages + images at 4: its 422.) |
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
  `confidences` / `p_nulls` probabilities, `usage` plausible counts, else `502`.
- **Runtime diagnostics are removed** unless `extract.diagnostics` is on:
  `decoder`, `raw`, `tokens`, `log_probability`, `grounding_method` and every
  `*_method` key (how the local runtime reached the answer; not part of
  Cloudflare's documented response). They are removed from each answer and from
  nested answers (`steps`, `fields`, `items`), never from inside a `value`.
- The first request with a new combination of field types takes seconds (the
  server compiles for it); repeated shapes take about 0.4 s for a few fields.

## Errors

| Status | When |
|---|---|
| 401 | No or bad API key |
| 404 | API disabled |
| 413 | Body too large |
| 422 | Gateway validation, the model server's refusal, or a DLP block (`type: "dlp_blocked"`) |
| 429 | Quota or RPM |
| 502 | Server unreachable, failed, or a reply that fails the checks |
| 503 | Unavailable (down, disabled, circuit open) or busy, with `Retry-After`, and no usable fallback |
| 504 | Server timed out |

## Data-loss prevention

Requests go through the site's DLP policy (Admin → DLP), the same scanners,
severity rules, ignore list and per-severity Block / Redact / Alert as chat and
`/v1/systemone` (`services/systemone_dlp.py`).

- **Scanned:** the state, the caller's text inside the field specifications
  (instructions, enum options, units …, not field names), and the text layer of
  PDFs (first 4 pages; `pdfplumber`).
- **Not scanned:** images, and PDFs without a text layer (scans). For those
  requests the **extracted values** are scanned after the answer, as the
  readable form of that input, under the same prompt-side actions. The audit
  row counts them as `dlp_unscanned_media`.
- **Block:** input → refused before quota or any model call, `422` with
  `loc: ["body", "state"]`; output → the answer is withheld, `422` with
  `loc: ["body", "images"]` and a message about "the response"; the row is
  recorded as failed and nothing is charged (as a blocked chat response).
- **Redact:** input values are replaced with `[REDACTED: category]` in the
  state and field text before the model sees them; spans in the answer are
  translated back to offsets in the caller's original state (a span inside a
  masked value becomes `null`). Output values are masked in `value` / `guess`
  and their spans cleared. `metadata.dlp = {"action": "redacted", "categories": [...]}`.
- **Alert:** the scanned text (and, for images, the extracted values) is handed
  to the DLP worker in memory (`enqueue_text_for_dlp`); only the masked finding
  is written.
- No Block or Redact severity enabled → no inline scan, no added latency. A
  scanner outage fails open, as on chat.

## Metering and privacy

Every request writes a `requests` row (endpoint, model, backend, token counts,
timing, status). `parameters` holds only the shape: number of fields, the set of
field types, state length, image and document counts, option flags, the
requested model name, fallback and DLP outcome. **The state, field names,
instructions, images and documents are never stored or logged.** Quota is
charged `input_tokens + output_tokens` (MindRouter's usual rule; Cloudflare bills
input only). A failed or blocked request is charged nothing.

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
| `extract.upstreams` | `{}` | `{"clairic": {"url": "https://marten.hpc.uidaho.edu:8001", "api_key": "…", "model": "clairic", "timeout": 120, "images": true, "documents": true}}`. `/v1/extract` is appended to `url`; `timeout` ≤ 300 s. Keys are masked as `(stored)` in the form. |
| `extract.fallbacks` | `{}` | `{"clairic": "clairic-flash"}`: one hop, both names must be servers above |
| `extract.max_state_chars` | `262144` | Longest state (hard cap 262,144) |
| `extract.max_fields` | `64` | Most fields per request (hard cap 256) |
| `extract.backend_concurrency` | `4` | Requests one app worker sends one server at a time |
| `extract.diagnostics` | `false` | Keep the runtime's diagnostic keys in answers |

### Monitoring an extraction server

Register it on Admin → Backends (or `POST /api/admin/backends/register`) with
engine `extract` (migration 092), the same URL as its `extract.upstreams`
entry, and its node and GPU. It is then health-polled (`GET /health`, not
`loading`), shown with GPU telemetry, never in the model catalog, and skipped
while unhealthy, disabled, draining or circuit-open (the fallback answers, or
`503`). Live 500/502/504 answers count against its circuit breaker; `503` is
"busy" and does not.

### The Clairic server

`clairic_service/` wraps Cloudflare's runtime: one request at a time (the
runtime's rule) with a bounded queue (`503` when full), a bearer key, a 13 MiB
body cap and `/health`. See its README for the venv and the systemd unit.
