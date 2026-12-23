# Anthropic auto mode & model discovery — design

**Status:** implemented (2026-12-13). The reference for what ships is
[decisions-api.md](decisions-api.md) (the decisions engine this builds on)
and the Anthropic rows in [index.md](index.md#anthropic-compatible-endpoint).
This file keeps the design and the decisions behind it; where the
implementation deviated from the plan, the deviation is noted inline.

**The three pieces, in one line each:**

1. **Model discovery for Anthropic clients** — `/anthropic/v1/models` starts
   serving the Anthropic list shape (with the `auto` entry) instead of the
   OpenAI-shaped body it delegates today.
2. **Auto mode on `/v1/messages`** — a request with `"model": "auto"` is
   answered by a decision model first (the System One engine MindRouter
   already runs), then the model it picks answers the conversation.
3. **A settings controller** — one new `app_config` key,
   `decisions.auto_model`, set on the existing Admin → Settings decisions
   card: which decision model picks the answering model for auto requests.

**A fourth piece, added 2026-12-14: the Claude Code picker view.** Claude
Code's `/model` picker only keeps a gateway model whose `id` contains
`claude`/`anthropic` (a hardcoded client-side filter), so a gateway serving
`Qwen3.8-27B` shows an empty picker. The Anthropic listing rewrites every
non-Claude id to `claude-router-<hex>` (the scheme LiteLLM uses) and decodes
it back on the way in, so the models appear in the picker and a selection
routes to the real model. See §2.5 and `backend/app/core/claude_code_ids.py`.

Everything below assumes the reader knows the decisions API: one `state` plus
typed `noul` / `choice` / `score` questions in, typed answers with
probabilities out, answered by letter scoring on a vLLM model or by an
upstream decision server (`clef`, `laya`, …). See
[decisions-api.md](decisions-api.md).

---

## 1. Why auto mode, and where it sits

Anthropic's own clients (Claude Code, the SDKs) send a model id the operator
configured. On a gateway that fronts a heterogeneous fleet, "which model
should answer this" is exactly the kind of decision the decisions API was
built for — the ticket-triage questions in [the benchmark](decisions-api.md#benchmarks)
are the same shape as "is this a coding task, a math task, or a long-context
task?". Auto mode lets an Anthropic client send `"model": "auto"` and let the
gateway decide, with the answer's probabilities visible to whoever wants
them.

It sits on `/v1/messages` (and its `/anthropic/v1/messages` twin — the same
handler, `backend/app/api/anthropic_api.py`), because that is the Anthropic
surface clients already point at MindRouter with. It also works on
`/v1/chat/completions`: an OpenAI client that names `"auto"` gets the same
conversation-stable routing, decided by the same model. Aliases remain the way
to pin intent (`default-llm`, `default-coder`, …); `auto` is the per-request
decision, and both can coexist.

**What auto is not:** it is not a replacement for aliases. An alias is a
static name an operator points at a model; `auto` is a per-request decision
made by a model. Both can coexist — an alias target may itself be answered by
auto if the operator ever wants that (not in this design).

## 2. Model discovery: the Anthropic list shape

Today `GET /anthropic/v1/models`
(`backend/app/api/anthropic_api.py:368`) delegates to `/v1/models` and
returns the OpenAI-shaped `{object: "list", data: [{id, object, created,
owned_by, capabilities, reasoning, is_alias, …}]}`. An Anthropic client can
call it, but the body is not the shape Anthropic publishes, and strict
parsers of that shape cannot read ours.

> **Corrected 2026-12-13.** The first implementation served
> `{data: [{name, type: "chat", created_at: <epoch>, capabilities: <flat
> booleans>}]}` — a shape guessed from the older Anthropic docs. The current
> published Models API
> (https://platform.claude.com/docs/en/api/models/list) uses `id` (not
> `name`), `type: "model"`, an RFC 3339 `created_at` string, nested
> `capabilities` (`{supported: bool}` per key, every known key present),
> `lifecycle`, `line`, `max_input_tokens` and `max_tokens`. A strict client
> (the SDK, Claude Code) could not parse the guessed shape and showed no
> models. The projection now follows the published contract; the example
> below is the corrected shape.

### The shape we serve

```json
{
  "data": [
    {
      "id": "auto",
      "type": "model",
      "display_name": "Auto (decided per request)",
      "created_at": "1970-01-01T00:00:00Z",
      "lifecycle": "active",
      "line": null,
      "max_input_tokens": null,
      "max_tokens": null,
      "capabilities": {"decisions": {"supported": true}, "image_input": {"supported": false}, "...": "..."}
    },
    {
      "id": "qwen/qwen3.8-27b",
      "type": "model",
      "display_name": "qwen3 (qwen/qwen3.8-27b)",
      "created_at": "2026-09-21T00:00:00Z",
      "lifecycle": "active",
      "line": null,
      "max_input_tokens": 1000000,
      "max_tokens": null,
      "capabilities": {"image_input": {"supported": true}, "thinking": {"supported": true, "types": {"...": "..."}}},
      "reasoning": {"toggleable": true, "levels": ["low", "medium", "high"], "default_level": "medium"}
    },
    {
      "id": "default-llm",
      "type": "model",
      "display_name": "default-llm (default-llm)",
      "created_at": "2026-09-21T00:00:00Z",
      "lifecycle": "active",
      "line": null,
      "max_input_tokens": null,
      "max_tokens": null,
      "capabilities": {"...": "..."},
      "is_alias": true,
      "alias_target": "qwen/qwen3.8-27b"
    }
  ],
  "has_more": false,
  "first_id": "auto",
  "last_id": "default-llm"
}
```

Rules:

- **Source: the same registry snapshot `list_models()` builds**
  (`backend/app/api/models_api.py:84`) — healthy backends, the catalog
  modality filter (`CATALOG_MODALITIES`, which already keeps image/video/
  speech models out), the per-model `reasoning` profile from
  `core/reasoning.py`, and the alias map (`registry.get_alias_cache()`).
  The Anthropic shape is a *projection* of that snapshot, never a second
  source of truth: the two listings must never disagree about which models
  exist.
- **`auto` is first**, and is listed **only when `decisions.enabled` is on**
  and `decisions.auto_model` resolves — the same "the feature is off, the
  name does not exist" convention the decisions API uses (404 when off,
  `decisions_api.py:259`). A client that never sees `auto` cannot send it.
- **Aliases keep `is_alias` / `alias_target`** (MindRouter additions; a
  strict Anthropic parser ignores unknown fields, the same bet
  `typesafe_model_list()` already makes — `systemone.py:393`).
- **`display_name`** is derived from the model's `family` / enrichment
  (`services/model_enrichment.py`) when present, else the raw name.
- **`capabilities`** are the nested `{supported: bool}` shape Anthropic
  publishes, every known key present (`image_input`, `pdf_input`,
  `structured_outputs`, `thinking` with its `types`, `effort`, `batch`,
  `citations`, `code_execution`, `server_tools`, `context_management`,
  `async_tools`). MindRouter's flat booleans map onto them; `decisions` rides
  in as an extra key a strict parser ignores.
- **`line`** maps a Claude family name when the model's family names one
  (opus/sonnet/haiku/fable/mythos), else null — never inferred from the id.
- **Pagination fields are stubs** (`has_more: false`, `first_id` /
  `last_id` from the sorted list) — the fleet is small enough that paging is
  meaningless; the fields exist so a client that expects them parses.
- **Errors stay Anthropic-shaped** — the existing 404/503 handling in
  `anthropic_api.py:94` (`not_found_error` / `overloaded_error` envelopes)
  is unchanged; only the *success* body changes shape.

### Where it lives

A new `anthropic_model_list()` projection in `models_api.py`, called from the
existing `/anthropic/v1/models` handler. The OpenAI `/v1/models` endpoint is
untouched. The in-app `/documentation` page and `docs/index.md` gain the new
shape and the `auto` row.

**Implemented:** `anthropic_model_list()` in `models_api.py`; the
`/anthropic/v1/models` handler in `anthropic_api.py` calls it with
`auto_enabled = decisions.enabled and a decision model is configured` (a
config read that fails lists the catalog without `auto` rather than failing
the endpoint). The projection follows the published Models API contract
(`id`, `type: "model"`, RFC 3339 `created_at`, nested `capabilities`,
`lifecycle`, `line`, `max_input_tokens`/`max_tokens`) — see the correction
note in §2.

## 2.5 The Claude Code picker view

Claude Code's `/model` picker keeps a gateway model only when its `id`
contains `claude` or `anthropic` (case-insensitive) — a hardcoded client-side
filter, documented in the
[gateway compatibility guide](https://code.claude.com/docs/en/llm-gateway-protocol.md#model-discovery),
that no gateway response can override. A gateway serving `Qwen3.8-27B`,
`gemma4`, … therefore shows an empty picker even with
`CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1` set.

The fix is the scheme LiteLLM uses (its
`litellm/rust/crates/claude/src/listing.rs`): list every non-Claude model
under a **reversible** id that does contain the word `claude`, and decode it
back to the real catalog name on the way in.

- **Encode (listing):** a model whose id the picker already accepts (contains
  `claude`/`anthropic`) is listed as itself. Any other id is listed as
  `claude-router-<hex of the name>`; a model with a ≥1M-token context window
  carries the `[1m]` mark Claude Code reads off the id. A rewritten entry also
  carries `source_model` (the real name) so the list stays readable.
- **Decode (request):** `/v1/messages` decodes a `claude-router-…` id back to
  the catalog name before anything reads the model. The decode only accepts an
  id that **re-encodes to itself**, so a forged, truncated, or stale id is
  never trusted as a real model — it falls through to the normal 404.
- **Scope:** the rewrite applies only when the request is from Claude Code
  (User-Agent `claude-cli/…` or `claude-code/…`) or Claude Desktop (a
  browser-style User-Agent containing `Claude/<version>`) *and* the Anthropic
  shape is being served. Desktop's filter is stricter than Claude Code's: it
  also drops ids naming another vendor (`qwen`, `gemma`, `llama`, …). Every other client — the OpenAI-shaped `/v1/models`, the
  Anthropic SDK without a Claude Code user agent, `/anthropic/v1/models` for
  non-Claude-Code callers — sees the real catalog ids, unchanged.

The scheme lives in `backend/app/core/claude_code_ids.py` (encode, decode,
`looks_listed`, `picker_accepts`, user-agent detection); the listing wires it
in `models_api.anthropic_model_list(..., claude_code_view=…)`, and the request
path in `anthropic_api.messages`. It is the same one-way hex encoding LiteLLM
ships, reimplemented in Python with the same inverse-check guarantee.

## 3. Auto mode on `/v1/messages`

### 3.1 The request

```json
{
  "model": "auto",
  "max_tokens": 1024,
  "messages": [{"role": "user", "content": "Write a haiku about autumn."}]
}
```

`"model": "auto"` is the only trigger. A request that names any other model
behaves exactly as today — no decision, no extra latency, no new code path.

### 3.2 The flow

```
anthropic_api.messages (model == "auto")
  │
  ├─ 1. decisions.enabled?            off → 404 (same as the decisions API)
  ├─ 2. build state from messages     §3.3
  ├─ 3. compile the choice question   §3.4
  ├─ 4. decide: get_decision_backend().decide()  or  upstream.answer()
  │       (the SAME code path /v1/systemone runs: prepare → attempt →
  │        fallback → quota → audit row)          §3.5
  ├─ 5. resolve the winning option → a catalog model name (alias-resolved)
  ├─ 6. canonical.model = winner;  run the normal inference path
  │       (check_paid_model_access, quota, audit, scheduler) — unchanged
  └─ 7. response names the model that answered (§3.6)
```

Step 4 is the whole point: auto mode reuses the decisions engine as-is.
`compile_plan` → `DecisionBackend.decide()` (vLLM letter scoring) or
`SystemOneUpstreamBackend.answer()` (Clef, Laya), with the same
`_prepare` / `_prepare_fallback` / `model_availability` / `openai_error`
logic, the same `decisions.max_state_chars` / `fanout` /
`backend_concurrency` bounds, the same DLP screening and audit policy. No
new decision engine, no second scoring recipe.

### 3.3 Building the state

The conversation is rendered into one state string the decision model reads:

```
system: <system text, if any>

user: <first user message>
assistant: <assistant reply>
user: …
```

- The **text** of every message participates. A message with image blocks also
  contributes its newest base64 images to the decision model through the System
  One `images` extension (see §5); a decision backend that cannot take images
  decides on the text alone.
- The render is capped at `decisions.max_state_chars`, exactly like a
  `/v1/systemone` state; an over-long conversation is truncated from the
  front (the newest turns matter most for "what should answer this") and the
  truncation is reported in the audit row, as `metadata.truncated` does for
  upstreams.
- The state never leaves the gateway except to the decision model, under the
  same audit policy as `/v1/systemone` (`systemone_audit.py`): the caller's
  original messages are kept in `requests.messages` when
  `AUDIT_LOG_PROMPTS` is on, the decision in `responses.content`.

### 3.4 The decision question

One `choice` question per request:

```json
{
  "state": "<rendered conversation>",
  "questions": {
    "answer_model": {
      "type": "choice",
      "instructions": "Which model should answer this conversation? Choose the model best suited to the task in the state (coding, mathematics, reasoning, long-context work, general chat).",
      "criteria": {
        "qwen/qwen3.8-27b": "General chat, coding, and reasoning tasks.",
        "…": "…"
      }
    }
  }
}
```

- **The option set is the admin-curated candidate list**: the models named in
  `decisions.allowed_models` plus `decisions.upstreams`, filtered to those
  the gateway can actually answer a *chat* request with (a decision upstream
  like `clef` that only speaks System One is **not** a chat candidate unless
  the operator also serves it as a chat model). Option descriptions come
  from the model catalog (`family`, `capabilities`) when available, else a
  fixed sentence.
- **≤ 20 options** — the letter-scoring cap (`MAX_OPTIONS`,
  `schema.py:35`). A larger candidate list is refused at config time, not at
  request time: the settings controller validates it (§4).
- The question id `answer_model` is internal; the ids are never shown to the
  model (System One's own rule).
- **One question per request** keeps the decision cheap (one scoring pass, or
  one upstream call) and keeps the audit row small.

### 3.5 The decision call: reuse, don't reimplement

`decisions_api.py` owns the whole operational shape — enabled gate, model
allow-list, `_prepare` / `_prepare_fallback`, availability, quota + RPM
before GPU work, the audited `requests` row, DLP, metrics, fallbacks. Auto
mode should call that machinery, not copy it. Two ways to do it:

- **(a) Internal call** — a new `services/decisions/auto.py` exposes
  `async def decide_auto_model(db, user, api_key, state_text, cfg) ->
  (winner, decision_meta)`, and `anthropic_api.py` calls it. The decisions
  *engine* (`compile_plan`, backends, fallbacks) is imported; the HTTP route
  in `decisions_api.py` stays an HTTP route. The audit row for the decision
  is written by the auto path itself (endpoint `/anthropic/v1/messages`,
  `parameters.backend = "decisions_auto"`, the decision in
  `responses.content`), so the dashboard and retention treat it like any
  other request.
- (b) An internal HTTP call to `/v1/systemone` — rejected: it would pay
  auth, JSON, and response-parsing costs per message, and would double-write
  audit rows unless carefully suppressed.

**(a) is the design.** The decision outcome (winner, probabilities,
`metadata.fallback` when a fallback answered, `metadata.backend`) is carried
into the chat request as `decision_meta` so step 7 can report it.

**Implemented:** `services/decisions/auto.py` — `decide_auto_model()` runs
the whole leg (gates, candidates, DLP, quota, audit row, fallbacks,
metering) and returns an `AutoDecision` (winner, backend, probability,
fallback, decision id, truncation). The route imports it through
`services/decisions/__init__.py`. One deviation from the plan: the audit row
for the decision is written with `endpoint=/anthropic/v1/messages` and
`parameters.auto=true`, and the decision's own `responses` row holds the
System One answer payload (model, answers, usage, metadata.winner), not the
chat answer — the chat completion keeps its own row through the normal
inference path.

**Recursion guard.** The decision model is resolved from the config and is
always a concrete catalog name — `auto` never resolves to `auto`, and a
decision made by the decision model is never itself auto. The candidate list
excludes `auto` by construction (it is not a catalog model).

**The decision model is the one the admin set** — §4. If `decisions.auto_model`
is unset it defaults to `decisions.default_model` (the same model `jev-latest`
resolves to), so a deployment that already runs the decisions API gets auto
mode with zero new configuration.

### 3.6 The response

**Non-streaming:** the normal Anthropic message body, with `model` set to
the model that answered — the winner, not `"auto"`:

```json
{
  "id": "msg_…",
  "type": "message",
  "role": "assistant",
  "model": "qwen/qwen3.8-27b",
  "content": [{"type": "text", "text": "…"}],
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 412, "output_tokens": 96}
}
```

**Streaming:** no new events. `message_start.model` already echoes the
resolved model, so a client sees the winner in the first event and the rest
of the stream is byte-identical to today. This is deliberate: an unknown SSE
event type is a parsing risk for every client, and the decision is visible
in the audit row and the `x-mindrouter-decision` response header instead:

```
x-mindrouter-decision: model=qwen/qwen3.8-27b; p=0.83; backend=vllm_logprobs
```

**Errors** keep the Anthropic envelope:

| Case | Status | Body |
|---|---|---|
| `decisions.enabled` off | 404 | `not_found_error` ("Auto mode is not enabled on this server") |
| No decision model configured / candidate list empty | 404 | same envelope |
| Decision model unavailable (no healthy replica, upstream down, no fallback) | 503 | `overloaded_error` + `Retry-After` (as `model_availability` does) |
| Decision failed while answering (5xx from the model) | 502 | Anthropic `api_error` envelope |
| Caller's request invalid (bad messages, etc.) | 400/422 | as today — validation happens before any decision work |
| Winner model unavailable at chat time | 503 | as today's model-availability path |

### 3.7 Metering, quota and billing

- **The decision call is charged** like a `/v1/systemone` call: prompt tokens
  not served from the prefix cache plus the scoring token(s), via the same
  `_check_quota` + `incr_quota_redis` path (`decisions_api.py:336`). It is
  *not* charged to the paid-model ledger unless the decision model itself is
  billable — the ledger row is written by the inference path for the chat
  completion, and the decision row is a separate `requests` row with its own
  model, exactly as a fallback's failed attempt gets its own row today.
- **The chat completion is charged once**, through the normal
  `InferenceService` path, including `check_paid_model_access` — so an auto
  request that lands on a billable model still requires a paid key, and the
  price snapshot / `paid_usage` ledger row are written by the existing code.
- **Metrics:** the decision leg emits the existing
  `mindrouter_decisions_*` counters with `model=<decision model>` and a new
  `backend="decisions_auto"` label value, plus the log event
  `decision_request` with `endpoint=/anthropic/v1/messages`. No new metric
  names: auto traffic is decisions traffic, and the dashboard's decisions
  views already aggregate it.
- **RPM:** the decision call counts as one request against the caller's RPM
  (as `/v1/systemone` does); the chat completion counts as the second. A
  caller on a tight RPM limit sees auto mode cost them two requests — that is
  truthful and documented.

### 3.8 Conversation stickiness

An agent's turns are the same conversation grown: turn N's request carries
turn N-1's messages plus the reply and the tool results. Deciding from scratch
every turn costs the decision latency and can flip the answering model
mid-conversation. So the decision is made once and remembered.

- **The key** is a keyed hash (the server secret, so nothing is forgeable from
  outside) of `(api key id, decision model, candidate set, first user message
  text)`. The first user message is the task: it is constant across the
  conversation's turns, so every later turn finds the same key. Keying the
  first message rather than the whole history keeps the lookup O(1) — a long
  conversation does not re-hash its whole prefix each turn.
- **The winner is cached** in Redis (`mr:auto:<key>`, TTL 6 h — a long agent
  session outlives 30 minutes). A later turn that finds a remembered winner
  that is still a candidate reuses it and returns without a decision call, an
  audit row, or a quota charge (`backend_name="auto_sticky"`).
- **A miss decides fresh**, and the fresh winner is remembered at the end. A
  failed decision is *not* remembered — a 502 must not pin a conversation to
  garbage.
- **Invalidation is built in:** changing the decision model, the candidate
  set, or the api key orphans the old decisions instead of serving a winner
  that is no longer offered. A remembered winner that is no longer a candidate
  is ignored (decide fresh).
- **Redis is best-effort:** an outage costs stickiness (every turn decides
  fresh), never correctness or the answer.
- **A compacted conversation decides fresh.** Claude Code rewrites the history
  into a summary on compaction, so the first user message changes and the key
  changes — correct, a compacted conversation is a new conversation.

## 4. The settings controller: `decisions.auto_model`

One new `app_config` key, saved on the **existing** Admin → Settings
"Decisions API (System One)" card (`set_decisions` handler,
`dashboard/routes.py:6893`; template
`dashboard/templates/admin/settings.html:229`).

| Key | Default | Meaning |
|---|---|---|
| `decisions.auto_model` | `decisions.default_model`'s value | The decision model that answers `auto` requests on `/v1/messages`. Must be one of `decisions.allowed_models` ∪ `decisions.upstreams` (validated like `default_model` is today, `routes.py:6960`). |

- **Validation:** a name not in the offered set is refused on save with the
  same redirect-and-error pattern `default_model` uses — never silently
  downgraded. The candidate list for the choice question is derived from
  `allowed_models` ∪ `upstreams` at request time (with the chat-candidate
  filter of §3.4), so the admin never maintains a second list.
- **Read path:** `get_decisions_config()`
  (`services/decisions/__init__.py:97`) gains `"auto_model": get("auto_model",
  cfg["default_model"])` — one line, same `_load_settings` batch.
- **Form:** one text input beside "Default model", with a hint that it may
  be any model the decisions card offers; the summary line
  (`settings.html:271`) gains `auto <model>`. The admin-action log records
  it by name (no secrets involved).
- **Docs:** `docs/decisions-api.md`'s operations table and the
  `/documentation` settings reference (the table at
  `documentation.html:3537`) gain the row.

**What this deliberately does not add:** a second enable switch (auto mode
rides `decisions.enabled` — one feature, one switch), a per-user override
(the operator's decision model is the operator's decision), or a way to pick
a different decision model per request (that would be a wire extension, not
a settings row — and `auto` already means "the admin's choice").

## 5. Limits and known risks

- **Images participate, when the decision model can take them.** The
  conversation's newest base64 images (up to `MAX_IMAGES`) are shown to the
  decision model through the System One `images` extension, so an auto request
  about a screenshot is decided on the screenshot and not on its text alone.
  Each image is checked by `services/decisions/images.py` exactly as a
  `/v1/systemone` caller's images are; a remote image URL is not fetched. A
  decision backend that cannot take images (an upstream without
  `images: true`, or letter scoring on a non-vision replica) decides on the
  text alone rather than failing — the images are an enhancement to the
  decision, never a requirement for it.
- **The decision is conversation-stable, not per-message.** Re-deciding every
  turn costs the decision latency (p50 ~0.2–0.7 s on the fleet,
  [decisions-api.md#benchmarks](decisions-api.md#benchmarks)) and can flip the
  answering model mid-conversation — the prompt cache is lost and tool-use
  behavior goes incoherent between turns. So the decision is made once, on the
  first turn that carries a user message, and remembered for the conversation
  (§3.8). A later turn of the same conversation reuses the winner without a
  decision call; a compacted conversation (a rewritten history) has a
  different first message, so it decides fresh — correct, a compacted
  conversation is a new conversation.
- **The decision model leans cautious** (the benchmark's known bias: it
  over-picks the conservative option). For model selection that bias is
  harmless — picking the *general* model for an ambiguous task is the safe
  answer — but it means auto mode will under-route to specialist models
  until an operator fits a bias (the per-question bias recipe in
  [decisions-api.md](decisions-api.md#benchmarks) is the path, not built).
- **Candidate list ≤ 20** (letter scoring's cap). An operator with more
  chat models must either curate the list or accept that auto mode is
  unavailable on that deployment (refused at config time, §4).
- **No scheduler slot for the decision call** — same as `/v1/systemone`:
  scoring calls go straight to a replica, bounded by
  `decisions.backend_concurrency` and RPM. The chat completion takes its
  normal scheduler slot.
- **Streaming clients cannot see the probabilities** in the stream (no new
  SSE events, §3.6); the header and the audit row carry them.
- **The decision is a `choice` over model names**, so a model whose name is
  not a single-token letter per option (all catalog names are fine — the
  option is the *letter*, the name is the key) — the letter-scoring recipe
  is unchanged; only the keys are model names.

## 6. Implementation shape (as built)

| Piece | File(s) | Nature |
|---|---|---|
| Anthropic list projection | `api/models_api.py` (`anthropic_model_list()`), called from `api/anthropic_api.py` | new code, no migration |
| Claude Code picker view | `core/claude_code_ids.py` (encode/decode/`looks_listed`/user-agent), wired into `models_api.anthropic_model_list(..., claude_code_view=…)` and decoded in `anthropic_api.messages` | new code, no migration |
| Auto decision helper | `services/decisions/auto.py`: state render, candidate list, choice-question build, `decide()`/`answer()` call, winner resolution, audit row, quota, DLP, fallbacks, conversation stickiness (§3.8), images (§5) | new code; imports the existing engine |
| Decision cache | `core/redis_client.py` (`get_auto_decision`/`set_auto_decision`, `mr:auto:` prefix, 6 h TTL) | new functions |
| Auto branch in the messages handler | `api/anthropic_api.py`: `model == "auto"` → helper → set `canonical.model` → existing path; `x-mindrouter-decision` header on both paths | small edit |
| Auto branch on the OpenAI surface | `api/v1_openai.py`: `model == "auto"` on `/v1/chat/completions` → the same helper → set `canonical.model`; `_auto_error` reshapes a refusal into the OpenAI envelope | small edit |
| Token counting | `api/anthropic_api.py`: `/v1/messages/count_tokens` → `{"input_tokens": N}`; `model: "auto"` counts against the decision model | new route |
| Config key | `services/decisions/__init__.py` (`get_decisions_config`: `auto_model`, defaulting to `default_model`) — **no migration** (`app_config` is key/value) | one line + save path |
| Settings controller | `dashboard/routes.py` (`set_decisions`), `templates/admin/settings.html` | edit, same pattern as `default_model` |
| Docs | `docs/decisions-api.md`, `docs/index.md`, in-app `/documentation` | edit |
| Tests | `tests/unit/test_anthropic_auto.py` (the decision leg, the list projection, the route branch, the picker scheme), `tests/unit/test_decisions.py` (the config default) | new + edit |

No migration, no env var, no new dependency. Removal is deleting
`services/decisions/auto.py`, `core/claude_code_ids.py`, the auto branch, the
`decisions.auto_model` row and the doc sections — the same "one layer, one
place" property the decisions API was built with.

## 7. Open questions for review

1. **Should `auto` also work on `/v1/chat/completions`?** **Yes — built.** The
   trigger and the state render are shared with `/v1/messages`; an OpenAI
   client that names `"auto"` gets the same conversation-stable routing. The
   reserved-id surface does *not* double: the OpenAI surface has no
   Claude-Code-style picker, so there is no reversible id to decode, and the
   OpenAI error shapes are handled by `_auto_error` (the decision leg's status
   is already the right HTTP code; it is only given the OpenAI error body). The
   Responses API is not wired yet — a caller that wants auto on that surface
   pins a model.
2. **Should the decision be a `score` over "capability fit" instead of a
   `choice` over model names?** A `choice` is directly interpretable (the
   winner is the answer) and needs no mapping layer; a `score` over
   capabilities would let one decision serve several models and could be
   thresholded, but adds a mapping step and a calibration question. `choice`
   is the v1 answer; revisit if operators want finer control.
3. **Candidate-list curation.** Deriving candidates from
   `allowed_models ∪ upstreams` (with the chat filter) is zero-config but
   couples auto mode to the decisions config. An admin-curated
   `decisions.auto_candidates` list is more explicit but is a second list to
   maintain. v1 derives; the setting is the escape hatch if derivation ever
   proves wrong.
4. **Where the decision header goes.** `x-mindrouter-decision` is a
   MindRouter invention; if Anthropic clients ever grow a convention for
   "which model answered", follow it.