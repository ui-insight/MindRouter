# clairic_service

HTTP server for Cloudflare's **Clairic** extraction model
([Cloudflare/clairic](https://huggingface.co/Cloudflare/clairic), Apache-2.0;
27.8B, fine-tuned from Qwen3.8-27B; also
[Cloudflare/clairic-flash](https://huggingface.co/Cloudflare/clairic-flash),
9.7B from Qwen3.5-9B). Cloudflare ships weights and a Python runtime
(`clairic_model.py`, `clairic_runtime/`) but no server; this is the server
MindRouter's [extraction API](../docs/extract-api.md) forwards to.

## Endpoints

| Method | Path | Auth | |
|---|---|---|---|
| POST | `/v1/extract` | bearer | A System One: Extract request, passed to the runtime unchanged; its reply plus `metadata.seconds` |
| GET | `/health` | none / bearer | `{"status": "ok"}`; with the key also revision, queue, and GPU memory (`allocated_gib`, `peak_reserved_gib`, `device_free_gib` …) |
| GET | `/v1/models` | bearer | The served name and revision |

Errors: `401` key, `413` body over `CLAIRIC_MAX_BODY_BYTES`, `422` invalid JSON
or the runtime's refusal (pydantic errors are described without quoting the
input), `503` queue full (`Retry-After: 1`) or still loading, `500` inference
failed (never the error's text). Nothing about a request is logged but its
timing and token counts.

## Behaviour

- **One request at a time.** The runtime requires `max_concurrency = 1` and
  raises `ClairQueueFull` for a second request; it parallelises the *fields* of
  one request itself (up to 32 decoded together on the 27B). The server admits
  callers one by one; up to `CLAIRIC_MAX_QUEUE` wait, the rest get `503`. A
  cancelled request is drained by the runtime before the next is admitted; the
  server retries `ClairQueueFull` for up to 30 s meanwhile, reusing the request it validated once.
- **Disconnects** cancel the caller's work (waiting or running).
- One instance per GPU. A second copy on the same card holds the weights twice
  and shares the same compute.
- **Shared-prefix reuse** (`CLAIRIC_PREFIX_REUSE=1`, off by default;
  `prefix_reuse.py`). The runtime answers a request in many passes (one per
  field or list item) and its Transformers engine prefills every pass from
  scratch, so an image or PDF is read once per pass. The media come first in
  every pass prompt, so with this on the passes of a call prefill that shared
  prefix once, continue each group of equal-length prompts from a copy of it
  (no padding, so the linear-attention state stays exact), and decode through
  the runtime's own `generate`, grammar and scoring from the merged cache.
  Text requests share only the system prompt (the field's instructions precede
  the state) and go to the runtime unchanged, as does any call the path does
  not recognise. It installs only if every runtime and transformers internal it
  uses is present; an unexpected error reruns that call on the runtime's path
  (logged by type only). `/health` with the key reports `prefix_reuse`
  (`calls_reused`, `calls_passed_through`, `fallbacks`, `prefill_tokens_saved`).
  Peak GPU memory rises (68 → 88 GiB on the suite below) because the prefix's
  KV is copied per row for decoding; `CLAIRIC_PREFIX_KV_TOKENS` bounds one
  decode batch.

## Configuration (environment)

| Variable | Default | |
|---|---|---|
| `CLAIRIC_API_KEY` | (required) | Bearer key. `CLAIRIC_ALLOW_NO_AUTH=1` serves without one. |
| `CLAIRIC_MODEL` | `Cloudflare/clairic` | HF repo id or a local snapshot directory (pin a commit: use the snapshot dir) |
| `CLAIRIC_REVISION` | | Commit to download when `CLAIRIC_MODEL` is a repo id |
| `CLAIRIC_SERVED_NAME` | `clairic` | |
| `CLAIRIC_HOST` / `CLAIRIC_PORT` | `127.0.0.1` / `18011` | |
| `CLAIRIC_MAX_LENGTH` | `65273` | Input tokens per request (the runtime's maximum) |
| `CLAIRIC_MAX_QUEUE` | `32` | Requests waiting behind the running one |
| `CLAIRIC_QUEUE_TIMEOUT` | `60` | Seconds a request waits for its turn before `503` (keep below the gateway's timeout, so queueing reads as busy, not as a timed-out server); `0` = no limit |
| `CLAIRIC_MAX_BODY_BYTES` | 13 MiB | 8 MiB of media as base64 plus the state |
| `CLAIRIC_MEMORY_FRACTION` | unset | `torch.cuda.set_per_process_memory_fraction`, for a shared card |
| `CLAIRIC_PREFIX_REUSE` | `0` | `1` prefills the image/PDF prefix a request's passes share once (see Behaviour) |
| `CLAIRIC_PREFIX_KV_TOKENS` | `262144` | Cached tokens (rows × longest prompt) one decode batch may hold on that path; lower it on a shared card |

## Install (as on marten, 2026-11-29)

Cloudflare's tested stack is torch 2.13.0 (CUDA 13.0) + transformers 5.10.2,
pinned in the model repo's `requirements.txt`. It needs a CUDA-13 driver (≥ 580).

```bash
python3.11 -m venv /data/vllm/.venv-clairic
V=/data/vllm/.venv-clairic
$V/bin/pip install --upgrade pip wheel setuptools
$V/bin/pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
$V/bin/pip install -r <snapshot>/requirements.txt "fastapi>=0.115" "uvicorn>=0.32"
# Triton 3.7.1 bundles ptxas 12.8, which cannot read torch cu130's PTX
# (the fleet's 'cubin' crash). Add the CUDA 13.0 ptxas and point Triton at it:
$V/bin/pip install --no-deps nvidia-cuda-nvcc==13.0.88
```

- Weights: `HF_HOME=<cache> hf download Cloudflare/clairic --revision <commit>` (55.9 GB).
- On Hopper the runtime loads FlashAttention-3 from the Hub
  (`kernels-community/flash-attn3`, build `torch-stable-abi210-cu130-x86_64-linux`).
  Download it once so the service can run with `HF_HUB_OFFLINE=1`.
- Unit: `deploy/clairic-service.service` (set `TRITON_PTXAS_PATH`, keep
  `TRITON_CACHE_DIR` and `XDG_CACHE_HOME` on local disk).

## Measured (marten GPU0, H200, 2026-11-29)

- Load 27.5 s; 55.95 GiB allocated / 58.4 GiB reserved at idle.
- A 4-field invoice: 0.41 s warm. The first request with a new combination of
  field types took 3–29 s (one-time compilation).
- The log line about transformers' Qwen "fast path" (`causal-conv1d` missing)
  does not matter: the runtime replaces those layers' convolution, attention
  and matrix multiplies with its own kernels (Triton, FlashAttention-3,
  DeepGEMM). Prefill already runs near the card's BF16 limit (~11k tokens/s);
  the time goes to re-reading the input once per pass.

Shared-prefix reuse, same server over HTTP, one request at a time
(100 CORD receipt photos plus a 32-request mix of receipts, text and images):

| | Off | `CLAIRIC_PREFIX_REUSE=1` |
|---|---|---|
| Receipt photo, median | 5.4 s | 1.35 s |
| Four PDF pages, 9 fields | 30.1 s | 4.9 s |
| Text (NSF page 16 fields / weather / 13k-token document) | 4.0 / 2.2 / 6.4 s | unchanged |
| Throughput, receipts / mix | 0.20 / 0.25 req/s | 0.74 / 0.66 req/s |
| Fields identical to "off" | | 99% (confidences within 0.07) |
| Receipt totals right / item-name F1 | 95/95 / 0.886 | 95/95 / 0.882 |
| Same answer every run | yes | yes |

## Tests

`backend/app/tests/unit/test_clairic_service.py` and
`backend/app/tests/unit/test_clairic_prefix_reuse.py` (no GPU, no torch: the
runtime is replaced through `server.MODEL_FACTORY`; the reuse path's planning
is pure Python and its GPU part is replaced).
