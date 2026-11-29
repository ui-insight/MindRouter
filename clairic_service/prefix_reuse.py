############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# clairic_service/prefix_reuse.py: shared-prefix reuse for
# the image and PDF passes of Cloudflare's Clairic runtime.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Shared-prefix reuse for the image and PDF passes of Cloudflare's Clairic runtime.

Clairic answers a request in many autoregressive passes (one per field or list item), and its
Transformers engine prefills every pass from scratch. A request with a picture therefore reads the
image tokens once per pass: a receipt photo (about 1,100 tokens) some 32 times, four PDF pages
(about 6,100 tokens) up to 45 times. The runtime puts the media first in every pass prompt, so the
passes of one call share that prefix exactly. (Text passes do not: the field's instructions come
before the state, so they share only the system prompt and are left alone.)

With this installed, an AR call whose passes all carry the same prepared media, and share at least
``min_prefix`` tokens that hold every image token, runs as follows:

1. Prefill the shared prefix once (batch 1), with the same 3D positions a full prefill uses.
2. For each group of passes whose prompts have the same length, copy that cache and prefill the
   rest of the prompt (all but its last token) together. There is no padding inside a group, so
   the linear-attention convolution and recurrent state stays exact.
3. Merge the rows into the engine's own pool-owned decode cache, right-aligned: the layout a
   left-padded prefill produces. Set the model's ``rope_deltas`` as that prefill would.
4. Call the same ``generate``, grammar processor and confidence scoring the runtime uses. It sees
   a cache holding all but the last prompt token, processes that token and decodes as usual
   (decoder CUDA graphs included).

Every other call goes to the runtime unchanged. An unexpected error in the reuse path is logged by
type and the call is rerun on the runtime's own path; a cancellation still propagates.

Measured on one H200 (2026-11-29, 100 CORD receipts plus a 32-request mix): four PDF pages
30.1 s -> 4.9 s, receipt photos 5.4 s -> 1.36 s median, text unchanged; 99% of fields identical
to the unpatched runtime (the rest is drift from prefilling in two steps), confidences within
0.07, and deterministic from run to run. Peak GPU memory rises (68 -> 88 GiB on that suite)
because the prefix's KV is copied per row for decoding; ``kv_token_budget`` bounds one decode
chunk (rows x longest prompt).

torch, transformers and the runtime are imported lazily, so the service's unit tests run
without them.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger("clairic_service")

DEFAULT_MIN_PREFIX = 256
DEFAULT_KV_TOKEN_BUDGET = 262_144

# Keyword arguments the runtime passes to TransformersEngine._generate that this path handles.
# Anything else (a future runtime's new option) sends the call down the runtime's own path.
HANDLED_KWARGS = frozenset({
    "input_ids", "image_data", "sampling_params", "rid", "token_ids_logprob", "_cancelled",
    "cache_salt", "return_logprob", "logprob_start_len",
})

# What install() needs from the runtime's engine before it will touch it.
REQUIRED_ENGINE_ATTRIBUTES = (
    "_generate", "_inputs", "_grammar", "_decoder_graphs", "batch_size", "eos", "image_token",
    "tokenizer", "backbone", "device",
)


# ---------------------------------------------------------------------------
# Planning (pure Python)
# ---------------------------------------------------------------------------

def common_prefix_length(sequences: Sequence[Sequence[int]]) -> int:
    """Tokens every sequence starts with (the lexicographic min and max bound them all)."""
    if not sequences:
        return 0
    first, last = min(sequences), max(sequences)
    length = 0
    for left, right in zip(first, last):
        if left != right:
            break
        length += 1
    return length


def shared_media_prefix(kwargs: Dict[str, Any], image_token: int,
                        media_identity: Callable[[Any], tuple],
                        min_prefix: int = DEFAULT_MIN_PREFIX) -> Optional[int]:
    """The prefix length an AR call can share, or None when it must take the runtime's path.

    Eligible: a batch of at least two passes, every pass carrying the same prepared media, a
    shared prefix of at least ``min_prefix`` tokens that holds every image token (none after it),
    and at least one token after it in every pass.
    """
    if set(kwargs) - HANDLED_KWARGS:
        return None
    sequences = kwargs.get("input_ids")
    if (not isinstance(sequences, list) or len(sequences) < 2
            or not all(isinstance(s, list) and s for s in sequences)):
        return None
    media = kwargs.get("image_data")
    if not isinstance(media, list) or len(media) != len(sequences) or not all(media):
        return None
    for name in ("sampling_params", "rid"):
        value = kwargs.get(name)
        if isinstance(value, list) and len(value) != len(sequences):
            return None
    try:
        identity = media_identity(media[0])
        if not isinstance(identity, tuple) or not identity or identity[0] != "prepared":
            return None
        if any(media_identity(item) != identity for item in media[1:]):
            return None
    except Exception:
        return None
    shared = common_prefix_length(sequences)
    if shared < min_prefix or any(len(s) <= shared for s in sequences):
        return None
    if image_token not in sequences[0][:shared] or any(image_token in s[shared:] for s in sequences):
        return None
    return shared


def decode_chunks(indices: Sequence[int], lengths: Sequence[int], batch_size: int,
                  kv_token_budget: int) -> List[List[int]]:
    """Split one generation group into decode batches: at most ``batch_size`` rows and at most
    ``kv_token_budget`` cached tokens (rows x longest prompt), in order."""
    chunks: List[List[int]] = []
    pending: List[int] = []
    width = 0
    for index in indices:
        length = lengths[index]
        if pending and (len(pending) >= batch_size
                        or max(width, length) * (len(pending) + 1) > kv_token_budget):
            chunks.append(pending)
            pending, width = [], 0
        pending.append(index)
        width = max(width, length)
    if pending:
        chunks.append(pending)
    return chunks


def rows_by_length(lengths: Sequence[int]) -> Dict[int, List[int]]:
    """Row positions grouped by prompt length (each group is prefilled without padding)."""
    groups: Dict[int, List[int]] = defaultdict(list)
    for row, length in enumerate(lengths):
        groups[length].append(row)
    return dict(groups)


def generation_groups(parameters: Sequence[Dict[str, Any]], eos: int) -> Dict[tuple, List[int]]:
    """Passes grouped as the runtime groups them: by output limit and stop tokens."""
    groups: Dict[tuple, List[int]] = defaultdict(list)
    for index, params in enumerate(parameters):
        if params.get("temperature", 0) != 0:
            raise ValueError("Clairic extraction uses deterministic decoding")
        groups[(int(params.get("max_new_tokens", 256)),
                tuple(params.get("stop_token_ids", [eos])))].append(index)
    return dict(groups)


# ---------------------------------------------------------------------------
# The reuse path (GPU)
# ---------------------------------------------------------------------------

class PrefixReuse:
    """Wraps one runtime engine's ``_generate``. Runs on the engine's single worker thread."""

    def __init__(self, engine: Any, original: Callable[..., Any], media_identity: Callable[[Any], tuple],
                 min_prefix: int = DEFAULT_MIN_PREFIX, kv_token_budget: int = DEFAULT_KV_TOKEN_BUDGET):
        self.engine = engine
        self.original = original
        self.media_identity = media_identity
        self.min_prefix = min_prefix
        self.kv_token_budget = kv_token_budget
        self.calls_reused = 0
        self.calls_passed_through = 0
        self.fallbacks = 0
        self.prefill_tokens_saved = 0

    def stats(self) -> Dict[str, int]:
        return {"enabled": True, "calls_reused": self.calls_reused,
                "calls_passed_through": self.calls_passed_through, "fallbacks": self.fallbacks,
                "prefill_tokens_saved": self.prefill_tokens_saved}

    def generate(self, **kwargs: Any) -> Any:
        shared = shared_media_prefix(kwargs, self.engine.image_token, self.media_identity, self.min_prefix)
        if shared is None:
            self.calls_passed_through += 1
            return self.original(**kwargs)
        cancelled = kwargs.get("_cancelled")
        try:
            result = self._generate_shared(shared, **kwargs)
        except Exception as error:
            if cancelled is not None and cancelled.is_set():
                raise
            # Never the error's text: it can quote the request.
            self.fallbacks += 1
            logger.warning("clairic_prefix_reuse_fallback error_type=%s", type(error).__name__)
            return self.original(**kwargs)
        self.calls_reused += 1
        self.prefill_tokens_saved += (len(kwargs["input_ids"]) - 1) * shared
        return result

    def _generate_shared(self, shared: int, *, input_ids: List[List[int]], image_data: List[Any],
                         sampling_params: Any, rid: Any = None, token_ids_logprob: Optional[List[int]] = None,
                         _cancelled: Any = None, **_ignored: Any) -> List[Dict[str, Any]]:
        import copy
        from contextlib import nullcontext

        import torch
        from transformers.cache_utils import DynamicCache, LinearAttentionCacheLayerMixin
        from xgrammar.contrib.hf import LogitsProcessor

        from clairic_runtime import native

        engine = self.engine
        backbone, device = engine.backbone, engine.device
        model = backbone.model
        config = model.language_model.config

        def check_cancelled() -> None:
            if _cancelled is not None and _cancelled.is_set():
                raise RuntimeError("Inference cancelled")

        def expand(cache: Any, rows: int) -> Any:
            out = DynamicCache(config=config)
            for idx, layer in enumerate(cache.layers):
                target = out.layers[idx]
                if isinstance(layer, LinearAttentionCacheLayerMixin):
                    target.conv_states = layer.conv_states.expand(rows, *layer.conv_states.shape[1:]).clone()
                    target.recurrent_states = layer.recurrent_states.expand(
                        rows, *layer.recurrent_states.shape[1:]).clone()
                    target.is_conv_states_initialized = target.is_recurrent_states_initialized = True
                    target.has_previous_state = True
                    target.dtype, target.device = target.conv_states.dtype, target.conv_states.device
                    target.max_batch_size, target.conv_kernel_size = rows, target.conv_states.shape[-1]
                else:
                    target.lazy_initialization(layer.keys, layer.values)
                    target.keys = layer.keys.expand(rows, *layer.keys.shape[1:]).contiguous()
                    target.values = layer.values.expand(rows, *layer.values.shape[1:]).contiguous()
            return out

        with torch.inference_mode():
            check_cancelled()
            size = len(input_ids)
            parameters = [sampling_params] * size if isinstance(sampling_params, dict) else list(sampling_params)
            ids = list(rid) if isinstance(rid, list) else [rid] * size

            # 1. The shared prefix, once, with the positions a full prefill of pass 0 would use.
            first = input_ids[0]
            inputs = engine._inputs([first[:shared]], [image_data[0]])
            full = torch.tensor([first], dtype=torch.long, device=device)
            vision, delta = model.get_rope_index(
                full, mm_token_type_ids=(full == engine.image_token).long(),
                image_grid_thw=inputs["image_grid_thw"], attention_mask=torch.ones_like(full))
            vision = vision.to(device)
            if not bool((vision[:, 0, shared] == vision[0, 0, shared]).all()):
                raise RuntimeError("The pass after the shared prefix does not start with text")
            next_mrope = int(vision[0, 0, shared])
            rope_delta = int(delta.reshape(-1)[0])
            text = torch.arange(full.shape[1], device=device)[None, None, :]
            positions = torch.cat((text, vision), 0)
            prefix = DynamicCache(config=config)
            model(**inputs, position_ids=positions[:, :, :shared], past_key_values=prefix,
                  use_cache=True, return_dict=True)
            del inputs, full, vision, text, positions

            def suffix_positions(rows: int, length: int) -> Any:
                text_positions = torch.arange(shared, shared + length, device=device)
                mrope = text_positions - shared + next_mrope
                return torch.stack((text_positions, mrope, mrope, mrope))[:, None, :].expand(4, rows, length)

            pad = engine.tokenizer.pad_token_id
            if pad is None:
                pad = engine.eos
            lengths_all = [len(s) for s in input_ids]
            results: List[Optional[Dict[str, Any]]] = [None] * size
            for (maximum, stop_ids), indices in generation_groups(parameters, engine.eos).items():
                for chunk in decode_chunks(indices, lengths_all, engine.batch_size, self.kv_token_budget):
                    check_cancelled()
                    batch = len(chunk)
                    lengths = [lengths_all[i] for i in chunk]
                    width = max(lengths)

                    # 2. Each equal-length group continues from a copy of the prefix (no padding).
                    continued = []
                    for length, rows in rows_by_length(lengths).items():
                        cache = expand(prefix, len(rows))
                        todo = length - 1 - shared
                        if todo > 0:
                            tokens = torch.tensor([input_ids[chunk[r]][shared:length - 1] for r in rows],
                                                  dtype=torch.long, device=device)
                            model(input_ids=tokens, position_ids=suffix_positions(len(rows), todo),
                                  past_key_values=cache, use_cache=True, return_dict=True)
                        continued.append((rows, length, cache))

                    # 3. Right-aligned into the engine's decode cache; 4. the runtime's generate.
                    padded = torch.tensor([[pad] * (width - len(input_ids[i])) + input_ids[i] for i in chunk],
                                          dtype=torch.long, device=device)
                    mask = torch.tensor([[0] * (width - n) + [1] * n for n in lengths],
                                        dtype=torch.long, device=device)
                    scores = native._ConstrainedScores(
                        LogitsProcessor([engine._grammar(parameters[i]) for i in chunk]),
                        token_ids_logprob or [], batch)
                    generation = copy.deepcopy(backbone.generation_config)
                    generation.do_sample, generation.num_beams = False, 1
                    generation.temperature, generation.top_p, generation.top_k = None, None, None
                    generation.max_new_tokens, generation.use_cache = maximum, True
                    generation.eos_token_id = list(stop_ids)
                    generation.pad_token_id = engine.tokenizer.pad_token_id or engine.eos
                    scope = (engine._decoder_graphs.request(batch)
                             if engine._decoder_graphs is not None else nullcontext(None))
                    with scope as native_cache:
                        if native_cache is None:
                            native_cache = DynamicCache(config=config)
                        for idx, layer in enumerate(native_cache.layers):
                            if isinstance(layer, LinearAttentionCacheLayerMixin):
                                source = prefix.layers[idx]
                                if not layer.is_conv_states_initialized:
                                    layer.conv_states = torch.empty(
                                        (batch, *source.conv_states.shape[1:]),
                                        dtype=source.conv_states.dtype, device=device)
                                    layer.recurrent_states = torch.empty(
                                        (batch, *source.recurrent_states.shape[1:]),
                                        dtype=torch.float32, device=device)
                                    layer.is_conv_states_initialized = layer.is_recurrent_states_initialized = True
                                    layer.dtype, layer.device = layer.conv_states.dtype, layer.conv_states.device
                                    layer.max_batch_size = batch
                                    layer.conv_kernel_size = layer.conv_states.shape[-1]
                                for rows, _, cache in continued:
                                    where = torch.tensor(rows, device=device)
                                    # In place: the decoder graphs own this storage.
                                    layer.conv_states.index_copy_(0, where, cache.layers[idx].conv_states)
                                    layer.recurrent_states.index_copy_(0, where, cache.layers[idx].recurrent_states)
                                layer.has_previous_state = True
                            else:
                                reference = prefix.layers[idx].keys
                                keys = torch.zeros((batch, reference.shape[1], width - 1, reference.shape[3]),
                                                   dtype=reference.dtype, device=device)
                                values = torch.zeros_like(keys)
                                for rows, length, cache in continued:
                                    source = cache.layers[idx]
                                    for j, row in enumerate(rows):
                                        keys[row, :, width - length:] = source.keys[j]
                                        values[row, :, width - length:] = source.values[j]
                                layer.lazy_initialization(keys, values)
                                layer.keys, layer.values = keys, values
                        del continued
                        model.rope_deltas = torch.full((batch, 1), rope_delta, dtype=torch.long, device=device)
                        try:
                            generated = backbone.generate(
                                input_ids=padded, attention_mask=mask, past_key_values=native_cache,
                                generation_config=generation, logits_processor=[scores],
                                stopping_criteria=[native._CancellationCriteria(_cancelled)]
                                if _cancelled is not None else [])
                        finally:
                            model.rope_deltas = None
                    check_cancelled()
                    scores.finalize()
                    continuations = generated[:, width:].cpu().tolist()
                    for offset, (index, continuation) in enumerate(zip(chunk, continuations)):
                        stop = next((i for i, token in enumerate(continuation) if token in stop_ids), None)
                        output = continuation[: stop + 1] if stop is not None else continuation
                        logprobs = scores.chosen[offset][: len(output)]
                        if [item[1] for item in logprobs] != output:
                            raise RuntimeError("Generated tokens differ from constrained confidence scores")
                        text_ids = output[:-1] if stop is not None else output
                        results[index] = {
                            "output_ids": output,
                            "text": engine.tokenizer.decode(text_ids, skip_special_tokens=False,
                                                            clean_up_tokenization_spaces=False),
                            "meta_info": {
                                "id": ids[index],
                                "completion_tokens": len(output),
                                "finish_reason": {"type": "stop", "matched": output[-1]}
                                if stop is not None else {"type": "length"},
                                "output_token_logprobs": logprobs,
                                "output_token_ids_logprobs": [scores.first[offset]],
                            },
                        }
            del prefix
            if any(result is None for result in results):
                raise RuntimeError("A pass was left without a result")
            return results  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------

def install(model: Any, *, min_prefix: int = DEFAULT_MIN_PREFIX,
            kv_token_budget: int = DEFAULT_KV_TOKEN_BUDGET) -> Optional[PrefixReuse]:
    """Wrap the loaded runtime's engine. Returns None (and changes nothing) when anything this
    path relies on is missing, e.g. after a runtime or transformers update."""
    try:
        engine = model.runtime.engine
        from transformers.cache_utils import DynamicCache, LinearAttentionCacheLayerMixin  # noqa: F401

        from clairic_runtime import native
        from clairic_runtime.media import _media_identity
        missing = [name for name in REQUIRED_ENGINE_ATTRIBUTES if not hasattr(engine, name)]
        missing += [f"native.{name}" for name in ("_ConstrainedScores", "_CancellationCriteria")
                    if not hasattr(native, name)]
        model_part = getattr(getattr(engine, "backbone", None), "model", None)
        missing += [f"backbone.model.{name}" for name in ("get_rope_index", "language_model", "rope_deltas")
                    if not hasattr(model_part, name)]
    except Exception as error:
        logger.warning("clairic_prefix_reuse_unavailable error_type=%s", type(error).__name__)
        return None
    if missing:
        logger.warning("clairic_prefix_reuse_unavailable missing=%s", ",".join(missing))
        return None
    reuse = PrefixReuse(engine, engine._generate, _media_identity, min_prefix, kv_token_budget)
    engine._generate = reuse.generate
    logger.info("clairic_prefix_reuse_installed min_prefix=%d kv_token_budget=%d", min_prefix, kv_token_budget)
    return reuse
