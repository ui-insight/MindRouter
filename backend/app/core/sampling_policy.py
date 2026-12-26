############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# core/sampling_policy.py: per-model sampling floor and token cap
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Per-model sampling at the gateway: defaults, a temperature floor, a max_tokens cap.

Guard rails. Several RL-trained models (GLM-5.3-Flash, MiMo-V2.6) degenerate
under greedy decoding — at ``temperature: 0`` they loop inside a think block
or a tool call until ``max_tokens``. Their vendors publish ``temperature 1.0 /
top_p 0.95``. A benchmark harness sending ``temperature: 0`` and
``max_tokens: 65536`` produced hundreds of 65k-token empty responses on
GLM-5.3-Flash in one night (2026-09-30), each holding four B300s for
minutes. The client's request is clamped here, at the gateway, after routing
and before translation, so every dialect is covered.

Defaults. A request that omits ``temperature`` or ``top_p`` used to reach the
backend without them, so the model server's own default applied (vLLM's
``--override-generation-config`` or the checkpoint's generation_config.json).
The gateway could not see that value, so the Responses API echoed OpenAI's
documented 1.0 / 1.0 even when, for example, Kimi K3.1 Pro ran at top_p
0.95. A ``temperature`` / ``top_p`` default set here is sent explicitly, so
what runs is decided at the gateway, survives a backend relaunch with other
flags, is published on ``/v1/models`` and is what the Responses API reports.

Config: ``app_config`` key ``sampling.policies`` — a JSON object mapping a
catalog model name (or ``"*"`` for every model) to
``{"temperature": <0..2>, "top_p": <(0,1]>, "min_temperature": <0..2>,
"max_tokens": <int>=1>}``; every field may be omitted. Exact model name wins
over ``"*"`` (the entries are not merged). Admin → Settings edits it.

No database or settings imports: pure functions, unit-tested in isolation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

CONFIG_KEY = "sampling.policies"
WILDCARD = "*"
_KEYS = ("temperature", "top_p", "min_temperature", "max_tokens")


@dataclass(frozen=True)
class SamplingPolicy:
    min_temperature: float | None = None
    max_tokens: int | None = None
    # Defaults for a request that omits the field (sent explicitly).
    temperature: float | None = None
    top_p: float | None = None

    @property
    def is_empty(self) -> bool:
        return all(getattr(self, k) is None for k in _KEYS)

    def to_config(self) -> dict[str, Any]:
        """The set fields, in the config's JSON shape."""
        return {k: getattr(self, k) for k in _KEYS if getattr(self, k) is not None}

    def describe(self) -> dict[str, Any]:
        """Public shape for ``/v1/models``; None = the model server decides."""
        return {
            "default_temperature": self.temperature,
            "default_top_p": self.top_p,
            "min_temperature": self.min_temperature,
            "max_tokens": self.max_tokens,
        }


def _is_number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float))


def validate_policies(raw: Any) -> tuple[dict[str, SamplingPolicy], list[str]]:
    """Parse the config value; return (valid policies, human-readable errors).

    ``raw`` may be the decoded JSON object or its string form. Invalid entries
    are reported and skipped so one bad line never disables the others.
    """
    errors: list[str] = []
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}, errors
        try:
            raw = json.loads(raw)
        except ValueError as exc:
            return {}, [f"not valid JSON: {exc}"]
    if raw is None:
        return {}, errors
    if not isinstance(raw, dict):
        return {}, ["must be a JSON object keyed by model name"]
    policies: dict[str, SamplingPolicy] = {}
    for name, spec in raw.items():
        if not isinstance(name, str) or not name.strip():
            errors.append("model names must be non-empty strings")
            continue
        if not isinstance(spec, dict):
            errors.append(f"{name}: policy must be an object")
            continue
        unknown = set(spec) - set(_KEYS)
        if unknown:
            errors.append(f"{name}: unknown keys {sorted(unknown)}")
            continue
        min_t = spec.get("min_temperature")
        cap = spec.get("max_tokens")
        temp = spec.get("temperature")
        top_p = spec.get("top_p")
        if min_t is not None and (not _is_number(min_t) or not 0 <= min_t <= 2):
            errors.append(f"{name}: min_temperature must be a number between 0 and 2")
            continue
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
            errors.append(f"{name}: max_tokens must be an integer >= 1")
            continue
        if temp is not None and (not _is_number(temp) or not 0 <= temp <= 2):
            errors.append(f"{name}: temperature must be a number between 0 and 2")
            continue
        if top_p is not None and (not _is_number(top_p) or not 0 < top_p <= 1):
            errors.append(f"{name}: top_p must be a number above 0 and at most 1")
            continue
        if temp is not None and min_t is not None and temp < min_t:
            # The floor would silently raise its own default.
            errors.append(f"{name}: temperature must not be below min_temperature")
            continue
        policy = SamplingPolicy(
            min_temperature=float(min_t) if min_t is not None else None,
            max_tokens=cap,
            temperature=float(temp) if temp is not None else None,
            top_p=float(top_p) if top_p is not None else None,
        )
        if policy.is_empty:
            errors.append(f"{name}: policy sets nothing")
            continue
        policies[name.strip()] = policy
    return policies, errors


def parse_policies(raw: Any) -> dict[str, SamplingPolicy]:
    """Lenient form of :func:`validate_policies` for the request path."""
    return validate_policies(raw)[0]


def policy_for(policies: dict[str, SamplingPolicy], model_name: str | None) -> SamplingPolicy | None:
    """Exact name, then case-insensitive name, then the ``"*"`` wildcard."""
    if not policies or not model_name:
        return policies.get(WILDCARD) if policies else None
    if model_name in policies:
        return policies[model_name]
    lowered = model_name.lower()
    for name, policy in policies.items():
        if name != WILDCARD and name.lower() == lowered:
            return policy
    return policies.get(WILDCARD)


def fill_defaults(request: Any, policy: SamplingPolicy | None) -> dict[str, Any]:
    """Set ``temperature`` / ``top_p`` the client did not send, in place.

    Returns ``{field: value}`` for every default filled. A value the client
    sent, including 0, is never replaced here. Call before :func:`apply_policy`.
    """
    filled: dict[str, Any] = {}
    if policy is None:
        return filled
    for name in ("temperature", "top_p"):
        default = getattr(policy, name)
        if default is not None and hasattr(request, name) and getattr(request, name) is None:
            setattr(request, name, default)
            filled[name] = default
    return filled


def effective_sampling(
    policy: SamplingPolicy | None, temperature: float | None, top_p: float | None
) -> tuple[float | None, float | None]:
    """The temperature and top_p a request will run at, as far as the gateway
    decides them: the client's value or the policy default, then the floor.
    None means the model server's own default (not known to the gateway)."""
    if policy is None:
        return temperature, top_p
    if temperature is None:
        temperature = policy.temperature
    if top_p is None:
        top_p = policy.top_p
    if temperature is not None and policy.min_temperature is not None and temperature < policy.min_temperature:
        temperature = policy.min_temperature
    return temperature, top_p


def apply_policy(request: Any, policy: SamplingPolicy | None) -> dict[str, tuple[Any, Any]]:
    """Clamp ``request.temperature`` / ``request.max_tokens`` in place.

    Returns ``{field: (before, after)}`` for every value that changed.
    A temperature still unset here (the client sent none and the policy has
    no default) is left alone, so the backend's own default applies; a
    missing ``max_tokens`` IS capped, because "no limit" is exactly how a
    looping generation runs to the end of the context.
    """
    changes: dict[str, tuple[Any, Any]] = {}
    if policy is None:
        return changes
    if policy.min_temperature is not None and hasattr(request, "temperature"):
        current = request.temperature
        if current is not None and current < policy.min_temperature:
            request.temperature = policy.min_temperature
            changes["temperature"] = (current, policy.min_temperature)
    if policy.max_tokens is not None and hasattr(request, "max_tokens"):
        current = request.max_tokens
        if current is None or current > policy.max_tokens:
            request.max_tokens = policy.max_tokens
            changes["max_tokens"] = (current, policy.max_tokens)
    return changes
