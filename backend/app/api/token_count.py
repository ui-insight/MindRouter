############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# token_count.py: Count the tokens of a request without answering it
#
############################################################

"""Count the input tokens of a chat request without answering it."""

from typing import Any, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.canonical_schemas import CanonicalChatRequest
from backend.app.db import crud
from backend.app.db.models import ApiKey, BackendEngine, User
from backend.app.services.inference import (
    InferenceService,
    apply_reasoning_history_policy,
    apply_reasoning_policy,
    count_request_text_chars,
    prefilter_reasoning_history,
)
from backend.app.settings import get_settings


async def count_request_tokens(
    canonical: CanonicalChatRequest,
    registry: Any,
    db: AsyncSession,
    user: User,
    api_key: ApiKey,
) -> Tuple[int, Optional[int], bool]:
    """Returns the count, the model's context length if it is known, and
    whether the count is an estimate. ``canonical.model`` must be the model's
    own name, not an alias.

    Counting can cost a call to the model server, so the RPM limits apply and a
    very long input is refused. It uses nothing of the token budget.
    """
    model = canonical.model
    service = InferenceService(db)
    await service._check_quota(user, api_key, model=model)

    # Reasoning that can't be forwarded to this model doesn't count toward
    # the size gate (it is never sent).
    await prefilter_reasoning_history(canonical)
    settings = get_settings()
    if count_request_text_chars(canonical) > settings.tokenize_max_input_chars:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Input too large to tokenize",
        )

    backends = await registry.get_backends_with_model(model)
    if not backends:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No healthy backends available for this model",
        )
    # Only vLLM can count. For Ollama it is an estimate.
    backend = next((b for b in backends if b.engine == BackendEngine.VLLM), backends[0])

    models = await crud.get_models_for_backend(db, backend.id)
    target = next((m for m in models if (m.name or "").casefold() == model.casefold()), None)

    # Count what would be sent: earlier reasoning is kept or dropped per model,
    # and the chat template can depend on whether thinking is on.
    await apply_reasoning_history_policy(canonical, model, target)
    await apply_reasoning_policy(canonical, model, target, settings)

    # Give the database connection back: the model server can take seconds.
    await db.commit()
    count, is_estimate = await service._count_input_tokens(canonical, backend)
    return count, target.context_length if target else None, is_estimate
