############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# limit_errors.py: The 429 that says which limit was reached
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""The 429 for a limit that belongs to the caller: which one, and what it is.

A client can only react well if it knows which limit it reached. Backing off
one model helps when that model is full, and does nothing when the person's
aggregate limit is. So next to ``detail``, the sentence for people (and for
clients that already read it), the body carries ``rate_limit`` for programs:

    {"detail": "Rate limit exceeded: 20 requests per minute (current: 20). ...",
     "rate_limit": {
        "exceeded": "model",            # or "aggregate", or "token_budget"
        "model": "Org/Big-Model",       # the full model; null for the others
        "retry_after_seconds": 37,
        "limits": {"aggregate": {...}, "model": {...}}}}

``rate_limit`` sits at the top level of the body whatever the API style, so
one line of client code reads it everywhere.
"""

from typing import Any, Optional

from fastapi import HTTPException, status
from fastapi.responses import JSONResponse


class LimitExceeded(HTTPException):
    """429 with ``rate_limit`` in the body (see ``limit_exceeded_handler``)."""

    def __init__(self, detail: str, rate_limit: dict[str, Any], retry_after: Optional[int] = None):
        super().__init__(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=detail,
            headers={"Retry-After": str(retry_after)} if retry_after is not None else None,
        )
        self.rate_limit = rate_limit


async def limit_exceeded_handler(request: Any, exc: LimitExceeded) -> JSONResponse:
    """FastAPI's own handler would send ``detail`` alone."""
    return JSONResponse(
        {"detail": exc.detail, "rate_limit": exc.rate_limit}, status_code=exc.status_code, headers=exc.headers
    )
