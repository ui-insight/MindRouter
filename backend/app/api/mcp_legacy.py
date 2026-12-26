############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# mcp_legacy.py: 410 Gone for the removed MCP HTTP+SSE transport
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""410 Gone answers for the removed MCP HTTP+SSE transport.

``GET /mcp/sse`` and ``POST /mcp/messages/`` belonged to the HTTP+SSE
transport (MCP spec 2024-11-05), which kept each session in one process's
memory and so needed a separate single-worker service. It was removed in
2.9.122. Its paths answer 410 Gone with directions, so a client nobody
reconfigured gets a message that says what to change instead of a bare 404.

This module deliberately does not import the MCP SDK (``mcp_server`` does,
at import time). The routes are registered whether or not MCP is enabled,
so if they depended on the SDK, a broken SDK install or an incompatible SDK
release would stop the whole app from starting, and turning MCP off with
``MCP_STREAMABLE_ENABLED=false`` would not bring it back.
"""

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from backend.app.logging_config import get_logger
from backend.app.settings import get_settings

logger = get_logger(__name__)

LEGACY_SSE_REMOVED_IN = "2.9.122"

_REMOVED = (
    "The legacy MCP HTTP+SSE transport (GET /mcp/sse and POST /mcp/messages/) "
    f"was removed from MindRouter in version {LEGACY_SSE_REMOVED_IN}."
)


def _public_mcp_url() -> str:
    """The address clients should use instead: APP_BASE_URL + /mcp when set."""
    settings = get_settings()
    base = (settings.app_base_url or "").rstrip("/")
    placeholder = type(settings).model_fields["app_base_url"].default.rstrip("/")
    if not base or base == placeholder:
        return "/mcp"
    return f"{base}/mcp"


def legacy_sse_gone_body() -> dict:
    """The 410 body for the removed transport's paths."""
    if not get_settings().mcp_streamable_enabled:
        # POST /mcp is not registered either, so directions to it would only
        # lead to a 404 that looks like a mistake in the client's new config.
        return {
            "error": {
                "message": (
                    f"{_REMOVED} MCP is turned off on this MindRouter "
                    "deployment, so it has no MCP endpoint at the moment. "
                    "Ask the administrators of this MindRouter deployment."
                ),
                "type": "gone",
                "code": "mcp_sse_transport_removed",
            },
            "mcp_endpoint": None,
            "transport": None,
        }
    url = _public_mcp_url()
    return {
        "error": {
            "message": (
                f"{_REMOVED} Use the MCP Streamable HTTP transport at {url} "
                'instead. In your MCP client configuration, change "type": '
                '"sse" to "type": "http" and the URL from .../mcp/sse to '
                ".../mcp, and keep the same 'Authorization: Bearer <your "
                "MindRouter API key>' header. If you use the MindRouter extension "
                "for Claude Desktop, install the updated extension from the MCP "
                "section of the MindRouter documentation."
            ),
            "type": "gone",
            "code": "mcp_sse_transport_removed",
        },
        "mcp_endpoint": url,
        "transport": "streamable-http",
    }


async def _caller_user_id(request: Request):
    """The caller's user id when the request carries a valid key, else None.

    Only for the log line. Any failure (no key, a bad key, the database, or
    the MCP SDK failing to import) gives None, and the answer is the same 410.
    """
    try:
        from backend.app.api.mcp_server import _extract_api_key, _resolve_auth

        api_key = _extract_api_key(request)
        if not api_key:
            return None
        auth, _ = await _resolve_auth(api_key)
        return auth["user_id"] if auth else None
    except Exception:
        return None


async def _legacy_sse_gone(request: Request) -> JSONResponse:
    """Answer any request to the removed transport's paths with 410 Gone."""
    # Name the caller, so operators can reach anyone still configured for the
    # old transport. The key itself is never logged.
    logger.info(
        "mcp_legacy_sse_gone",
        path=request.url.path,
        method=request.method,
        user_id=await _caller_user_id(request),
    )
    return JSONResponse(
        legacy_sse_gone_body(),
        status_code=410,
        headers={"Cache-Control": "no-store"},
    )


def legacy_sse_gone_routes() -> list[Route]:
    """Routes for the removed transport's paths, all answering 410 Gone.

    Registered whether or not MCP_STREAMABLE_ENABLED is on, so an old client
    always learns what happened. None of these paths overlaps ``/mcp`` itself.
    """
    methods = ["GET", "POST", "DELETE"]
    return [
        Route("/mcp/sse", endpoint=_legacy_sse_gone, methods=methods),
        Route("/mcp/messages", endpoint=_legacy_sse_gone, methods=methods),
        Route("/mcp/messages/{rest:path}", endpoint=_legacy_sse_gone, methods=methods),
    ]
