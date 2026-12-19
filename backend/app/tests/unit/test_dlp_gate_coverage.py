"""Unit tests for inline-DLP gate coverage across inference handlers.

F-4ce508346b / F-56bbaec61c: the inline prompt DLP gate (block/redact) was
wired on /api/chat, /v1/chat/completions and /v1/completions but missing on
/api/generate, /api/embeddings and /v1/responses, so an operator with inline
Block/Redact active could route sensitive text through those dialects
unblocked. These are source-inspection guards (importing the handler modules
pulls the DB chain): each gated handler must call enforce_prompt_dlp before
it dispatches, matching its siblings.
"""

from pathlib import Path

_APP = Path(__file__).resolve().parents[2]


def _read(rel: str) -> str:
    return (_APP / rel).read_text()


def _gate_call_sites(src: str) -> list:
    """Endpoint strings passed to enforce_prompt_dlp, in source order."""
    import re
    return re.findall(r'enforce_prompt_dlp\([^)]*endpoint="([^"]+)"', src, re.DOTALL)


def test_ollama_generate_is_gated():
    src = _read("api/ollama_api.py")
    assert "/api/generate" in _gate_call_sites(src)


def test_ollama_embeddings_is_gated():
    src = _read("api/ollama_api.py")
    assert "/api/embeddings" in _gate_call_sites(src)


def test_responses_is_gated():
    src = _read("api/responses_api.py")
    assert "/v1/responses" in _gate_call_sites(src)


def test_existing_gates_still_present():
    """The three handlers that were already gated keep their gates."""
    ollama = _read("api/ollama_api.py")
    assert "/api/chat" in _gate_call_sites(ollama)
    openai = _read("api/v1_openai.py")
    sites = _gate_call_sites(openai)
    assert "/v1/chat/completions" in sites
    assert "/v1/completions" in sites


def test_generate_gate_runs_before_dispatch():
    """In /api/generate the gate precedes the stream/dispatch branch, so a
    block returns a clean 422 rather than a broken stream."""
    src = _read("api/ollama_api.py")
    i_handler = src.index("async def ollama_generate")
    i_gate = src.index('endpoint="/api/generate"', i_handler)
    i_dispatch = src.index("service.stream_ollama_generate", i_handler)
    assert i_gate < i_dispatch


def test_embeddings_gate_runs_before_dispatch():
    src = _read("api/ollama_api.py")
    i_handler = src.index("async def ollama_embeddings")
    i_gate = src.index('endpoint="/api/embeddings"', i_handler)
    i_dispatch = src.index("service.ollama_embedding", i_handler)
    assert i_gate < i_dispatch


def test_responses_gate_runs_before_stream_branch():
    src = _read("api/responses_api.py")
    i_handler = src.index("async def responses(")
    i_gate = src.index('endpoint="/v1/responses"', i_handler)
    i_stream = src.index("if ctx.stream:", i_handler)
    assert i_gate < i_stream