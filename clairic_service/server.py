############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# clairic_service/server.py: HTTP server for Cloudflare's
# Clairic extraction model ("System One: Extract").
#
# Clairic (huggingface.co/Cloudflare/clairic, Apache-2.0)
# ships weights and a Python runtime, but no server. This
# wraps the runtime with what a shared GPU service needs: a
# bearer key, one request at a time with a bounded queue, a
# body-size limit, and a health probe that reports memory.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""System One: Extract server for Clairic.

One process holds one copy of the model on one GPU. Cloudflare's runtime
answers one request at a time (``max_concurrency`` must be 1; it raises
``ClairQueueFull`` for a second one) and parallelises the fields of that
request itself, so this server queues callers and admits them one by one.

Endpoints
---------
``POST /v1/extract``  System One: Extract request -> response (bearer key)
``GET  /health``      liveness for anyone; details and GPU memory with the key
``GET  /v1/models``   the served name (bearer key)

The request body is passed to the runtime unchanged; the runtime validates it
(``PredictRequest``: ``model``, ``state``, ``fields``, ``images``,
``documents``, ``reference_date``, ``options``; unknown keys are refused).

Nothing about a request is logged: not the state, not the fields, not an
exception's text (which can quote them). Failures log their type only.

The model is reached through ``MODEL_FACTORY`` so the unit tests can run the
whole server with no GPU and no torch.

With ``CLAIRIC_PREFIX_REUSE=1`` the passes of an image or PDF request prefill
the media they share once instead of once per pass (``prefix_reuse.py``);
text requests are unchanged. ``/health`` (with the key) reports its counters.
"""

# No `from __future__ import annotations` here: the route handlers are defined
# inside create_app() with fastapi imported locally, and FastAPI must see the
# real `Request` type (see clef_service/server.py for the 422 this caused).
import asyncio
import hmac
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger("clairic_service")

# Cloudflare's runtime limit (clairic_runtime/settings.py DEFAULT_MAX_LENGTH).
RUNTIME_MAX_LENGTH = 65_273
# Embedded images and PDFs: 4 MiB each, 8 MiB together, decoded. As base64
# that is about 10.7 MiB, plus up to ~65k tokens of state and the fields.
DEFAULT_MAX_BODY_BYTES = 13 * 1024 * 1024
# How long to wait for the runtime to finish draining a cancelled request
# before the next one is admitted (it refuses work while it drains).
QUEUE_FULL_RETRY_SECONDS = 30.0
QUEUE_FULL_RETRY_INTERVAL = 0.05


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int, minimum: int = 1, maximum: Optional[int] = None) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        raise SystemExit(f"invalid {name}={raw!r}: must be an integer") from None
    if value < minimum:
        raise SystemExit(f"invalid {name}={raw!r}: must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise SystemExit(f"invalid {name}={raw!r}: must be at most {maximum}")
    return value


def _env_fraction(name: str) -> Optional[float]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise SystemExit(f"invalid {name}={raw!r}: must be a number") from None
    if not 0.05 <= value <= 1.0:
        raise SystemExit(f"invalid {name}={raw!r}: must be between 0.05 and 1.0")
    return value


@dataclass
class ServiceConfig:
    model: str = "Cloudflare/clairic"    # HF repo id or a local snapshot directory
    revision: Optional[str] = None       # commit to load when ``model`` is a repo id
    served_name: str = "clairic"         # what /v1/models and the replies report
    device: str = "cuda"
    host: str = "127.0.0.1"
    port: int = 18011
    api_key: Optional[str] = None
    allow_no_auth: bool = False
    max_length: int = RUNTIME_MAX_LENGTH  # input tokens per request (the runtime refuses longer ones)
    max_queue: int = 32                   # requests waiting behind the one running; beyond this, 503
    # Longest a request waits for its turn before it is told the server is busy
    # (503). Keep it below the gateway's timeout, so queueing reads as "busy",
    # never as a timed-out (sick) server. 0 = wait as long as it takes.
    queue_timeout: float = 60.0
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    # Cap this process's share of the GPU (torch.cuda.set_per_process_memory_fraction).
    # Unset on a card of its own; set it when the card is shared.
    memory_fraction: Optional[float] = None
    # Prefill the image/PDF tokens a request's passes share once instead of once per
    # pass (prefix_reuse.py). Off unless CLAIRIC_PREFIX_REUSE=1.
    prefix_reuse: bool = False
    # Cached tokens (rows x longest prompt) one decode batch may hold on that path.
    prefix_kv_tokens: int = 262_144

    @classmethod
    def from_env(cls) -> "ServiceConfig":
        return cls(
            model=os.environ.get("CLAIRIC_MODEL", cls.model),
            revision=(os.environ.get("CLAIRIC_REVISION") or "").strip() or None,
            served_name=os.environ.get("CLAIRIC_SERVED_NAME", cls.served_name),
            device=os.environ.get("CLAIRIC_DEVICE", cls.device),
            host=os.environ.get("CLAIRIC_HOST", cls.host),
            port=_env_int("CLAIRIC_PORT", cls.port),
            api_key=(os.environ.get("CLAIRIC_API_KEY") or "").strip() or None,
            allow_no_auth=os.environ.get("CLAIRIC_ALLOW_NO_AUTH", "") == "1",
            max_length=_env_int("CLAIRIC_MAX_LENGTH", cls.max_length, 256, RUNTIME_MAX_LENGTH),
            max_queue=_env_int("CLAIRIC_MAX_QUEUE", cls.max_queue, 0),
            queue_timeout=float(_env_int("CLAIRIC_QUEUE_TIMEOUT", int(cls.queue_timeout), 0)),
            max_body_bytes=_env_int("CLAIRIC_MAX_BODY_BYTES", cls.max_body_bytes, 1024),
            memory_fraction=_env_fraction("CLAIRIC_MEMORY_FRACTION"),
            prefix_reuse=os.environ.get("CLAIRIC_PREFIX_REUSE", "") == "1",
            prefix_kv_tokens=_env_int("CLAIRIC_PREFIX_KV_TOKENS", cls.prefix_kv_tokens, 4096),
        )


# ---------------------------------------------------------------------------
# Errors the engine raises
# ---------------------------------------------------------------------------

class RequestRejected(ValueError):
    """A request the caller has to fix; becomes a 422 with this message."""


class Busy(RuntimeError):
    """No room in the queue; becomes a 503 with Retry-After."""


class ClientGone(Exception):
    """The caller disconnected before its answer was ready."""


def describe_validation_error(error: Any) -> str:
    """A pydantic ValidationError as ``loc: msg`` lines, WITHOUT the offending
    input (pydantic's own str() quotes it, which can be state text or a
    megabyte of base64)."""
    parts: List[str] = []
    try:
        for item in error.errors(include_url=False, include_input=False)[:10]:
            loc = ".".join(str(piece) for piece in item.get("loc", ()))
            parts.append(f"{loc}: {item.get('msg', 'invalid')}" if loc else str(item.get("msg", "invalid")))
    except Exception:
        return "invalid request"
    return "; ".join(parts) or "invalid request"


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

# MODEL_FACTORY(config) -> engine. An engine has:
#   async predict(body: dict) -> dict       the runtime's response dict;
#                                           raises RequestRejected (422) or Busy (503)
#   device: str
#   revision: Optional[str]
#   memory() -> dict                        GPU memory in GiB (may be empty)
# Unset, the real Clairic engine is built.
MODEL_FACTORY: Optional[Callable[[ServiceConfig], Any]] = None


async def retry_while_queue_full(call: Callable[[], Awaitable[Any]], is_queue_full: Callable[[BaseException], bool],
                                 deadline_seconds: float = QUEUE_FULL_RETRY_SECONDS,
                                 interval: float = QUEUE_FULL_RETRY_INTERVAL) -> Any:
    """Run ``call``; while the runtime says its single slot is still taken
    (it drains a cancelled request before admitting the next), wait briefly
    and try again. After ``deadline_seconds`` the caller gets Busy."""
    deadline = time.monotonic() + deadline_seconds
    while True:
        try:
            return await call()
        except Exception as error:
            if not is_queue_full(error):
                raise
            if time.monotonic() >= deadline:
                raise Busy() from None
            await asyncio.sleep(interval)


class ClairicEngine:
    """Cloudflare's release runtime (``clairic_model.py`` + ``clairic_runtime/``
    from the model repo)."""

    def __init__(self, config: ServiceConfig):
        import sys
        from pathlib import Path

        import torch
        from huggingface_hub import snapshot_download

        path = Path(config.model)
        if not path.is_dir():
            path = Path(snapshot_download(config.model, revision=config.revision))
        self.revision = path.name if len(path.name) == 40 else config.revision
        self._torch = torch
        self._cuda = str(config.device).startswith("cuda") and torch.cuda.is_available()
        if self._cuda and config.memory_fraction:
            torch.cuda.set_per_process_memory_fraction(config.memory_fraction)
        # The model's code ships with its weights; import it from the snapshot.
        sys.path.insert(0, str(path))
        import pydantic
        from clairic_model import _request, load_release_model
        from clairic_runtime.errors import ClairQueueFull, ClairRequestError

        self._validate = _request
        self._validation_error = pydantic.ValidationError
        self._request_error = ClairRequestError
        self._queue_full = ClairQueueFull
        self.model, self.processor = load_release_model(path, device=config.device, max_length=config.max_length)
        self.device = str(getattr(self.model, "device", config.device))
        self._prefix_requested = config.prefix_reuse
        self.prefix_reuse = None
        if config.prefix_reuse:
            from .prefix_reuse import install

            # None (and the runtime untouched) if the runtime lacks anything the path needs.
            self.prefix_reuse = install(self.model, kv_token_budget=config.prefix_kv_tokens)

    def prefix_reuse_stats(self) -> Dict[str, Any]:
        if self.prefix_reuse is None:
            return {"enabled": False, "requested": self._prefix_requested}
        return self.prefix_reuse.stats()

    async def predict(self, body: Dict[str, Any]) -> Dict[str, Any]:
        try:
            # Validated once (base64 and image checks are not cheap); a queue-full
            # retry then reuses the validated request.
            request = self._validate(body)
            return await retry_while_queue_full(lambda: self.model.predict_async(request),
                                                lambda error: isinstance(error, self._queue_full))
        except self._validation_error as error:
            raise RequestRejected(describe_validation_error(error)) from None
        except self._request_error as error:
            # The runtime's own message (field specs, lengths); it goes back to
            # the caller who sent the request, never to the log.
            raise RequestRejected(str(error)[:1000] or "invalid request") from None

    def memory(self) -> Dict[str, float]:
        if not self._cuda:
            return {}
        torch, gib = self._torch, float(1024 ** 3)
        free, total = torch.cuda.mem_get_info()
        return {"allocated_gib": round(torch.cuda.memory_allocated() / gib, 2),
                "reserved_gib": round(torch.cuda.memory_reserved() / gib, 2),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 2),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / gib, 2),
                "device_free_gib": round(free / gib, 2), "device_total_gib": round(total / gib, 2)}


# ---------------------------------------------------------------------------
# One request at a time, with a bounded queue
# ---------------------------------------------------------------------------

@dataclass
class Stats:
    requests: int = 0
    completed: int = 0
    rejected_busy: int = 0
    rejected_invalid: int = 0
    failed: int = 0
    cancelled: int = 0

    def as_dict(self) -> Dict[str, int]:
        return dict(self.__dict__)


class Gate:
    """Admits one request to the engine at a time; at most ``max_queue`` wait,
    each for at most ``queue_timeout`` seconds (0 = no limit)."""

    def __init__(self, max_queue: int, queue_timeout: float = 0.0):
        self.max_queue = max_queue
        self.queue_timeout = queue_timeout
        self.waiting = 0
        self.running = 0
        self._lock = asyncio.Lock()

    async def run(self, work: Callable[[], Awaitable[Any]]) -> Any:
        # Counted, not read off the lock: between a release and the next waiter
        # waking, the lock is free but that waiter still holds its place.
        if self.running + self.waiting > self.max_queue:
            raise Busy()
        self.waiting += 1
        try:
            if self.queue_timeout:
                await asyncio.wait_for(self._lock.acquire(), self.queue_timeout)
            else:
                await self._lock.acquire()
        except asyncio.TimeoutError:
            raise Busy() from None
        finally:
            self.waiting -= 1
        self.running += 1
        try:
            return await work()
        finally:
            self.running -= 1
            self._lock.release()


async def _read_body(request: Any, limit: int) -> Optional[bytes]:
    """The request body, or None once it passes ``limit`` (nothing beyond the
    limit is kept, whether or not the client declared a length)."""
    chunks: List[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


async def _unless_disconnected(request: Any, work: Any, poll_seconds: float = 0.25) -> Any:
    """Await ``work``; cancel it if the client disconnects first, so a request
    nobody is waiting for leaves the queue (or stops) instead of holding the GPU."""
    task = asyncio.ensure_future(work)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=poll_seconds)
            if done:
                return task.result()
            if await request.is_disconnected():
                raise ClientGone()
    finally:
        if not task.done():
            task.cancel()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def create_app(config: ServiceConfig):
    from fastapi import FastAPI, Header, HTTPException, Request
    from fastapi.responses import JSONResponse

    if not config.api_key and not config.allow_no_auth:
        raise SystemExit("CLAIRIC_API_KEY is not set. Set it, or CLAIRIC_ALLOW_NO_AUTH=1 to serve without a key.")

    state: Dict[str, Any] = {"engine": None}
    gate = Gate(config.max_queue, config.queue_timeout)
    stats = Stats()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        factory = MODEL_FACTORY or ClairicEngine
        started = time.monotonic()
        # Loading 56 GB and capturing CUDA graphs blocks; keep it off the event loop.
        state["engine"] = await loop.run_in_executor(None, factory, config)
        logger.info("clairic_ready model=%s device=%s load_seconds=%.1f", config.served_name,
                    getattr(state["engine"], "device", "?"), time.monotonic() - started)
        yield

    app = FastAPI(title="MindRouter Clairic service", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.gate, app.state.stats, app.state.service = gate, stats, state

    def authorized(authorization: Optional[str]) -> bool:
        if not config.api_key:
            return True
        if not authorization or not authorization.startswith("Bearer "):
            return False
        return hmac.compare_digest(authorization[len("Bearer "):].strip().encode(), config.api_key.encode())

    def require_key(authorization: Optional[str]) -> None:
        if not authorized(authorization):
            raise HTTPException(status_code=401, detail="missing or invalid bearer key")

    @app.get("/health")
    async def health(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        engine = state["engine"]
        status = "ok" if engine is not None else "loading"
        if not authorized(authorization):
            return {"status": status}      # liveness only without the key
        memory: Dict[str, Any] = {}
        if engine is not None and hasattr(engine, "memory"):
            try:
                memory = engine.memory()
            except Exception:
                memory = {}
        prefix_reuse: Dict[str, Any] = {"enabled": False, "requested": config.prefix_reuse}
        if engine is not None and hasattr(engine, "prefix_reuse_stats"):
            try:
                prefix_reuse = engine.prefix_reuse_stats()
            except Exception:
                pass
        return {"status": status, "model": config.served_name, "source": config.model,
                "revision": getattr(engine, "revision", None), "device": getattr(engine, "device", None),
                "max_length": config.max_length, "max_queue": config.max_queue,
                "running": gate.running, "waiting": gate.waiting, "memory": memory, "stats": stats.as_dict(),
                "prefix_reuse": prefix_reuse}

    @app.get("/v1/models")
    async def models(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        require_key(authorization)
        return {"models": [{"name": config.served_name, "revision": getattr(state["engine"], "revision", None),
                            "description": "Cloudflare Clairic extraction model (System One: Extract)"}]}

    @app.post("/v1/extract")
    async def extract(request: Request, authorization: Optional[str] = Header(default=None)):
        require_key(authorization)
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > config.max_body_bytes:
            raise HTTPException(status_code=413, detail="request body is too large")
        raw = await _read_body(request, config.max_body_bytes)
        if raw is None:
            raise HTTPException(status_code=413, detail="request body is too large")
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise HTTPException(status_code=422, detail="request body is not valid JSON") from None
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="request body must be a JSON object")
        engine = state["engine"]
        if engine is None:
            raise HTTPException(status_code=503, detail="model is loading", headers={"Retry-After": "10"})

        stats.requests += 1
        started = time.monotonic()
        try:
            answer = await _unless_disconnected(request, gate.run(lambda: engine.predict(body)))
        except ClientGone:
            stats.cancelled += 1
            raise HTTPException(status_code=499, detail="client closed request") from None
        except Busy:
            stats.rejected_busy += 1
            raise HTTPException(status_code=503, detail="server busy, try again shortly",
                                headers={"Retry-After": "1"}) from None
        except RequestRejected as error:
            stats.rejected_invalid += 1
            raise HTTPException(status_code=422, detail=str(error)) from None
        except Exception as error:
            # Never a made-up answer, and never the error's text (it can quote the request).
            stats.failed += 1
            logger.error("clairic_inference_failed error_type=%s", type(error).__name__)
            raise HTTPException(status_code=500, detail="inference failed") from None
        stats.completed += 1
        seconds = round(time.monotonic() - started, 4)
        usage = answer.get("usage") if isinstance(answer, dict) else None
        logger.info("clairic_request seconds=%.3f input_tokens=%s passes=%s", seconds,
                    (usage or {}).get("input_tokens"), (usage or {}).get("passes"))
        if not isinstance(answer, dict):
            stats.completed -= 1
            stats.failed += 1
            raise HTTPException(status_code=500, detail="inference failed")
        return JSONResponse({**answer, "metadata": {"seconds": seconds}})

    return app
