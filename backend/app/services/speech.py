############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# speech.py: speech requests (TTS and STT) through the
#     scheduler, for /v1/audio/* and the chat page
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""One speech request, from choosing a server to closing its row in the log.

Speech is handled like any other model: the request waits its turn in the
fair-share queue, the least busy healthy server that has the model takes it,
each server's ``max_concurrent`` holds across all app workers, another server
is tried when one fails, and the log shows the request while it waits, which
server answered and how long it took.

Servers are the registered backends of the engine. ``voice.tts_url`` /
``voice.stt_url`` is one more when no backend has that URL: it is used only
when no registered server can answer, and it is not scheduled or monitored.

The spoken text and the text of a recording are not stored, only their size.

Callers check the person's limits first (``voice_api._check_quota``).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.app.core import redis_client, server_keys
from backend.app.core.client_ip import get_client_ip
from backend.app.core.scheduler.queue import JobModality
from backend.app.core.scheduler.upstream_dispatch import (
    Claim,
    NoReplica,
    ReplicasBusy,
    ServerPlan,
    UpstreamDispatch,
    job_model,
    plan_servers,
    run_on_replicas,
)
from backend.app.core.telemetry.registry import get_registry, normalize_server_url
from backend.app.db import crud
from backend.app.db.models import BackendEngine, Modality
from backend.app.db.session import get_async_db_context
from backend.app.logging_config import get_logger

logger = get_logger(__name__)

# A server that does not accept a connection in this time is down.
CONNECT_TIMEOUT_SECONDS = 5.0
# The longest gap between two pieces of audio.
TTS_TIMEOUT_SECONDS = 30.0
RETRY_AFTER_SECONDS = 30
# How often a waiting request checks that its caller is still there.
LEFT_POLL_SECONDS = 0.25

_NO_ANSWER = (httpx.HTTPError, httpx.InvalidURL)


@dataclass(frozen=True)
class _Kind:
    name: str               # as in the settings: voice.<name>_url
    engine: BackendEngine
    modality: Modality
    job: JobModality
    max_wait: float         # seconds in the queue before the answer is 503
    default_cost: int       # tokens, when voice_api.<name>_quota_tokens is not set

    @property
    def label(self) -> str:
        return self.name.upper()


TTS = _Kind("tts", BackendEngine.TTS, Modality.TTS, JobModality.TTS, 30.0, 100)
STT = _Kind("stt", BackendEngine.STT, Modality.STT, JobModality.STT, 120.0, 200)


class UnknownModel(Exception):
    """No server of this kind has the model."""


class _ServerFailed(Exception):
    """One server's try failed. The text is for the log, ``detail`` for the
    caller. ``retry``: another server may do better. ``sick``: the server is at
    fault, so its circuit breaker counts it; None: it is if another server then
    answers the same request."""

    def __init__(self, message: str, detail: str, status_code: int = 502, *, retry: bool = False,
                 sick: Optional[bool] = False):
        super().__init__(message)
        self.detail, self.status_code, self.retry, self.sick = detail, status_code, retry, sick


def _bad_status(status: int, message: str, detail: str) -> _ServerFailed:
    # 401, 403, 404: this server refuses our key or lost its model. It is idle,
    # so without another try the scheduler would keep choosing it.
    out_of_step = status in (401, 403, 404)
    if status in (502, 504):
        sick = True
    else:
        sick = None if out_of_step or status >= 500 and status != 503 else False       # 503: busy
    # 504: the next server would time out too.
    return _ServerFailed(message, detail, retry=out_of_step or status >= 500 and status != 504, sick=sick)


def _headers(api_key: Optional[str]) -> dict:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


async def _report(report: Callable[[int], Awaitable[None]], backend_id: int) -> None:
    """Tell the circuit breaker how a request went; never fails the request."""
    try:
        await report(backend_id)
    except Exception:
        logger.warning("speech_circuit_report_failed", backend_id=backend_id)


async def _plan(db: Any, kind: _Kind, model: str, default: Optional[str] = None) -> tuple[ServerPlan, str]:
    """(the servers that can take a request for ``model``, the name they use
    for it). Raises UnknownModel, or an HTTP error when there is none.

    ``default``, the model an administrator configured, is asked for even when
    no server listed it: servers are asked for their models only at
    registration, on Refresh and at a restart, so a new one may be missing."""
    url = await crud.get_config_json(db, f"voice.{kind.name}_url", None)
    # One credential for all: backends have no column for it.
    api_key = await crud.get_config_json(db, f"voice.{kind.name}_api_key", None)
    rows = await crud.get_servers_with_models(db, kind.engine)
    if not rows and not url:
        raise HTTPException(status_code=500, detail=f"{kind.label} service URL not configured")

    wanted, name, servers = model.casefold(), model, []
    for _id, server_url, _status, models in rows:
        served = {m.casefold(): m for m in models}
        if wanted in served:
            name = served[wanted]
        if wanted in served or not served:      # a server that lists nothing is asked
            servers.append((server_url, api_key))
    if url and normalize_server_url(str(url)) not in {normalize_server_url(row[1] or "") for row in rows}:
        servers.append((str(url), api_key))
    if not servers and default and wanted == default.casefold():
        servers = [(row[1], api_key) for row in rows]
    if not servers:
        raise UnknownModel(model)

    plan = await plan_servers(servers, [row[:3] for row in rows], get_registry().is_backend_available)
    if not plan.usable:
        logger.warning("speech_unavailable", kind=kind.name, model=name, reason=plan.reason)
        raise HTTPException(
            status_code=503, detail=f"{kind.label} service is unavailable. Please retry shortly.",
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
        )
    return plan, name


class _Call:
    """The bookkeeping of one request: its row, its slot on a server, its cost."""

    def __init__(self, kind: _Kind, plan: ServerPlan, model: str, user: Any, api_key: Any, http_request: Any,
                 row: Any, cost: int, billed: bool):
        self.kind, self.plan, self.model, self.http_request = kind, plan, model, http_request
        self.working = False        # a server has it; until then it waits
        self.user, self.api_key, self.row_id, self.row_uuid = user, api_key, row.id, row.request_uuid
        self.cost, self.tokens = cost, cost if billed else 0
        self.dispatch: Optional[UpstreamDispatch] = None
        self.claim: Optional[Claim] = None

    @classmethod
    async def create(cls, db: Any, kind: _Kind, model: str, *, user: Any, api_key: Any, http_request: Request,
                     endpoint: str, size: dict, billed: bool, default: Optional[str] = None) -> "_Call":
        plan, model = await _plan(db, kind, model, default)
        cost = int(await crud.get_config_json(db, f"voice_api.{kind.name}_quota_tokens", kind.default_cost))
        row = await crud.create_request(
            db=db, user_id=user.id, api_key_id=api_key.id, endpoint=endpoint, model=model, modality=kind.modality,
            parameters=size,
            client_ip=get_client_ip(http_request),
            user_agent=http_request.headers.get("user-agent"),
        )
        call = cls(kind, plan, model, user, api_key, http_request, row, cost, billed)
        # Before dialing out: an open transaction would keep a pooled connection
        # for as long as the server takes.
        await db.commit()
        return call

    async def run(self, send: Callable[[str, Optional[str]], Awaitable[Any]], *, hold: bool = False) -> Any:
        """The result of ``send(url, api_key)`` on the first server that
        answers. ``hold``: the slot is kept, and ``finish`` gives it back.
        On failure the row is closed and an HTTP error raised.

        The web server does not stop a request whose caller has left, so that is
        checked here, or it would wait its turn and use a server for nobody (the
        chat page sends one request per sentence, and Stop drops them all). Once
        a server works on it, it runs to its end."""
        work = asyncio.ensure_future(self._run(send, hold))
        try:
            while not (await asyncio.wait({work}, timeout=LEFT_POLL_SECONDS))[0]:
                if not self.working and await self._caller_left() and not self.working:
                    work.cancel()
                    await asyncio.wait({work})
        except asyncio.CancelledError:
            work.cancel()
            await _finish_anyway(self._drop(work))
            raise
        if work.cancelled():
            raise HTTPException(status_code=499, detail="Client closed request")
        return work.result()

    async def _caller_left(self) -> bool:
        is_disconnected = getattr(self.http_request, "is_disconnected", None)
        try:
            return bool(is_disconnected is not None and await is_disconnected())
        except Exception:
            return False

    async def _drop(self, work: asyncio.Future) -> None:
        """This request was cancelled from outside: nobody will use the answer."""
        await asyncio.wait({work})
        if not work.cancelled() and work.exception() is None:
            await _close_quietly(work.result())
            await self.finish("cancelled")

    async def _run(self, send: Callable[[str, Optional[str]], Awaitable[Any]], hold: bool) -> Any:
        registry = get_registry()
        suspects: list[int] = []

        async def attempt(url: str, api_key: Optional[str], backend_id: Optional[int]) -> Any:
            try:
                result = await send(url.rstrip("/"), api_key)
            except _ServerFailed as e:
                self.working = False
                if backend_id is not None and e.sick:
                    await _report(registry.report_live_failure, backend_id)
                elif backend_id is not None and e.sick is None:
                    suspects.append(backend_id)
                raise
            if backend_id is not None:
                await _report(registry.report_live_success, backend_id)
            for suspect in suspects:
                await _report(registry.report_live_failure, suspect)
            return result

        try:
            if self.plan.scheduled:
                self.dispatch = UpstreamDispatch(
                    model=job_model(self.kind.name, self.model), modality=self.kind.job,
                    replicas=self.plan.scheduled, user=self.user, api_key_id=self.api_key.id,
                    request_uuid=self.row_uuid, estimated_tokens=self.cost, registry=registry,
                )
                result, self.claim = await run_on_replicas(
                    self.dispatch, lambda r: attempt(r.url, r.api_key, r.backend_id),
                    max_wait=self.kind.max_wait, failover=lambda e: isinstance(e, _ServerFailed) and e.retry,
                    tokens=lambda _result: self.cost,
                    on_claimed=lambda claim: self._started(claim.replica.backend_id), hold=hold,
                )
                return result
            direct = self.plan.direct
            await self._started(direct.monitor_id)
            return await attempt(direct.url, direct.api_key, direct.monitor_id)
        except _ServerFailed as e:
            logger.warning("speech_failed", kind=self.kind.name, model=self.model, error=str(e))
            await self._record(str(e), str(e.status_code))
            raise HTTPException(status_code=e.status_code, detail=e.detail) from None
        except (ReplicasBusy, NoReplica) as e:
            busy = isinstance(e, ReplicasBusy)
            logger.warning("speech_no_server", kind=self.kind.name, model=self.model, reason=str(e))
            await self._record(f"{self.kind.label} servers {'busy' if busy else 'unavailable'}: {e}", "503")
            raise HTTPException(
                status_code=503,
                detail=f"{self.kind.label} service is {'busy' if busy else 'unavailable'}. Please retry shortly.",
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
            ) from None
        except asyncio.CancelledError:
            # Nothing else closes a row that is still open.
            await _finish_anyway(self._record("the caller left before a server answered", "499"))
            raise
        except Exception as e:
            logger.exception("speech_crashed", kind=self.kind.name, error_type=type(e).__name__)
            await self._record(f"internal error: {type(e).__name__}", "500")
            raise HTTPException(status_code=500, detail=f"{self.kind.label} request failed") from None

    async def finish(self, error: Optional[str] = None) -> None:
        """The answer is delivered, or broke off with ``error``: give back a
        held slot, close the row, and charge the request if it went well."""
        if self.dispatch is not None and self.claim is not None:
            if error:
                await self.dispatch.failed(self.claim)
            else:
                await self.dispatch.succeeded(self.claim, self.cost)     # does nothing the second time
        await self._record(error, "502" if error else None)

    async def _started(self, backend_id: Optional[int]) -> None:
        self.working = True
        async with get_async_db_context() as db:
            await crud.update_request_started(db, self.row_id, backend_id=backend_id)

    async def _record(self, error: Optional[str], code: Optional[str]) -> None:
        """Close the row: completed and charged, or failed and free. Never
        fails a request: it has its answer, or its own error to report."""
        try:
            async with get_async_db_context() as db:
                if error:
                    await crud.update_request_failed(db, self.row_id, error, error_code=code)
                else:
                    await crud.update_request_completed(
                        db, self.row_id, prompt_tokens=self.tokens, completion_tokens=0, tokens_estimated=True)
                    if self.tokens:
                        await crud.update_quota_usage(db, self.user.id, self.tokens)
            if self.tokens and not error:
                await crud.incr_quota_redis(self.user.id, self.tokens)
                await redis_client.incr_cluster_tokens(self.tokens, 0, self.tokens)
        except Exception:
            logger.exception("speech_record_failed", request_id=self.row_id)


_closing: set = set()       # keeps the tasks below alive until they are done


async def _finish_anyway(work: Awaitable[None]) -> None:
    """Run ``work`` to its end even when this request is being cancelled."""
    task = asyncio.ensure_future(work)
    _closing.add(task)
    task.add_done_callback(_closing.discard)
    await asyncio.shield(task)


# -- text to speech -----------------------------------------------------------


class _Audio:
    """An open answer of a speech server, with its first piece already read."""

    def __init__(self, client: httpx.AsyncClient, resp: httpx.Response, pieces: AsyncIterator[bytes], first: bytes):
        self.client, self.resp, self.pieces, self.first = client, resp, pieces, first

    async def aclose(self) -> None:
        try:
            await self.resp.aclose()
        finally:
            await self.client.aclose()


async def _open_audio(url: str, api_key: Optional[str], payload: dict) -> _Audio:
    client = server_keys.client(timeout=httpx.Timeout(TTS_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS))
    resp = None
    try:
        resp = await client.send(
            client.build_request("POST", f"{url}/v1/audio/speech", json=payload, headers=_headers(api_key)),
            stream=True,
        )
        if resp.status_code != 200:
            # The body is not logged: it can quote the caller's text.
            raise _bad_status(resp.status_code, f"TTS upstream returned HTTP {resp.status_code}",
                              "TTS service returned an error")
        # Until the first piece arrives another server can still take over. (No
        # chunk size: with one, httpx holds audio back until it is reached.)
        pieces = resp.aiter_bytes()
        first = await anext(pieces, b"")
        return _Audio(client, resp, pieces, first)
    except BaseException as e:
        await _finish_anyway(_close_quietly(resp, client))
        if not isinstance(e, _NO_ANSWER):
            raise
        if isinstance(e, httpx.TimeoutException) and not isinstance(e, httpx.ConnectTimeout):
            raise _ServerFailed("TTS upstream timed out", "TTS service timed out", sick=True) from None
        raise _ServerFailed(f"TTS upstream unreachable: {e}", "TTS service is unavailable",
                            retry=True, sick=True) from None


async def _close_quietly(*things: Any) -> None:
    for thing in things:
        try:
            if thing is not None:
                await thing.aclose()
        except Exception:
            pass


class SpeechResponse(StreamingResponse):
    """The audio as it is made. However the response ends, also when it never
    starts, the server's slot is given back and the row is closed."""

    def __init__(self, call: _Call, audio: _Audio, media_type: str):
        self._call, self._audio, self._error = call, audio, None
        super().__init__(self._pieces(), media_type=media_type)

    async def _pieces(self) -> AsyncIterator[bytes]:
        try:
            if self._audio.first:
                yield self._audio.first
            async for piece in self._audio.pieces:
                yield piece
        except httpx.HTTPError as e:
            # The caller gets what there is; the log says that it is not all.
            self._error = f"TTS upstream broke off: {type(e).__name__}"
            logger.warning("tts_stream_interrupted", error=str(e))

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await _finish_anyway(self._finish())

    async def _finish(self) -> None:
        await _close_quietly(self._audio)
        # A caller who left early is charged: the server did the work.
        await self._call.finish(self._error)


async def speak(db: Any, *, payload: dict, billed: bool = True, **who: Any) -> SpeechResponse:
    """The audio for ``payload`` (an OpenAI speech request; ``model`` is the
    real name, not an alias). ``who``: user, api_key, http_request, endpoint."""
    call = await _Call.create(
        db, TTS, payload["model"], size={"input_chars": len(payload["input"])}, billed=billed, **who)
    payload = {**payload, "model": call.model}
    fmt = payload.get("response_format") or "mp3"
    audio = await call.run(lambda url, api_key: _open_audio(url, api_key, payload), hold=True)
    try:
        return SpeechResponse(call, audio, "audio/mpeg" if fmt == "mp3" else f"audio/{fmt}")
    except Exception:       # only the response gives the slot back
        await _close_quietly(audio)
        await call.finish("the response could not be built")
        raise


# -- speech to text -----------------------------------------------------------


def unknown_stt_model(model: str, default: str) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail=f"Unknown STT model '{model}'. Omit 'model' to use the configured default ('{default}'), "
               f"or pass an installed model name.",
    )


async def _post_recording(url: str, api_key: Optional[str], file: tuple, data: dict, timeout: float,
                          default: str) -> httpx.Response:
    try:
        async with server_keys.client(timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT_SECONDS)) as client:
            resp = await client.post(
                f"{url}/v1/audio/transcriptions", files={"file": file}, data=data, headers=_headers(api_key))
    except httpx.TimeoutException as e:
        if not isinstance(e, httpx.ConnectTimeout):
            raise _ServerFailed(f"STT timeout: {e}", "STT service timed out (model may be loading)",
                                sick=True) from None
        raise _ServerFailed(f"STT unavailable: {e}", "STT service unavailable: no connection",
                            retry=True, sick=True) from None
    except _NO_ANSWER as e:
        raise _ServerFailed(f"STT unavailable: {e}", f"STT service unavailable: {e}", retry=True, sick=True) from None
    if resp.status_code == 200:
        return resp
    logger.warning("stt_api_proxy_error", status=resp.status_code, body=resp.text[:500])
    # Audio that cannot be decoded is the CALLER's problem, not the server's.
    # Speaches reports it two ways, depending on its version: 415 with a
    # helpful message, or a bare 500.
    if resp.status_code == 415 or "decode audio" in (resp.text or "").lower():
        raise _ServerFailed(
            "STT rejected the audio: could not decode",
            "The audio could not be decoded. It may be empty, truncated, or in an unsupported format — if you "
            "were recording, try a longer capture.", 400)
    if resp.status_code == 404:
        raise _ServerFailed(f"STT service error: {resp.status_code}", unknown_stt_model(data["model"], default).detail, 400,
                            retry=True, sick=None)
    raise _bad_status(resp.status_code, f"STT service error: {resp.status_code}", "STT service error")


async def transcribe(db: Any, *, file: tuple, data: dict, default: str, timeout: float, billed: bool = True,
                     **who: Any) -> httpx.Response:
    """The server's answer for ``file`` (name, bytes, content type). ``data``:
    the other form fields (``model`` is the real name, not an alias);
    ``default``: the configured model, its real name too. ``who``: user,
    api_key, http_request, endpoint."""
    call = await _Call.create(
        db, STT, data["model"], size={"audio_bytes": len(file[1])}, billed=billed, default=default, **who)
    data = {**data, "model": call.model}
    resp = await call.run(lambda url, api_key: _post_recording(url, api_key, file, data, timeout, default))
    await _finish_anyway(call.finish())
    return resp
