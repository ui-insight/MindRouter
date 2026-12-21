############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# video_worker_client.py: HTTP client for the async video worker.
#
# The worker is submit/poll/fetch/cancel (never one long POST), so the
# gateway runner talks to it in sub-second control-plane calls plus one
# larger artifact fetch. Nothing here touches _proxy_with_retry.
# See docs/video-generation-plan.md.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Async video worker HTTP client (submit / poll / fetch / cancel)."""

import hashlib
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol

import httpx

from backend.app.settings import get_settings


def _tls_verify() -> bool:
    """TLS verification for outbound calls to the internal video worker (F20/F56).

    Defaults to verifying certs. A worker behind a private CA / self-signed cert
    can opt out via ``internal_tls_verify`` until it is fronted by nginx TLS with
    a trusted chain. For plain-``http://`` workers this is a no-op."""
    return bool(getattr(get_settings(), "internal_tls_verify", True))


def _fetch_max_bytes() -> int:
    """Cumulative cap for a single streamed artifact download (F52).

    Overridable via ``video_worker_fetch_max_mb``; the default is deliberately
    generous (2 GiB) so no legitimate clip is truncated. A value <= 0 disables
    the cap."""
    mb = int(getattr(get_settings(), "video_worker_fetch_max_mb", 2048))
    return mb * 1024 * 1024 if mb > 0 else 0


class WorkerSubmitError(Exception):
    """Raised when a job cannot be submitted (connect error or 5xx at submit).

    ``retryable`` distinguishes transient submit failures (retry the shot) from
    a render that started and then failed (surface it, never retry)."""

    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class WorkerFetchError(Exception):
    """Raised when an artifact fetch cannot complete safely (e.g. the streamed
    download exceeds the size cap). Surfaced to the runner, which fails the job."""


@dataclass
class FetchResult:
    sha256: str
    size_bytes: int
    duration_ms: Optional[int] = None


class VideoWorkerClient(Protocol):
    """Contract the runner depends on (real impl below; fakes in tests)."""

    async def submit(self, base_url: str, payload: Dict[str, Any], api_key: Optional[str] = None) -> str: ...

    async def poll(self, base_url: str, worker_job_id: str, api_key: Optional[str] = None) -> Dict[str, Any]: ...

    async def fetch(self, base_url: str, worker_job_id: str, dest_path: str, api_key: Optional[str] = None) -> FetchResult: ...

    async def cancel(self, base_url: str, worker_job_id: str, api_key: Optional[str] = None) -> None: ...


class HttpVideoWorkerClient:
    """httpx-backed worker client. A fresh client is used per call (per the
    per-request-client pattern that fixed orphaned generations in v2.4.0).

    Outbound calls carry the ``X-Worker-Key`` shared secret when ``api_key`` is
    set (empty = no header, legacy/open), verify TLS per ``_tls_verify()``, and
    the artifact fetch is bounded by ``_fetch_max_bytes()``.

    A per-call ``api_key`` (the backend row's own key, migration 093) overrides
    the constructor default when non-empty, so one gateway can talk to several
    workers with different secrets. The constructor value remains the fallback
    for the legacy single-worker deployment."""

    def __init__(
        self,
        *,
        control_timeout: float = 60.0,
        fetch_timeout: float = 900.0,
        api_key: str = "",
    ):
        self._control_timeout = control_timeout
        self._fetch_timeout = fetch_timeout
        self._api_key = api_key or ""

    def _headers(self, api_key: Optional[str] = None) -> Dict[str, str]:
        key = api_key or self._api_key
        return {"X-Worker-Key": key} if key else {}

    async def submit(self, base_url: str, payload: Dict[str, Any], api_key: Optional[str] = None) -> str:
        url = f"{base_url.rstrip('/')}/v1/videos"
        try:
            async with httpx.AsyncClient(timeout=self._control_timeout, verify=_tls_verify()) as client:
                resp = await client.post(url, json=payload, headers=self._headers(api_key))
        except httpx.HTTPError as exc:
            raise WorkerSubmitError(f"submit connect error: {exc}", retryable=True) from exc
        if resp.status_code >= 500:
            raise WorkerSubmitError(f"submit 5xx: {resp.status_code}", retryable=True)
        if resp.status_code >= 400:
            raise WorkerSubmitError(f"submit rejected: {resp.status_code} {resp.text}", retryable=False)
        data = resp.json()
        worker_job_id = data.get("id")
        if not worker_job_id:
            raise WorkerSubmitError("submit response missing job id", retryable=False)
        return worker_job_id

    async def poll(self, base_url: str, worker_job_id: str, api_key: Optional[str] = None) -> Dict[str, Any]:
        url = f"{base_url.rstrip('/')}/v1/videos/{worker_job_id}"
        async with httpx.AsyncClient(timeout=self._control_timeout, verify=_tls_verify()) as client:
            resp = await client.get(url, headers=self._headers(api_key))
        resp.raise_for_status()
        return resp.json()

    async def fetch(self, base_url: str, worker_job_id: str, dest_path: str, api_key: Optional[str] = None) -> FetchResult:
        url = f"{base_url.rstrip('/')}/v1/videos/{worker_job_id}/content"
        hasher = hashlib.sha256()
        size = 0
        max_bytes = _fetch_max_bytes()
        async with httpx.AsyncClient(timeout=self._fetch_timeout, verify=_tls_verify()) as client:
            async with client.stream("GET", url, headers=self._headers(api_key)) as resp:
                resp.raise_for_status()
                with open(dest_path, "wb") as fh:
                    async for chunk in resp.aiter_bytes():
                        size += len(chunk)
                        if max_bytes and size > max_bytes:
                            # Runaway/oversized artifact — abort before it fills
                            # the disk; drop the partial file and fail the job.
                            try:
                                os.unlink(dest_path)
                            except OSError:
                                pass
                            raise WorkerFetchError(
                                f"video artifact exceeds {max_bytes}-byte cap"
                            )
                        fh.write(chunk)
                        hasher.update(chunk)
        return FetchResult(sha256=hasher.hexdigest(), size_bytes=size)

    async def cancel(self, base_url: str, worker_job_id: str, api_key: Optional[str] = None) -> None:
        url = f"{base_url.rstrip('/')}/v1/videos/{worker_job_id}"
        try:
            async with httpx.AsyncClient(timeout=self._control_timeout, verify=_tls_verify()) as client:
                await client.delete(url, headers=self._headers(api_key))
        except httpx.HTTPError:
            # Best effort — the worker frees the GPU on its own deadline anyway.
            pass
