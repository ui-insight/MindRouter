############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# services/systemone_audit.py: what the System One endpoints
#     (/v1/systemone decisions, /v1/systemone/extract) keep in
#     the audit log, under the same policy as LLM requests.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Audit capture for the System One endpoints, the same policy as chat.

* The request is kept when ``AUDIT_LOG_ENABLED`` and ``AUDIT_LOG_PROMPTS`` are
  on: the caller's ORIGINAL body (before any DLP redaction) as a JSON object in
  ``requests.messages`` (LONGTEXT; ``prompt`` is TEXT and too small for a long
  state). Images and PDFs are written to
  ``<artifact_storage_path>/request_images/<dir>/`` and referenced by path,
  exactly as chat's inline images are, so ``retention.request_images_days``
  governs them.
* The answer is kept when ``AUDIT_LOG_ENABLED`` and ``AUDIT_LOG_RESPONSES``
  are on: JSON text in ``responses.content``, the ORIGINAL answer (before any
  DLP output redaction), as chat keeps the original response.

Building the record is best effort: a failure (media that cannot be written, a
body that cannot be serialized) is logged by type, nothing is kept and the
request goes on. The routes write the rows with ``crud`` themselves. The DLP
alert path is unchanged (it scans values in memory, not this record).
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import json
import uuid
from pathlib import Path
from typing import Any

from backend.app.logging_config import get_logger

logger = get_logger(__name__)

MEDIA_KEYS = ("images", "documents")
MAX_RESPONSE_CHARS = 4_000_000          # responses.content is MEDIUMTEXT (16 MiB)
_EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/webp": "webp",
               "image/gif": "gif", "application/pdf": "pdf"}


def _settings():
    from backend.app.settings import get_settings

    return get_settings()


def capture_requests() -> bool:
    s = _settings()
    return bool(s.audit_log_enabled and s.audit_log_prompts)


def capture_responses() -> bool:
    s = _settings()
    return bool(s.audit_log_enabled and s.audit_log_responses)


def _media_dir() -> Path:
    return Path(_settings().artifact_storage_path) / "request_images" / uuid.uuid4().hex[:16]


def _split(item: Any) -> tuple[str | None, str | None, dict[str, Any]]:
    """(content type, base64 data, other keys) of an image or document item:
    a data URL string or an object with ``content_type`` and ``base64``."""
    if isinstance(item, str) and item.startswith("data:") and "," in item:
        head, _, data = item.partition(",")
        return head[len("data:"):].split(";")[0].strip().lower() or None, data, {}
    if isinstance(item, dict) and isinstance(item.get("base64"), str):
        extra = {k: v for k, v in item.items() if k not in ("base64", "content_type")}
        content_type = item.get("content_type")
        return (content_type.strip().lower() if isinstance(content_type, str) else None), item["base64"], extra
    return None, None, {}


def _write_media(body: dict[str, Any]) -> dict[str, Any]:
    """The body with every image and document replaced by a reference to the
    file it was written to (runs in a worker thread)."""
    record = {k: v for k, v in body.items() if k not in MEDIA_KEYS}
    folder: Path | None = None
    for key in MEDIA_KEYS:
        items = body.get(key)
        if not isinstance(items, list) or not items:
            continue
        refs = []
        for index, item in enumerate(items):
            content_type, data, extra = _split(item)
            ref: dict[str, Any] = {"content_type": content_type, **extra}
            if data is None:
                refs.append({**ref, "file": None, "error": "unrecognized item"})
                continue
            try:
                raw = base64.b64decode("".join(data.split()), validate=False)
                if folder is None:
                    folder = _media_dir()
                    folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{key[:-1]}{index}.{_EXTENSIONS.get(content_type or '', 'bin')}"
                path.write_bytes(raw)
                refs.append({**ref, "file": f"file://{path}", "bytes": len(raw)})
            except (OSError, binascii.Error, ValueError) as e:
                refs.append({**ref, "file": None, "error": type(e).__name__})
        record[key] = refs
    return record


async def request_record(api: str, body: dict[str, Any]) -> dict[str, Any] | None:
    """What ``requests.messages`` keeps for a System One request: the caller's
    body as sent (``api`` names the endpoint family), media as file references.
    None when request capture is off or the record cannot be built."""
    if not capture_requests():
        return None
    try:
        record = await asyncio.get_running_loop().run_in_executor(None, _write_media, body)
        json.dumps(record)                               # it must go into a JSON column
        return {"systemone": api, **record}
    except Exception as e:
        logger.warning("systemone_audit_request_failed", api=api, error_type=type(e).__name__)
        return None


class LazyRecord:
    """Builds the request record once, when the first audit row needs it, so a
    request refused before any row is written leaves no files behind."""

    def __init__(self, api: str, body: dict[str, Any]):
        self.api, self.body = api, body
        self._task: asyncio.Task | None = None

    async def get(self) -> dict[str, Any] | None:
        if self._task is None:
            self._task = asyncio.ensure_future(request_record(self.api, self.body))
        return await self._task


def response_text(answer: Any) -> str | None:
    """What ``responses.content`` keeps for a System One answer, or None when
    response capture is off."""
    if not capture_responses():
        return None
    try:
        text = json.dumps(answer, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError) as e:
        logger.warning("systemone_audit_response_failed", error_type=type(e).__name__)
        return None
    if len(text) > MAX_RESPONSE_CHARS:
        text = text[:MAX_RESPONSE_CHARS] + "\n... (truncated for the audit log)"
    return text
