############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# services/systemone_dlp.py: data-loss prevention for the
#     System One endpoints (decisions and extraction).
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""DLP for ``/v1/systemone`` (decisions) and ``/v1/systemone/extract``.

The same Admin -> DLP policy as chat: the same scanners (regex + GLiNER on the
off-host GPU pool), severity rules, ignore list and per-severity
Block / Redact / Alert. Nothing here is a second rule set.

* Inline (Block / Redact) uses ``dlp_enforcement``'s prompt gate: no severity
  set to Block or Redact (or DLP off) -> no scan and no added latency; a
  scanner outage fails open, as on chat.
* Alerts: System One never stores the state, so the post-hoc worker cannot
  read it back. The text is handed to the worker in memory
  (``enqueue_text_for_dlp``) and only the masked alert is written.

What is scanned is the caller's own text: the state, question instructions and
criteria, field instructions and options, and the text layer of PDFs. Images
are not (the scanners read text); for an extraction with images, the values
extracted from them are scanned instead, as the readable form of that input.
"""
from __future__ import annotations

import asyncio
import io
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from backend.app.logging_config import get_logger

logger = get_logger(__name__)

# PDF text taken per document for scanning: Clairic reads at most 4 pages.
MAX_PDF_PAGES = 4
MAX_PDF_TEXT_CHARS = 200_000


@dataclass
class Screening:
    """The inline outcome for one request."""

    block: Any = None                                  # a DlpBlockedError, or None
    redactions: list[tuple[str, str]] = field(default_factory=list)

    @property
    def categories(self) -> list[str]:
        if self.block is not None:
            return list(self.block.categories)
        return sorted({category for _, category in self.redactions})


async def inline_active(db) -> bool:
    """Is an inline action (Block or Redact) on for request text? Never raises."""
    try:
        from backend.app.services.dlp_enforcement import prompt_inline_active

        return bool(await prompt_inline_active(db))
    except Exception as e:
        logger.warning("systemone_dlp_gate_unavailable", error_type=type(e).__name__)
        return False


async def dlp_enabled(db) -> bool:
    """Is DLP on at all (the alert path)? Uses the inline gate's 5 s cache. Never raises."""
    try:
        from backend.app.services.dlp_enforcement import _load_gate

        return bool((await _load_gate(db))["enabled"])
    except Exception as e:
        logger.warning("systemone_dlp_gate_unavailable", error_type=type(e).__name__)
        return False


async def screen(db, text: str) -> Optional[Screening]:
    """Inline Block / Redact decision for ``text``. None = let it through
    unchanged (nothing found, inline actions off, or the scanner failed open)."""
    if not text or not text.strip() or not await inline_active(db):
        return None
    try:
        from backend.app.services.dlp_enforcement import evaluate_prompt_inline

        action = await evaluate_prompt_inline(db, text)
    except Exception as e:
        logger.error("systemone_dlp_scan_failed_open", error_type=type(e).__name__)
        return None
    if action is None:
        return None
    if action.block is not None:
        return Screening(block=action.block)
    if action.redactions:
        return Screening(redactions=list(action.redactions))
    return None


def as_response_block(block: Any) -> Any:
    """The same block, worded for the answer rather than the caller's input."""
    from backend.app.services.dlp_enforcement import DlpBlockedError

    return DlpBlockedError(list(block.categories), block.severity, "response")


def blocked_detail(block: Any, loc: list) -> list[dict[str, Any]]:
    """A DLP block in the System One error shape (FastAPI's 422 list), so
    TypeSafe's SDK and Clairic clients parse it. Categories, never values."""
    return [{
        "loc": ["body", *loc],
        "msg": block.client_message(),
        "type": "dlp_blocked",
        "ctx": {"severity": block.severity, "categories": list(block.categories)},
    }]


def redact_value(value: Any, redactions: list[tuple[str, str]]) -> Any:
    """``value`` with every offending string replaced by
    ``[REDACTED: category]``, recursively. Only values change, never object
    keys: keys are the caller's option ids and field names, which come back
    in the answer."""
    if not redactions:
        return value
    if isinstance(value, str):
        return redact_with_map(value, redactions)[0]
    if isinstance(value, dict):
        return {k: redact_value(v, redactions) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(v, redactions) for v in value]
    return value


def redact_with_map(text: str, redactions: list[tuple[str, str]]) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Redact ``text`` and say where: (redacted text, segments), each segment
    (original start, original end, redacted start, redacted end) of one
    replaced value. Longest values first, one pass, every occurrence."""
    values = sorted({v for v, _ in redactions if v}, key=len, reverse=True)
    if not text or not values:
        return text, []
    category = {}
    for value, cat in redactions:
        category.setdefault(value, cat)
    pattern = re.compile("|".join(re.escape(v) for v in values))
    pieces: list[str] = []
    segments: list[tuple[int, int, int, int]] = []
    position = out_length = 0
    for match in pattern.finditer(text):
        pieces.append(text[position:match.start()])
        out_length += match.start() - position
        placeholder = f"[REDACTED: {category[match.group(0)]}]"
        segments.append((match.start(), match.end(), out_length, out_length + len(placeholder)))
        pieces.append(placeholder)
        out_length += len(placeholder)
        position = match.end()
    pieces.append(text[position:])
    return "".join(pieces), segments


def offset_mapper(segments: list[tuple[int, int, int, int]]):
    """``offset in the redacted text -> offset in the original`` (None when it
    falls strictly inside a placeholder)."""
    def mapped(offset: int) -> Optional[int]:
        delta = 0
        for _orig_start, orig_end, new_start, new_end in segments:
            if offset <= new_start:
                break
            if offset < new_end:
                return None
            delta = orig_end - new_end
        return offset + delta

    return mapped


def scan_text(parts: list[str]) -> str:
    """One scannable text from the request's pieces (blank ones dropped)."""
    return "\n".join(p for p in parts if isinstance(p, str) and p.strip())


def decision_text(state_text: str, questions: Any) -> str:
    """The caller's words in a decisions request: the state plus every
    question's instructions and criteria (descriptions, not option ids)."""
    parts = [state_text]

    def walk(value: Any) -> None:
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, dict):
            for inner in value.values():
                walk(inner)
        elif isinstance(value, list):
            for inner in value:
                walk(inner)

    if isinstance(questions, dict):
        for question in questions.values():
            if isinstance(question, dict):
                walk(question.get("instructions"))
                walk(question.get("criteria"))
    return scan_text(parts)


def _pdf_text_sync(blobs: list[bytes]) -> tuple[str, int]:
    """(text layer of each PDF's first pages, PDFs with no text to scan)."""
    import pdfplumber

    texts: list[str] = []
    unreadable = 0
    for blob in blobs:
        try:
            with pdfplumber.open(io.BytesIO(blob)) as pdf:
                text = "\n".join((page.extract_text() or "") for page in pdf.pages[:MAX_PDF_PAGES])
        except Exception:
            text = ""
        if text.strip():
            texts.append(text[:MAX_PDF_TEXT_CHARS])
        else:
            unreadable += 1     # a scanned PDF: pictures of text
    return "\n".join(texts), unreadable


async def pdf_text(blobs: list[bytes]) -> tuple[str, int]:
    """Text layer of the PDFs (off the event loop), and how many had none."""
    if not blobs:
        return "", 0
    return await asyncio.get_running_loop().run_in_executor(None, _pdf_text_sync, blobs)


def answer_text(answers: dict[str, Any]) -> str:
    """The text values in extraction answers (``value`` and ``guess``,
    including list items and nested answers), for scanning the output."""
    parts: list[str] = []

    def values(value: Any) -> None:
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            for inner in value:
                values(inner)
        elif isinstance(value, dict):
            for inner in value.values():
                values(inner)

    def walk(answer: Any) -> None:
        if not isinstance(answer, dict):
            return
        values(answer.get("value"))
        values(answer.get("guess"))
        for key in ("steps", "fields", "items", "answers"):
            nested = answer.get(key)
            if isinstance(nested, list):
                for inner in nested:
                    walk(inner)
            elif isinstance(nested, dict):
                for inner in nested.values():
                    walk(inner)

    for answer in answers.values():
        walk(answer)
    return scan_text(parts)


def redact_answers(answers: dict[str, Any], redactions: list[tuple[str, str]]) -> dict[str, Any]:
    """Answers with offending values masked in ``value`` and ``guess``
    (nested answers too). Spans are cleared where a value was masked: they
    pointed at the value the caller is not being shown."""
    def walk(answer: Any) -> Any:
        if not isinstance(answer, dict):
            return answer
        out = dict(answer)
        changed = False
        for key in ("value", "guess"):
            if key in out:
                masked = redact_value(out[key], redactions)
                changed = changed or masked != out[key]
                out[key] = masked
        if changed:
            if "span" in out:
                out["span"] = None
            if isinstance(out.get("spans"), list):
                out["spans"] = [None] * len(out["spans"])
        for key in ("steps", "fields", "items", "answers"):
            nested = out.get(key)
            if isinstance(nested, list):
                out[key] = [walk(v) for v in nested]
            elif isinstance(nested, dict):
                out[key] = {k: walk(v) for k, v in nested.items()}
        return out

    return {name: walk(answer) for name, answer in answers.items()}


async def queue_alert(db, request_id: Optional[int], text: str) -> None:
    """Hand the text to the DLP alert worker in memory (nothing is stored).
    Best effort: never fails the request it belongs to."""
    if request_id is None or not text or not text.strip():
        return
    try:
        if not await dlp_enabled(db):
            return
        from backend.app.services.dlp_worker import enqueue_text_for_dlp

        await enqueue_text_for_dlp(request_id, text)
    except Exception as e:
        logger.warning("systemone_dlp_alert_enqueue_failed", request_id=request_id, error_type=type(e).__name__)
