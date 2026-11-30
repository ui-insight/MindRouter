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
* Alerts: the text is handed to the worker in memory (``enqueue_text_for_dlp``):
  the values to scan, not the JSON keys of the stored audit record
  (``systemone_audit``), which the post-hoc worker would read as chat messages.
  Only the masked alert is written.

What is scanned is the caller's own text: the state, question instructions and
criteria, field instructions and options, and the text layer of PDFs. Images
are not (the scanners read text); for an extraction with images, the values
extracted from them are scanned instead, as the readable form of that input.
"""
from __future__ import annotations

import asyncio
import io
import json
from dataclasses import dataclass, field
from typing import Any, Optional

from backend.app.logging_config import get_logger

logger = get_logger(__name__)

# PDF text taken per document for scanning: Clairic reads at most 4 pages.
MAX_PDF_PAGES = 4
MAX_PDF_TEXT_CHARS = 200_000
PDF_TEXT_TIMEOUT = 15.0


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
    replaced stretch. Every occurrence of every value is masked; where
    findings overlap ("abc" and "bcdef" in "abcdef") they are merged into one
    placeholder, so no part of either leaks. The placeholder names the
    category of the longest value in the stretch."""
    category: dict[str, str] = {}
    for value, cat in redactions:
        if value:
            category.setdefault(value, cat)
    if not text or not category:
        return text, []
    found: list[tuple[int, int, str]] = []
    for value, cat in category.items():
        start = text.find(value)
        while start != -1:
            found.append((start, start + len(value), cat))
            start = text.find(value, start + 1)
    if not found:
        return text, []
    found.sort(key=lambda f: (f[0], f[0] - f[1]))       # by start, longest first
    merged: list[list] = []                              # [start, end, category, longest length]
    for start, end, cat in found:
        if merged and start < merged[-1][1]:
            current = merged[-1]
            if end - start > current[3]:
                current[2], current[3] = cat, end - start
            current[1] = max(current[1], end)
        else:
            merged.append([start, end, cat, end - start])
    pieces: list[str] = []
    segments: list[tuple[int, int, int, int]] = []
    position = out_length = 0
    for start, end, cat, _ in merged:
        pieces.append(text[position:start])
        out_length += start - position
        placeholder = f"[REDACTED: {cat}]"
        segments.append((start, end, out_length, out_length + len(placeholder)))
        pieces.append(placeholder)
        out_length += len(placeholder)
        position = end
    pieces.append(text[position:])
    return "".join(pieces), segments


def redact_json_content(value: Any, redactions: list[tuple[str, str]]) -> Any:
    """Redact a System One JSON content value (a state, an instruction, an
    option or level description) the way it was scanned: as the text the
    model is shown (``render``). A string stays a string; an object or array
    that contains a finding is replaced by its redacted JSON text (the model
    reads the same text either way), and one that does not is left as is.
    Redacting the rendered text catches findings that span JSON escapes, and
    object keys inside the content, which value-by-value redaction misses."""
    if not redactions:
        return value
    if isinstance(value, str):
        return redact_with_map(value, redactions)[0]
    rendered = json.dumps(value, ensure_ascii=False)
    masked = redact_with_map(rendered, redactions)[0]
    return value if masked == rendered else masked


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


def _rendered(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def decision_text(state_text: str, questions: Any) -> str:
    """The caller's words in a decisions request, as the model is shown them:
    the rendered state plus every question's instructions and each option or
    level description (not the option ids). Rendered the same way
    ``redact_json_content`` redacts, so every finding can be masked."""
    parts = [state_text]
    if isinstance(questions, dict):
        for question in questions.values():
            if not isinstance(question, dict):
                continue
            if question.get("instructions") is not None:
                parts.append(_rendered(question["instructions"]))
            criteria = question.get("criteria")
            if isinstance(criteria, dict):
                parts.extend(_rendered(v) for v in criteria.values() if v is not None)
            elif isinstance(criteria, list):
                parts.extend(_rendered(v) for v in criteria if v is not None)
    return scan_text(parts)


def redact_question(question: Any, redactions: list[tuple[str, str]]) -> Any:
    """A decisions question with its instructions and option/level
    descriptions redacted. Ids (option keys) are never changed: they come
    back in the answer."""
    if not isinstance(question, dict) or not redactions:
        return question
    out = dict(question)
    if "instructions" in out:
        out["instructions"] = redact_json_content(out["instructions"], redactions)
    criteria = out.get("criteria")
    if isinstance(criteria, dict):
        out["criteria"] = {k: redact_json_content(v, redactions) for k, v in criteria.items()}
    elif isinstance(criteria, list):
        out["criteria"] = [redact_json_content(v, redactions) for v in criteria]
    return out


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


async def pdf_text(blobs: list[bytes], timeout: float = PDF_TEXT_TIMEOUT) -> tuple[str, int]:
    """Text layer of the PDFs (off the event loop), and how many had none.
    A PDF that takes too long to read counts as having none (its extracted
    values are scanned instead)."""
    if not blobs:
        return "", 0
    try:
        return await asyncio.wait_for(
            asyncio.get_running_loop().run_in_executor(None, _pdf_text_sync, blobs), timeout)
    except asyncio.TimeoutError:
        logger.warning("systemone_dlp_pdf_text_timeout", documents=len(blobs))
        return "", len(blobs)


def _number_text(value: Any) -> str | None:
    """A number as the scanners should see it (an SSN or card number read
    into a ``number`` field is still one); None for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e19:
        return str(int(value))
    return str(value)


# Answer keys whose strings are schema words, not content.
_ANSWER_SCHEMA_KEYS = frozenset({"type", "unit"})


def _walk_content(value: Any, on_string, on_number, *, numbers: bool) -> Any:
    """Rebuild ``value`` with ``on_string`` applied to every string (object
    keys untouched) and, when ``numbers``, ``on_number`` to every number."""
    if isinstance(value, str):
        return on_string(value)
    if numbers and _number_text(value) is not None:
        return on_number(value)
    if isinstance(value, list):
        return [_walk_content(v, on_string, on_number, numbers=numbers) for v in value]
    if isinstance(value, dict):
        return {k: _walk_content(v, on_string, on_number, numbers=numbers) for k, v in value.items()}
    return value


def _answer_content(answer: Any, on_string, on_number) -> Any:
    """Apply the callbacks to an answer's content: every string under any key
    (a runtime's extra keys can carry a second reading of the value), and the
    numbers in ``value`` / ``guess``. Schema words (``type``, ``unit``) and
    object keys are left alone."""
    if not isinstance(answer, dict):
        return answer
    out = {}
    for key, value in answer.items():
        if key in _ANSWER_SCHEMA_KEYS:
            out[key] = value
        else:
            out[key] = _walk_content(value, on_string, on_number, numbers=key in ("value", "guess"))
    return out


def answer_text(answers: dict[str, Any]) -> str:
    """The content of extraction answers (every string, and the numbers in
    ``value`` / ``guess``: an SSN read into a ``number`` field is still one),
    for scanning the output."""
    parts: list[str] = []

    def string(text: str) -> str:
        parts.append(text)
        return text

    def number(value: Any) -> Any:
        parts.append(_number_text(value))
        return value

    for answer in answers.values():
        _answer_content(answer, string, number)
    return scan_text(parts)


def redact_answers(answers: dict[str, Any], redactions: list[tuple[str, str]]) -> dict[str, Any]:
    """Answers with every finding masked wherever it appears (see
    ``_answer_content``). A number that is (or contains) a finding becomes
    the placeholder text. Spans are cleared where anything was masked: they
    pointed at a value the caller is not being shown."""
    def string(text: str) -> str:
        return redact_with_map(text, redactions)[0]

    def number(value: Any) -> Any:
        text = _number_text(value)
        masked = redact_with_map(text, redactions)[0]
        return value if masked == text else masked

    out = {}
    for name, answer in answers.items():
        masked = _answer_content(answer, string, number)
        if isinstance(masked, dict) and masked != answer:
            if "span" in masked:
                masked["span"] = None
            if isinstance(masked.get("spans"), list):
                masked["spans"] = [None] * len(masked["spans"])
        out[name] = masked
    return out


async def queue_alert(db, request_id: Optional[int], text: str) -> None:
    """Hand the text to the DLP alert worker in memory (the queue itself stores
    nothing; the alert keeps only masked findings). Best effort: never fails the
    request it belongs to."""
    if request_id is None or not text or not text.strip():
        return
    try:
        if not await dlp_enabled(db):
            return
        from backend.app.db import crud
        from backend.app.services.dlp_scanner import MAX_SCAN_CHARS, effective_scan_limit
        from backend.app.services.dlp_worker import enqueue_text_for_dlp

        # The scanners read no further than the admin's limit; do not hold more in the queue.
        try:
            raw_limit = await crud.get_config_json(db, "dlp.max_scan_chars", MAX_SCAN_CHARS)
        except Exception:
            raw_limit = MAX_SCAN_CHARS           # never drop an alert over the setting
        limit = effective_scan_limit({"max_scan_chars": raw_limit})
        await enqueue_text_for_dlp(request_id, text[:limit] if limit else text)
    except Exception as e:
        logger.warning("systemone_dlp_alert_enqueue_failed", request_id=request_id, error_type=type(e).__name__)
