############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# services/extract/wire.py: the System One: Extract request
#     (Cloudflare Clairic's wire format), checked at the gateway.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Validate a System One: Extract request before it costs anything.

The body is Clairic's own (``model``, ``state``, ``fields``, ``images``,
``documents``, ``reference_date``, ``options``), so a request written for
Workers AI or for Cloudflare's Python helper works unchanged. The gateway
checks what is cheap and model-independent; the field specifications' own
rules (``decimals``, ``horizon``, enum options ...) are the model server's,
whose 422 is passed back to the caller.

Errors are ``SystemOneValidationError`` with FastAPI's 422 ``detail`` list,
the shape ``/v1/systemone`` answers with.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import datetime
import io
import json
import re
from dataclasses import dataclass, field
from typing import Any

from backend.app.services.decisions.images import MAX_IMAGE_BYTES, MAX_IMAGES, ImageError, normalize_images
from backend.app.services.decisions.systemone import SystemOneValidationError

REQUEST_KEYS = ("model", "state", "fields", "images", "documents", "reference_date", "options")
OPTION_KEYS = ("include_quantiles", "return_state_text")
FIELD_TYPES = ("text", "number", "date", "time", "datetime", "duration", "boolean", "enum", "object",
               "list", "compute", "estimate", "forecast")
# Clairic's own rule for a field name (clairic_runtime/schema.py FIELD_NAME).
FIELD_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]{0,63}$")
MAX_FIELDS_CHARS = 256_000          # the whole ``fields`` block as JSON (the decisions cap on questions)
MAX_MEDIA_ITEMS = MAX_IMAGES        # images + documents together (Clairic: 4)
# Clairic renders every PDF page as a picture and takes 4 pictures per request
# (clairic_runtime: "PDF pages and images together must not exceed 4").
MAX_MEDIA_PAGES = 4
# Counting stops past this many pages (the answer is "too many" either way), and
# gives up after PAGE_COUNT_TIMEOUT seconds (then the model server's own check applies).
PAGE_COUNT_LIMIT = 100
PAGE_COUNT_TIMEOUT = 5.0
MAX_DOCUMENT_BYTES = 4 * 1024 * 1024
MAX_MEDIA_BYTES = 8 * 1024 * 1024   # images + documents, decoded
MAX_DOCUMENT_CHARS = int((MAX_DOCUMENT_BYTES + 2) // 3 * 4 * 1.05) + 16
ROTATIONS = (0, 90, 180, 270)
# Nesting deeper than this is refused (422) before anything walks or renders
# it: JSON parses thousands of levels, Python recursion stops near 1,000.
MAX_FIELD_DEPTH = 32
MAX_STATE_DEPTH = 64
_PDF_DATA_URL = re.compile(r"^data:application/pdf;base64,(?P<data>.*)$", re.IGNORECASE | re.DOTALL)
_WHITESPACE = str.maketrans("", "", " \t\r\n")


@dataclass
class ExtractWire:
    """A checked request. ``state`` is text (objects and arrays rendered as
    JSON the way Cloudflare's helper does); media are canonical."""

    model: str | None
    state: str
    fields: dict[str, dict[str, Any]]
    images: list[Any] = field(default_factory=list)        # data-URL strings, or objects with a rotation
    documents: list[str] = field(default_factory=list)     # PDF data URLs
    document_bytes: list[bytes] = field(default_factory=list)   # the same PDFs decoded (for DLP), never sent
    reference_date: str | None = None
    options: dict[str, bool] | None = None

    def payload(self, state: str | None = None, fields: dict | None = None) -> dict[str, Any]:
        """The body sent upstream (``model`` is set by the caller). ``state``
        and ``fields`` replace the request's own, e.g. after DLP redaction."""
        body: dict[str, Any] = {"state": self.state if state is None else state,
                                "fields": self.fields if fields is None else fields}
        if self.images:
            body["images"] = self.images
        if self.documents:
            body["documents"] = self.documents
        if self.reference_date is not None:
            body["reference_date"] = self.reference_date
        if self.options is not None:
            body["options"] = self.options
        return body


def _err(loc: list, msg: str, kind: str = "value_error") -> SystemOneValidationError:
    return SystemOneValidationError([{"loc": ["body", *loc], "msg": msg, "type": kind}])


def render_state(value: Any) -> str:
    """Text the model sees: strings pass through, structure as compact JSON in
    the caller's order (Clairic's helper: ``json.dumps(..., ensure_ascii=False)``)."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def validate_extract(body: Any, *, max_state_chars: int, max_fields: int) -> ExtractWire:
    if not isinstance(body, dict):
        raise _err([], "request body must be a JSON object", "dict_type")
    for key in body:
        if key not in REQUEST_KEYS:
            raise _err([key], "Extra inputs are not permitted", "extra_forbidden")

    model = body.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip() or len(model) > 200):
        raise _err(["model"], "model must be a non-empty string")

    raw_state = body.get("state", "")
    if not isinstance(raw_state, (str, dict, list)):
        raise _err(["state"], "state must be text, an object or an array")
    if not isinstance(raw_state, str) and _depth(raw_state, MAX_STATE_DEPTH) > MAX_STATE_DEPTH:
        raise _err(["state"], f"state nests deeper than {MAX_STATE_DEPTH} levels")
    try:
        state = render_state(raw_state)
    except (TypeError, ValueError):
        raise _err(["state"], "state must be JSON") from None
    if len(state) > max_state_chars:
        raise _err(["state"], f"state exceeds {max_state_chars} characters on this server")

    fields = _fields(body.get("fields"), max_fields)
    images, image_bytes = _images(body.get("images"))
    documents, document_bytes = _documents(body.get("documents"))
    if len(images) + len(documents) > MAX_MEDIA_ITEMS:
        raise _err(["documents"], f"images and documents together must not exceed {MAX_MEDIA_ITEMS}")
    if image_bytes + sum(len(d) for d in document_bytes) > MAX_MEDIA_BYTES:
        raise _err(["documents"], f"images and documents exceed {MAX_MEDIA_BYTES // (1024 * 1024)} MiB in total")
    if not state.strip() and not images and not documents:
        raise _err(["state"], "state must be non-empty when no images or documents are sent")

    return ExtractWire(
        model=model, state=state, fields=fields, images=images, documents=documents,
        document_bytes=document_bytes, reference_date=_reference_date(body.get("reference_date")),
        options=_options(body.get("options")),
    )


def _fields(raw: Any, max_fields: int) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict) or not raw:
        raise _err(["fields"], "fields must be an object that declares at least one field")
    if len(raw) > max_fields:
        raise _err(["fields"], f"at most {max_fields} fields per request on this server")
    if _depth(raw, MAX_FIELD_DEPTH + 1) > MAX_FIELD_DEPTH + 1:
        raise _err(["fields"], f"field specifications nest deeper than {MAX_FIELD_DEPTH} levels")
    for name, spec in raw.items():
        if not isinstance(name, str) or not FIELD_NAME.match(name):
            raise _err(["fields", str(name)[:64]],
                       "field names start with a letter or underscore and use letters, digits, _ . - (64 at most)")
        if not isinstance(spec, dict):
            raise _err(["fields", name], "a field specification must be an object")
        if spec.get("type") not in FIELD_TYPES:
            raise _err(["fields", name, "type"], f"type must be one of: {', '.join(FIELD_TYPES)}")
    try:
        # allow_nan=False: NaN / Infinity are not JSON, and the body sent upstream refuses them.
        size = len(json.dumps(raw, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError):
        raise _err(["fields"], "fields must be JSON (no NaN or Infinity)") from None
    if size > MAX_FIELDS_CHARS:
        raise _err(["fields"], f"fields exceed {MAX_FIELDS_CHARS} characters in total")
    return raw


def _images(raw: Any) -> tuple[list[Any], int]:
    """(canonical images, decoded bytes). An item may carry Clairic's
    ``rotation`` (0/90/180/270, clockwise, after EXIF); it is kept."""
    if raw is None:
        return [], 0
    if not isinstance(raw, list):
        raise _err(["images"], "images must be an array")
    rotations: dict[int, int] = {}
    plain: list[Any] = []
    for index, item in enumerate(raw):
        if isinstance(item, dict) and "rotation" in item:
            rotation = item["rotation"]
            if type(rotation) is not int or rotation not in ROTATIONS:      # 90.0 is refused, as Clairic does
                raise _err(["images", index, "rotation"], "rotation must be 0, 90, 180 or 270 clockwise degrees")
            rotations[index] = rotation
            item = {k: v for k, v in item.items() if k != "rotation"}
        plain.append(item)
    try:
        urls = normalize_images(plain)
    except ImageError as e:
        raise _err(["images"] if e.index is None else ["images", e.index], str(e)) from None
    out: list[Any] = []
    total = 0
    for index, url in enumerate(urls):
        head, _, data = url.partition(",")
        if head == "data:image/jpeg;base64":
            plain = _plain_jpeg(base64.b64decode(data), index)
            if plain is not None:
                data = base64.b64encode(plain).decode("ascii")
                url = f"{head},{data}"
        total += len(data) * 3 // 4
        if index in rotations:
            out.append({"content_type": head[len("data:"):-len(";base64")], "base64": data,
                        "rotation": rotations[index]})
        else:
            out.append(url)
    return out, total


def _depth(value: Any, limit: int) -> int:
    """Nesting depth of a JSON value, counted without recursion and only as
    far as ``limit + 1`` (enough to know it is too deep)."""
    deepest = 0
    stack = [(value, 1)]
    while stack:
        item, level = stack.pop()
        if isinstance(item, (dict, list)):
            deepest = max(deepest, level)
            if deepest > limit:
                return deepest
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, level + 1) for child in children)
    return deepest


def _plain_jpeg(data: bytes, index: int) -> bytes | None:
    """A multi-picture JPEG (MPO, written by some phone cameras) as a plain
    JPEG of its first picture, EXIF kept; None for an ordinary JPEG. The
    gateway accepts MPO as image/jpeg, but Clairic's runtime refuses it."""
    from PIL import Image

    with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
        if image.format != "MPO":
            return None
        image.seek(0)
        exif = image.info.get("exif", b"")
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=95, exif=exif)
    plain = buffer.getvalue()
    if len(plain) > MAX_IMAGE_BYTES:
        raise _err(["images", index], f"image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB as a plain JPEG")
    return plain


def _documents(raw: Any) -> tuple[list[str], list[bytes]]:
    """PDFs as canonical data URLs, plus their bytes. Remote URLs are refused."""
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        raise _err(["documents"], "documents must be an array")
    if len(raw) > MAX_MEDIA_ITEMS:
        raise _err(["documents"], f"at most {MAX_MEDIA_ITEMS} documents per request")
    urls: list[str] = []
    blobs: list[bytes] = []
    for index, item in enumerate(raw):
        if isinstance(item, str):
            match = _PDF_DATA_URL.match(item.strip())
            if not match:
                raise _err(["documents", index],
                           "a document must be a PDF data URL (data:application/pdf;base64,...); "
                           "remote URLs are not accepted")
            encoded = match.group("data")
        elif isinstance(item, dict):
            declared, encoded = item.get("content_type"), item.get("base64")
            if not isinstance(declared, str) or not isinstance(encoded, str):
                raise _err(["documents", index], "a document object needs string fields content_type and base64")
            if declared.strip().lower() != "application/pdf":
                raise _err(["documents", index], "documents must be application/pdf")
            extra = set(item) - {"content_type", "base64"}
            if extra:
                raise _err(["documents", index, sorted(extra)[0]], "Extra inputs are not permitted", "extra_forbidden")
        else:
            raise _err(["documents", index], "a document must be a data URL string or an object")
        if len(encoded) > MAX_DOCUMENT_CHARS:
            raise _err(["documents", index], f"document exceeds {MAX_DOCUMENT_BYTES // (1024 * 1024)} MiB")
        try:
            data = base64.b64decode(encoded.translate(_WHITESPACE), validate=True)
        except (binascii.Error, ValueError):
            raise _err(["documents", index], "document is not valid base64") from None
        if not data.startswith(b"%PDF-"):
            raise _err(["documents", index], "document is not a PDF")
        if len(data) > MAX_DOCUMENT_BYTES:
            raise _err(["documents", index], f"document exceeds {MAX_DOCUMENT_BYTES // (1024 * 1024)} MiB")
        urls.append("data:application/pdf;base64," + base64.b64encode(data).decode("ascii"))
        blobs.append(data)
    return urls, blobs


async def check_pdf_pages(wire: ExtractWire, max_state_chars: int | None = None,
                          timeout: float = PAGE_COUNT_TIMEOUT) -> None:
    """Refuse (422) a request whose PDF pages and images exceed what the model
    reads, saying what to do instead, before quota or a model call. Counting
    runs off the event loop; PDFs that cannot be counted, or not in time, go
    on to the model server, which applies the same limit (and whose refusal
    gets the same advice)."""
    if not wire.document_bytes:
        return
    try:
        counts = await asyncio.wait_for(
            asyncio.get_running_loop().run_in_executor(None, _page_counts, wire.document_bytes), timeout)
    except asyncio.TimeoutError:
        return
    pages = sum(count for count in counts if count is not None)
    if pages + len(wire.images) > MAX_MEDIA_PAGES:
        capped = any(count is not None and count > PAGE_COUNT_LIMIT for count in counts)
        raise _err(["documents"], too_many_pages_message(pages, len(wire.images), max_state_chars, capped))


def _page_counts(blobs: list[bytes]) -> list[int | None]:
    return [pdf_page_count(data) for data in blobs]


def pdf_page_count(data: bytes) -> int | None:
    """Pages in a PDF, read from its page tree (nothing is rendered or
    extracted), counted up to PAGE_COUNT_LIMIT + 1; None when the file cannot
    be read (damaged, encrypted ...)."""
    try:
        from pdfminer.pdfdocument import PDFDocument
        from pdfminer.pdfpage import PDFPage
        from pdfminer.pdfparser import PDFParser

        document = PDFDocument(PDFParser(io.BytesIO(data)))
        count = 0
        for _ in PDFPage.create_pages(document):
            count += 1
            if count > PAGE_COUNT_LIMIT:
                break
        return count
    except Exception:
        return None


def long_pdf_advice(max_state_chars: int | None = None) -> str:
    """What to do with a PDF longer than the model reads as pictures."""
    room = f", which takes up to {max_state_chars:,} characters on this server" if max_state_chars else ""
    return ("For a longer PDF, send its text instead: extract the text layer (for example with pdfplumber "
            f"or pypdf) and put it in state{room}. For a scanned PDF with no text layer, run it through "
            "MindRouter's OCR first (POST /v1/ocrmd, which returns the text as Markdown) and send that as "
            f"state. Or send only the pages that hold the answer, {MAX_MEDIA_PAGES} at most.")


def too_many_pages_message(pages: int, images: int, max_state_chars: int | None = None,
                           capped: bool = False) -> str:
    counted = (f"more than {PAGE_COUNT_LIMIT} PDF pages" if capped
               else f"{pages} PDF page{'s' if pages != 1 else ''}")
    if images:
        counted += f" and {images} image{'s' if images != 1 else ''}"
    return (f"PDF pages and images together must not exceed {MAX_MEDIA_PAGES} (the model reads each page as "
            f"a picture); this request has {counted}. {long_pdf_advice(max_state_chars)}")


def _reference_date(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        raise _err(["reference_date"], "reference_date must be an ISO date (YYYY-MM-DD)")
    try:
        datetime.date.fromisoformat(raw)
    except ValueError:
        raise _err(["reference_date"], "reference_date is not a real date") from None
    return raw


def _options(raw: Any) -> dict[str, bool] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _err(["options"], "options must be an object")
    for key, value in raw.items():
        if key not in OPTION_KEYS:
            raise _err(["options", key], "Extra inputs are not permitted", "extra_forbidden")
        if not isinstance(value, bool):
            raise _err(["options", key], "must be true or false", "bool_type")
    return dict(raw)


# Spec keys whose string values are schema words, not the caller's prose
# (list ``items`` too, when it names a type). Neither scanned nor redacted, so
# a short finding cannot rewrite the schema.
SCHEMA_KEYS = frozenset({"type", "interval", "scale", "unit"})


def _is_schema_word(key: Any, value: Any) -> bool:
    return isinstance(value, str) and (key in SCHEMA_KEYS or key == "items")


def field_text(fields: dict[str, dict[str, Any]]) -> list[str]:
    """Every piece of caller-written text inside the field specifications
    (instructions, enum values, nested specs ...), for DLP. Not the field
    names, not object keys, not schema words."""
    out: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, dict):
            for key, inner in value.items():
                if not _is_schema_word(key, inner):
                    walk(inner)
        elif isinstance(value, list):
            for inner in value:
                walk(inner)

    for spec in fields.values():
        walk(spec)
    return out


def redact_fields(fields: dict[str, dict[str, Any]], redact) -> dict[str, dict[str, Any]]:
    """The field specifications with ``redact(text) -> text`` applied to the
    same strings ``field_text`` scans; names, keys and schema words untouched."""
    def walk(value: Any) -> Any:
        if isinstance(value, str):
            return redact(value)
        if isinstance(value, dict):
            return {key: (inner if _is_schema_word(key, inner) else walk(inner)) for key, inner in value.items()}
        if isinstance(value, list):
            return [walk(inner) for inner in value]
        return value

    return {name: walk(spec) for name, spec in fields.items()}
