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

import base64
import binascii
import datetime
import json
import re
from dataclasses import dataclass, field
from typing import Any

from backend.app.services.decisions.images import MAX_IMAGES, ImageError, normalize_images
from backend.app.services.decisions.systemone import SystemOneValidationError

REQUEST_KEYS = ("model", "state", "fields", "images", "documents", "reference_date", "options")
OPTION_KEYS = ("include_quantiles", "return_state_text")
FIELD_TYPES = ("text", "number", "date", "time", "datetime", "duration", "boolean", "enum", "object",
               "list", "compute", "estimate", "forecast")
# Clairic's own rule for a field name (clairic_runtime/schema.py FIELD_NAME).
FIELD_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]{0,63}$")
MAX_FIELDS_CHARS = 256_000          # the whole ``fields`` block as JSON (the decisions cap on questions)
MAX_MEDIA_ITEMS = MAX_IMAGES        # images + documents together (Clairic: 4)
MAX_DOCUMENT_BYTES = 4 * 1024 * 1024
MAX_MEDIA_BYTES = 8 * 1024 * 1024   # images + documents, decoded
MAX_DOCUMENT_CHARS = int((MAX_DOCUMENT_BYTES + 2) // 3 * 4 * 1.05) + 16
ROTATIONS = (0, 90, 180, 270)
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
    state = render_state(raw_state)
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
    for name, spec in raw.items():
        if not isinstance(name, str) or not FIELD_NAME.match(name):
            raise _err(["fields", str(name)[:64]],
                       "field names start with a letter or underscore and use letters, digits, _ . - (64 at most)")
        if not isinstance(spec, dict):
            raise _err(["fields", name], "a field specification must be an object")
        if spec.get("type") not in FIELD_TYPES:
            raise _err(["fields", name, "type"], f"type must be one of: {', '.join(FIELD_TYPES)}")
    try:
        size = len(json.dumps(raw, ensure_ascii=False))
    except (TypeError, ValueError):
        raise _err(["fields"], "fields must be JSON") from None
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
            if isinstance(rotation, bool) or rotation not in ROTATIONS:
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
        total += len(data) * 3 // 4
        if index in rotations:
            out.append({"content_type": head[len("data:"):-len(";base64")], "base64": data,
                        "rotation": rotations[index]})
        else:
            out.append(url)
    return out, total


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


def field_text(fields: dict[str, dict[str, Any]]) -> list[str]:
    """Every piece of caller-written text inside the field specifications
    (instructions, enum options, units ...), for DLP. Not the names."""
    out: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, dict):
            for key, inner in value.items():
                if key != "type":
                    walk(inner)
        elif isinstance(value, list):
            for inner in value:
                walk(inner)

    for spec in fields.values():
        walk(spec)
    return out
