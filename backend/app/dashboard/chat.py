############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# chat.py: Web chat interface routes
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Chat interface routes for MindRouter."""

import asyncio
import base64
import io
import json
import os
import re
import time
import zipfile
from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, File
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.canonical_schemas import CanonicalModelInfo, MessageRole
from backend.app.core.latex_normalize import normalize_latex
from backend.app.core.pathsafe import PathEscapeError, resolve_under
from backend.app.core.image_formats import DOCUMENT_FORMATS
from backend.app.core.rpm_limits import enforce_rpm, real_model_name
from backend.app.core.sanitize import sanitize_html
from backend.app.core.telemetry.registry import get_registry
from backend.app.core.translators.openai_in import OpenAIInTranslator
from backend.app.db import crud
from backend.app.security.api_keys import first_live_api_key
from backend.app.db import chat_crud
from backend.app.db.models import ApiKey, User
from backend.app.db.session import get_async_db, get_async_db_context
from backend.app.dashboard.routes import get_effective_user_id, get_session_user_id, get_masquerade_user_id
from backend.app.logging_config import get_logger
from backend.app.services import speech
from backend.app.services.dlp_enforcement import DlpBlockedError, evaluate_prompt_inline
from backend.app.services.dlp_scanner import extract_scannable_text
from backend.app.services.inference import InferenceService
from backend.app.core.client_ip import get_client_ip
from backend.app.services.web_search import brave_web_search, format_search_results
from backend.app.settings import get_settings

logger = get_logger(__name__)

chat_router = APIRouter(tags=["chat"])

# Setup templates
templates_path = os.path.join(os.path.dirname(__file__), "templates")
templates = Jinja2Templates(directory=templates_path)
templates.env.globals["version"] = get_settings().app_version
# base.html calls branding() on every page — this env needs the global too, or
# authenticated pages (chat) 500 with "'branding' is undefined".
from backend.app.services import branding as _branding  # noqa: E402
templates.env.globals["branding"] = _branding.get_branding
# base.html gates the Images nav link on image_access(user): the flag is
# tri-state, so a raw truthiness test hides the link from every inheriting
# user. Nav visibility only — the routes re-resolve against the database.
from backend.app.services import feature_access as _feature_access  # noqa: E402
templates.env.globals["image_access"] = _feature_access.image_access


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _get_chat_user(
    request: Request, db: AsyncSession
) -> Tuple[User, ApiKey]:
    """Get user and their first active API key from session cookie.

    Returns:
        (User, ApiKey) tuple

    Raises:
        HTTPException 401 if not logged in
        HTTPException 403 if user has no active API key
    """
    user_id = get_session_user_id(request)
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")

    user = await crud.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")

    api_keys = await crud.get_user_api_keys(db, user_id, include_revoked=False)
    live_key = first_live_api_key(api_keys)
    if live_key is None:
        raise HTTPException(
            status_code=403,
            detail="No active API key. Create or renew one in your dashboard first.",
        )

    return user, live_key


def _sharded_path(base_dir: str, attachment_id: int, suffix: str) -> str:
    """Return a sharded filesystem path: base_dir/<id%1000>/<id><suffix>."""
    shard = attachment_id % 1000
    shard_dir = os.path.join(base_dir, str(shard))
    return os.path.join(shard_dir, f"{attachment_id}{suffix}")


def _generate_image_thumbnail(file_bytes: bytes) -> Optional[bytes]:
    """Generate a 200px-wide PNG thumbnail from image bytes.

    Returns raw PNG bytes (not base64).
    """
    from PIL import Image

    img = Image.open(io.BytesIO(file_bytes), formats=DOCUMENT_FORMATS)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    w, h = img.size
    if w > 200:
        new_h = int(h * 200 / w)
        img = img.resize((200, max(new_h, 1)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _generate_medium_thumbnail(file_bytes: bytes) -> bytes:
    """Generate an 800px-wide JPEG medium thumbnail from image bytes.

    Returns raw JPEG bytes.  If the image is already <= 800px wide,
    return a JPEG-compressed copy at the original size (no upscaling).
    """
    from PIL import Image

    img = Image.open(io.BytesIO(file_bytes), formats=DOCUMENT_FORMATS)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    w, h = img.size
    if w > 800:
        new_h = int(h * 800 / w)
        img = img.resize((800, max(new_h, 1)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _generate_pdf_thumbnail(file_bytes: bytes) -> Optional[bytes]:
    """Generate a 200px-wide PNG thumbnail of the first page of a PDF.

    Returns raw PNG bytes (not base64).
    """
    import pdfplumber
    from PIL import Image

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        if not pdf.pages:
            return None
        page = pdf.pages[0]
        page_img = page.to_image(resolution=72)
        pil_img = page_img.original
        w, h = pil_img.size
        if w > 0:
            new_h = int(h * 200 / w)
            pil_img = pil_img.resize((200, max(new_h, 1)), Image.LANCZOS)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return buf.getvalue()


def _ooxml_uncompressed_bytes(file_bytes: bytes) -> int:
    """Total declared uncompressed size of an OOXML (docx/xlsx/pptx) package.

    OOXML files are zip archives; a small upload can declare members that
    expand to gigabytes (a "zip bomb"). Summing the central-directory
    ``file_size`` fields is cheap (no decompression) and bounds naive bombs
    before any parser inflates them. Returns -1 if the bytes are not a valid
    zip, letting the caller defer to the normal parser's error handling.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            return sum(info.file_size for info in zf.infolist())
    except zipfile.BadZipFile:
        return -1


def _extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from a .docx file."""
    from docx import Document

    doc = Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in doc.paragraphs if p.text)


def _extract_text_from_xlsx(file_bytes: bytes) -> str:
    """Extract text from an .xlsx file."""
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
    lines = []
    for sheet in wb.worksheets:
        lines.append(f"--- Sheet: {sheet.title} ---")
        for row in sheet.iter_rows(values_only=True):
            cells = [str(c) if c is not None else "" for c in row]
            lines.append("\t".join(cells))
    wb.close()
    return "\n".join(lines)


def _extract_text_from_pptx(file_bytes: bytes) -> str:
    """Extract text from a .pptx file (slides and notes)."""
    from pptx import Presentation

    prs = Presentation(io.BytesIO(file_bytes))
    lines = []
    for i, slide in enumerate(prs.slides, 1):
        lines.append(f"--- Slide {i} ---")
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = paragraph.text.strip()
                    if text:
                        lines.append(text)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    lines.append("\t".join(cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"[Notes: {notes}]")
    return "\n".join(lines)


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF file."""
    import pdfplumber

    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(f"--- Page {i + 1} ---\n{page_text}")
    return "\n\n".join(text_parts)


def _process_image(file_bytes: bytes) -> bytes:
    """Resize image to max 1536px on longest side and compress as JPEG q85."""
    from PIL import Image

    img = Image.open(io.BytesIO(file_bytes), formats=DOCUMENT_FORMATS)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    max_dim = 1536
    w, h = img.size
    if max(w, h) > max_dim:
        if w >= h:
            new_w = max_dim
            new_h = int(h * max_dim / w)
        else:
            new_h = max_dim
            new_w = int(w * max_dim / h)
        img = img.resize((new_w, max(new_h, 1)), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _build_llm_messages(messages_with_attachments, *, model_supports_multimodal: bool = True):
    """Build OpenAI-format messages array from DB messages with attachments.

    Each message dict has: role, content, attachments (list of ChatAttachment ORM objects).
    For images, reads processed JPEG from filesystem and builds image_url blocks.
    For documents, includes extracted_text as context.

    When *model_supports_multimodal* is False, image blocks are replaced with a
    text placeholder so that non-multimodal models never receive image data.
    """
    api_msgs = []
    for msg in messages_with_attachments:
        role = msg.role
        content = msg.content
        attachments = msg.attachments

        if role == "assistant":
            api_msgs.append({"role": "assistant", "content": content or ""})
            continue

        # User message — may have attachments
        if attachments:
            content_blocks = []

            for att in attachments:
                if att.is_image and att.storage_path:
                    if not model_supports_multimodal:
                        content_blocks.append({
                            "type": "text",
                            "text": f"[Image omitted — model does not support multimodal input: {att.filename}]",
                        })
                        continue
                    # Rebuild the path from clean components only — config root +
                    # the sharded dir + literal suffix, derived from int(att.id).
                    # The int() coercion is a path-traversal sanitizer (the id is
                    # an integer PK and provably cannot carry a separator), so no
                    # tainted value reaches open().
                    try:
                        aid = int(att.id)
                        safe = os.path.join(
                            get_settings().chat_files_path,
                            str(aid % 1000),
                            f"{aid}.jpg",
                        )
                        with open(safe, "rb") as f:
                            img_bytes = f.read()
                        b64 = base64.b64encode(img_bytes).decode("utf-8")
                        content_blocks.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64}",
                            },
                        })
                    except (OSError, IOError):
                        # File missing — skip
                        pass
                elif att.extracted_text or att.storage_path:
                    # Read extracted text from filesystem (new) or DB (legacy)
                    text = att.extracted_text
                    if not text and att.storage_path and not att.is_image:
                        try:
                            aid = int(att.id)
                            safe = os.path.join(
                                get_settings().chat_files_path,
                                str(aid % 1000),
                                f"{aid}_extracted.txt",
                            )
                            with open(safe, "r", encoding="utf-8") as f:
                                text = f.read()
                        except (OSError, IOError):
                            text = None
                    if text:
                        content_blocks.append({
                            "type": "text",
                            "text": f"[File: {att.filename}]\n{text}",
                        })

            if content:
                content_blocks.append({"type": "text", "text": content})

            api_msgs.append({"role": "user", "content": content_blocks})
        else:
            api_msgs.append({"role": "user", "content": content or ""})

    return api_msgs


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@chat_router.get("/chat", response_class=HTMLResponse)
async def chat_page(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Serve the chat interface."""
    real_user_id = get_session_user_id(request)
    if not real_user_id:
        return RedirectResponse(url="/login", status_code=302)

    effective_id = await get_effective_user_id(request, db)
    user = await crud.get_user_by_id(db, effective_id)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    masquerade_user = user if effective_id != real_user_id else None

    # Check agreement (skip for admin masquerade)
    if not masquerade_user:
        from backend.app.dashboard.routes import _needs_agreement
        if await _needs_agreement(db, user):
            return RedirectResponse(url="/dashboard/agreement", status_code=302)

    # Check if user has an API key
    api_keys = await crud.get_user_api_keys(db, effective_id, include_revoked=False)
    has_api_key = first_live_api_key(api_keys) is not None

    # Voice feature flags
    voice_tts_enabled = await crud.get_config_json(db, "voice.tts_enabled", False)
    voice_stt_enabled = await crud.get_config_json(db, "voice.stt_enabled", False)

    # Admin-configurable notice shown on entering chat (Admin -> Chat).
    # `version` is bumped whenever an admin saves, so an edited notice is shown
    # again to people who had already dismissed the previous wording.
    notice = {
        "enabled": await crud.get_config_json(db, "chat.notice_enabled", False),
        "title": await crud.get_config_json(db, "chat.notice_title", "") or "",
        "html": sanitize_html(await crud.get_config_json(db, "chat.notice_html", "")),
        "link_url": await crud.get_config_json(db, "chat.notice_link_url", "") or "",
        "link_text": await crud.get_config_json(db, "chat.notice_link_text", "") or "",
        "show_once": await crud.get_config_json(db, "chat.notice_show_once", True),
        "version": await crud.get_config_json(db, "chat.notice_version", 1),
    }
    # Nothing to show is the same as disabled — never pop an empty dialog.
    if not (notice["title"] or notice["html"] or notice["link_url"]):
        notice["enabled"] = False

    return templates.TemplateResponse(
        request, "chat.html",
        {
            "request": request,
            "user": user,
            "has_api_key": has_api_key,
            "masquerade_user": masquerade_user,
            "voice_tts_enabled": voice_tts_enabled,
            "voice_stt_enabled": voice_stt_enabled,
            "chat_notice": notice,
        },
    )


@chat_router.get("/chat/api/models")
async def chat_list_models(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """List available models for the chat interface (session auth)."""
    user_id = get_session_user_id(request)
    if not user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    registry = get_registry()
    backends = await registry.get_healthy_backends()

    # Only models a user can talk to belong in the picker: no embedding,
    # reranking, image, video or voice models (each has its own surface).
    # Fails open on NULL modality; the embed-name heuristic below covers
    # embedding models discovery hasn't classified.
    from backend.app.api.models_api import is_chat_model

    model_data: dict = {}
    for backend in backends:
        backend_models = await registry.get_backend_models(backend.id)
        for model in backend_models:
            if not is_chat_model(model):
                continue
            if model.name not in model_data:
                model_data[model.name] = {
                    "capabilities": {
                        "multimodal": False,
                        "embeddings": False,
                        "structured_output": True,
                        "thinking": False,
                    },
                    "created": int(model.created_at.timestamp()) if model.created_at else int(time.time()),
                }
            if model.supports_multimodal:
                model_data[model.name]["capabilities"]["multimodal"] = True
            if getattr(model, "supports_thinking", False):
                model_data[model.name]["capabilities"]["thinking"] = True
            if "embed" in model.name.lower():
                model_data[model.name]["capabilities"]["embeddings"] = True

    # Read core model config from DB
    core_models = await crud.get_config_json(db, "chat.core_models", [])
    default_model = await crud.get_config_json(db, "chat.default_model", None)

    from backend.app.core.reasoning import profile_for

    models = []
    for name, data in sorted(model_data.items()):
        # Skip embedding-only models
        if data["capabilities"]["embeddings"] and not data["capabilities"]["multimodal"]:
            continue
        # The chat UI builds its thinking controls from this descriptor:
        # a switch when the family has one, a level menu when it has levels.
        data["capabilities"]["reasoning"] = profile_for(
            name, supports_thinking=data["capabilities"]["thinking"]
        ).describe()
        models.append({
            "id": name,
            "capabilities": data["capabilities"],
            "is_core": name in core_models,
        })

    # Check whether any core model is currently online
    online_names = {m["id"] for m in models}
    has_core = any(cm in online_names for cm in core_models)

    return JSONResponse({
        "models": models,
        "default_model": default_model,
        "has_core": has_core,
    })


# ---------------------------------------------------------------------------
# Conversation CRUD endpoints
# ---------------------------------------------------------------------------

@chat_router.get("/chat/api/conversations")
async def list_conversations(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """List user's conversations."""
    real_user_id = get_session_user_id(request)
    if not real_user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    user_id = await get_effective_user_id(request, db)
    convs = await chat_crud.get_user_conversations(db, user_id)
    return JSONResponse({
        "conversations": [
            {
                "id": c.id,
                "title": c.title,
                "model": c.model,
                "updated_at": c.updated_at.isoformat() if c.updated_at else None,
            }
            for c in convs
        ]
    })


@chat_router.post("/chat/api/conversations")
async def create_conversation(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Create a new conversation."""
    user_id = get_session_user_id(request)
    if not user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    try:
        body = await request.json()
    except Exception:
        body = {}

    model = body.get("model")
    conv = await chat_crud.create_conversation(db, user_id, model=model)
    await db.commit()

    return JSONResponse({
        "id": conv.id,
        "title": conv.title,
        "model": conv.model,
    })


@chat_router.get("/chat/api/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: int,
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Get a conversation with all messages."""
    real_user_id = get_session_user_id(request)
    if not real_user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    user_id = await get_effective_user_id(request, db)
    data = await chat_crud.get_conversation_with_messages(db, conversation_id, user_id)
    if not data:
        return JSONResponse({"error": "Conversation not found"}, status_code=404)

    return JSONResponse(data)


@chat_router.delete("/chat/api/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: int,
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Delete a conversation and its messages/attachments."""
    user_id = get_session_user_id(request)
    if not user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    ok = await chat_crud.delete_conversation(db, conversation_id, user_id)
    if not ok:
        return JSONResponse({"error": "Conversation not found"}, status_code=404)

    await db.commit()
    return JSONResponse({"ok": True})


@chat_router.patch("/chat/api/conversations/{conversation_id}")
async def patch_conversation(
    conversation_id: int,
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Update conversation title or model."""
    user_id = get_session_user_id(request)
    if not user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)

    conv = await chat_crud.update_conversation(
        db, conversation_id, user_id,
        title=body.get("title"),
        model=body.get("model"),
    )
    if not conv:
        return JSONResponse({"error": "Conversation not found"}, status_code=404)

    await db.commit()
    return JSONResponse({
        "id": conv.id,
        "title": conv.title,
        "model": conv.model,
    })


# ---------------------------------------------------------------------------
# Upload (modified: stores to DB + filesystem)
# ---------------------------------------------------------------------------

@chat_router.post("/chat/api/upload")
async def chat_upload(
    request: Request,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Upload a file, process it, and store to DB + filesystem."""
    user_id = get_session_user_id(request)
    if not user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    used_ocr = False
    ocr_failure_note = None

    settings = get_settings()
    max_size = settings.chat_upload_max_size_mb * 1024 * 1024

    # Read file content
    file_bytes = await file.read()
    if len(file_bytes) > max_size:
        return JSONResponse(
            {"error": f"File too large. Maximum size is {settings.chat_upload_max_size_mb}MB."},
            status_code=413,
        )

    filename = file.filename or "unknown"
    ext = os.path.splitext(filename)[1].lower()

    # Check allowed extensions
    allowed = settings.chat_upload_allowed_extensions
    if ext not in allowed:
        return JSONResponse(
            {"error": f"File type '{ext}' not supported. Allowed: {', '.join(allowed)}"},
            status_code=400,
        )

    image_extensions = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
    is_image = ext in image_extensions
    storage_path = None
    thumbnail = None
    extracted_text = None
    content_type = file.content_type or ("image/jpeg" if is_image else "application/octet-stream")

    if is_image:
        # Process image: resize + compress to JPEG
        try:
            processed = await asyncio.to_thread(_process_image, file_bytes)
        except Exception:
            processed = file_bytes

        # Generate thumbnail (raw PNG bytes)
        thumb_bytes = None
        try:
            thumb_bytes = await asyncio.to_thread(_generate_image_thumbnail, processed)
        except Exception:
            pass

        # Create attachment record first to get ID for filename
        att = await chat_crud.create_attachment(
            db, user_id,
            filename=filename,
            content_type="image/jpeg",
            is_image=True,
            file_size=len(processed),
        )

        # Store processed image to filesystem (sharded directory)
        files_dir = settings.chat_files_path
        storage_path = _sharded_path(files_dir, att.id, ".jpg")
        os.makedirs(os.path.dirname(storage_path), exist_ok=True)
        await asyncio.to_thread(_write_file, storage_path, processed)

        # Save thumbnail to filesystem
        thumb_url = None
        if thumb_bytes:
            thumb_path = _sharded_path(files_dir, att.id, "_thumb.png")
            await asyncio.to_thread(_write_file, thumb_path, thumb_bytes)
            att.thumbnail_path = thumb_path
            thumb_url = f"/chat/api/attachments/{att.id}/thumbnail"

        # Generate and save medium thumbnail (800px wide) for modal display
        try:
            medium_bytes = await asyncio.to_thread(_generate_medium_thumbnail, processed)
            medium_path = _sharded_path(files_dir, att.id, "_medium.jpg")
            await asyncio.to_thread(_write_file, medium_path, medium_bytes)
        except Exception:
            pass  # Non-critical — modal will fall back to full image

        att.storage_path = storage_path
        await db.flush()
        await db.commit()

        return JSONResponse({
            "attachment_id": att.id,
            "filename": filename,
            "content_type": "image/jpeg",
            "is_image": True,
            "thumbnail": thumb_url,
        })

    # OOXML packages (docx/xlsx/pptx) are zip archives whose members can
    # expand far beyond the compressed upload. The size check above only
    # bounds the compressed bytes, so guard the total uncompressed size
    # before handing the file to a parser that inflates it.
    if ext in (".docx", ".xlsx", ".pptx"):
        max_uncompressed = settings.chat_upload_max_uncompressed_mb * 1024 * 1024
        uncompressed = await asyncio.to_thread(_ooxml_uncompressed_bytes, file_bytes)
        if uncompressed > max_uncompressed:
            return JSONResponse(
                {"error": (
                    f"File expands to too much data. Maximum uncompressed size "
                    f"is {settings.chat_upload_max_uncompressed_mb}MB."
                )},
                status_code=413,
            )

    # Text extraction for non-image files
    try:
        if ext in (".txt", ".md", ".csv", ".log"):
            extracted_text = file_bytes.decode("utf-8", errors="replace")
        elif ext == ".json":
            extracted_text = file_bytes.decode("utf-8", errors="replace")
        elif ext in (".html", ".htm"):
            extracted_text = file_bytes.decode("utf-8", errors="replace")
        elif ext == ".docx":
            extracted_text = await asyncio.to_thread(_extract_text_from_docx, file_bytes)
        elif ext == ".xlsx":
            extracted_text = await asyncio.to_thread(_extract_text_from_xlsx, file_bytes)
        elif ext == ".pptx":
            extracted_text = await asyncio.to_thread(_extract_text_from_pptx, file_bytes)
        elif ext == ".pdf":
            extracted_text = await asyncio.to_thread(_extract_text_from_pdf, file_bytes)
            # Detect scanned PDFs: if pdfplumber extracted very little text,
            # fall back to multimodal OCR for better results
            if extracted_text is not None:
                import pdfplumber as _pdfplumber
                with _pdfplumber.open(io.BytesIO(file_bytes)) as _pdf:
                    num_pages = len(_pdf.pages)
                chars_per_page = len(extracted_text) / max(num_pages, 1)
                if chars_per_page < 100 and num_pages > 0:
                    logger.info(
                        "pdf_ocr_fallback",
                        filename=filename,
                        pages=num_pages,
                        chars_per_page=round(chars_per_page),
                    )
                    try:
                        from backend.app.services.ocr import get_ocr_config, perform_ocr
                        async with get_async_db_context() as ocr_db:
                            ocr_config = await get_ocr_config(ocr_db)
                        if ocr_config.get("enabled", True):
                            # Get user and api_key for OCR audit trail
                            ocr_user = await crud.get_user_by_id(db, user_id)
                            ocr_api_keys = await crud.get_user_api_keys(
                                db, user_id, include_revoked=False
                            )
                            ocr_live_key = first_live_api_key(ocr_api_keys)
                            if ocr_user and ocr_live_key:
                                # One document is one request, as on /v1/ocr.
                                await enforce_rpm(
                                    ocr_user, await crud.get_user_quota(db, user_id), ocr_live_key,
                                    real_model_name(ocr_config["model"]),
                                )
                                # Only reads so far: release the pooled
                                # connection before OCR, which may wait for a
                                # slot and then run for minutes.
                                await db.commit()
                                ocr_result = await perform_ocr(
                                    file_bytes=file_bytes,
                                    content_type="application/pdf",
                                    filename=os.path.basename(filename),
                                    model=ocr_config["model"],
                                    output_format="markdown",
                                    chunk_size=ocr_config["chunk_size"],
                                    overlap=ocr_config["overlap"],
                                    dpi=ocr_config["dpi"],
                                    ocr_config=ocr_config,
                                    user=ocr_user,
                                    api_key=ocr_live_key,
                                    http_request=request,
                                )
                                extracted_text = ocr_result["content"]
                                used_ocr = True
                    except Exception as ocr_err:
                        logger.warning(
                            "pdf_ocr_fallback_failed",
                            filename=filename,
                            error=str(ocr_err),
                        )
                        # Keep whatever pdfplumber extracted, and say so: the
                        # user otherwise sees an attachment with almost no
                        # text and no hint why.
                        from backend.app.services.ocr import failure_note
                        ocr_failure_note = failure_note(ocr_err)
        else:
            extracted_text = file_bytes.decode("utf-8", errors="replace")
    except Exception as e:
        logger.warning("file_extraction_error", filename=filename, error=str(e))
        return JSONResponse(
            {"error": f"Failed to extract text from '{filename}': {e}"},
            status_code=422,
        )

    # Generate thumbnail for PDFs (raw bytes)
    thumb_bytes = None
    if ext == ".pdf":
        try:
            thumb_bytes = await asyncio.to_thread(_generate_pdf_thumbnail, file_bytes)
        except Exception:
            pass

    # Create attachment record (without extracted_text in DB)
    att = await chat_crud.create_attachment(
        db, user_id,
        filename=filename,
        content_type=content_type,
        is_image=False,
        extracted_text=None,  # stored on filesystem, not DB
        file_size=len(file_bytes),
    )

    # Save extracted text to filesystem
    files_dir = settings.chat_files_path
    if extracted_text:
        text_path = _sharded_path(files_dir, att.id, "_extracted.txt")
        os.makedirs(os.path.dirname(text_path), exist_ok=True)
        await asyncio.to_thread(
            _write_file, text_path, extracted_text.encode("utf-8")
        )
        att.storage_path = text_path
        await db.flush()

    # Save PDF thumbnail to filesystem
    thumb_url = None
    if thumb_bytes:
        thumb_path = _sharded_path(files_dir, att.id, "_thumb.png")
        os.makedirs(os.path.dirname(thumb_path), exist_ok=True)
        await asyncio.to_thread(_write_file, thumb_path, thumb_bytes)
        att.thumbnail_path = thumb_path
        thumb_url = f"/chat/api/attachments/{att.id}/thumbnail"
        await db.flush()

    await db.commit()

    resp = {
        "attachment_id": att.id,
        "filename": filename,
        "content_type": content_type,
        "is_image": False,
        "thumbnail": thumb_url,
        "extracted_chars": len(extracted_text) if extracted_text else 0,
    }
    if used_ocr:
        resp["processing_note"] = "This PDF appeared to be scanned — OCR was used to extract the text."
    elif ocr_failure_note:
        resp["processing_note"] = ocr_failure_note
    return JSONResponse(resp)


def _write_file(path: str, data: bytes):
    """Write bytes to a file (used in asyncio.to_thread)."""
    with open(path, "wb") as f:
        f.write(data)


# ---------------------------------------------------------------------------
# Medium thumbnail serving
# ---------------------------------------------------------------------------

@chat_router.get("/chat/api/attachments/{attachment_id}/medium")
async def serve_medium_thumbnail(
    attachment_id: int,
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Serve the 800px medium thumbnail for an image attachment."""
    real_user_id = get_session_user_id(request)
    if not real_user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")

    user_id = await get_effective_user_id(request, db)
    att = await chat_crud.get_attachment(db, attachment_id, user_id)
    if not att or not att.is_image:
        raise HTTPException(status_code=404, detail="Attachment not found")

    settings = get_settings()

    # Try sharded path first, then legacy flat path, then full image fallback
    medium_path = _sharded_path(settings.chat_files_path, att.id, "_medium.jpg")
    if not os.path.exists(medium_path):
        legacy_medium = os.path.join(settings.chat_files_path, f"{att.id}_medium.jpg")
        if os.path.exists(legacy_medium):
            medium_path = legacy_medium
        elif att.storage_path and os.path.exists(att.storage_path):
            medium_path = att.storage_path
        else:
            raise HTTPException(status_code=404, detail="Image file not found")

    # Containment: only serve a file that resolves under the chat storage root.
    try:
        safe_medium = resolve_under(settings.chat_files_path, medium_path)
    except PathEscapeError:
        raise HTTPException(status_code=404, detail="Image file not found")
    return FileResponse(safe_medium, media_type="image/jpeg")


# ---------------------------------------------------------------------------
# Thumbnail serving
# ---------------------------------------------------------------------------

@chat_router.get("/chat/api/attachments/{attachment_id}/thumbnail")
async def serve_thumbnail(
    attachment_id: int,
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Serve the small PNG thumbnail for an attachment."""
    real_user_id = get_session_user_id(request)
    if not real_user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")

    user_id = await get_effective_user_id(request, db)
    att = await chat_crud.get_attachment(db, attachment_id, user_id)
    if not att:
        raise HTTPException(status_code=404, detail="Attachment not found")

    # Serve filesystem thumbnail (contained under the chat storage root)
    if att.thumbnail_path and os.path.exists(att.thumbnail_path):
        try:
            safe_thumb = resolve_under(get_settings().chat_files_path, att.thumbnail_path)
        except PathEscapeError:
            raise HTTPException(status_code=404, detail="Thumbnail not found")
        return FileResponse(safe_thumb, media_type="image/png")

    raise HTTPException(status_code=404, detail="Thumbnail not found")


# ---------------------------------------------------------------------------
# Completions (modified: server-side message building from DB)
# ---------------------------------------------------------------------------

async def _save_assistant_message(conversation_id: int, content: str):
    """Save an assistant message using an independent DB session.

    Called from the streaming generator's finally block via asyncio.shield()
    so it survives ASGI task cancellation.
    """
    async with get_async_db_context() as save_db:
        await chat_crud.create_message(save_db, conversation_id, "assistant", content)
        await save_db.commit()


@chat_router.post("/chat/api/completions")
async def chat_completions(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Chat completions with server-side conversation management."""
    try:
        user, api_key = await _get_chat_user(request, db)
    except HTTPException as e:
        return JSONResponse({"error": e.detail}, status_code=e.status_code)

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    conversation_id = body.get("conversation_id")
    content = body.get("content", "").strip()
    attachment_ids = body.get("attachment_ids", [])
    model = body.get("model")
    stream = body.get("stream", True)

    if not conversation_id:
        return JSONResponse({"error": "conversation_id is required"}, status_code=400)
    if not content and not attachment_ids:
        return JSONResponse({"error": "content or attachment_ids required"}, status_code=400)
    if not model:
        return JSONResponse({"error": "model is required"}, status_code=400)

    # Verify conversation ownership
    conv = await chat_crud.get_conversation(db, conversation_id, user.id)
    if not conv:
        return JSONResponse({"error": "Conversation not found"}, status_code=404)

    # Update conversation model
    conv.model = model
    await db.flush()

    # Create user message
    user_msg = await chat_crud.create_message(db, conversation_id, "user", content or None)

    # Link attachments to the user message
    if attachment_ids:
        await chat_crud.link_attachments_to_message(db, attachment_ids, user_msg.id, user.id)

    # Check if attached files fit within 75% of model's context window
    if attachment_ids:
        total_attachment_chars = 0
        for aid in attachment_ids:
            att = await chat_crud.get_attachment(db, aid, user.id)
            if att and not att.is_image:
                if att.extracted_text:
                    total_attachment_chars += len(att.extracted_text)
                elif att.storage_path:
                    try:
                        safe = resolve_under(get_settings().chat_files_path, att.storage_path)
                        total_attachment_chars += os.path.getsize(safe)
                    except (OSError, PathEscapeError):
                        pass

        if total_attachment_chars > 0:
            # Estimate tokens (~4 chars per token)
            estimated_tokens = total_attachment_chars // 4

            # Look up model's context window
            model_context = None
            registry = get_registry()
            for b in await registry.get_healthy_backends():
                for m in await registry.get_backend_models(b.id):
                    if m.name == model and m.context_length:
                        model_context = m.context_length
                        break
                if model_context:
                    break

            if model_context:
                max_file_tokens = int(model_context * 0.75)
                if estimated_tokens > max_file_tokens:
                    # Find chat models that could handle this file
                    from backend.app.api.models_api import is_chat_model
                    suggestions = set()
                    for b in await registry.get_healthy_backends():
                        for m in await registry.get_backend_models(b.id):
                            if not is_chat_model(m):
                                continue
                            if m.context_length and int(m.context_length * 0.75) >= estimated_tokens:
                                suggestions.add((m.name, m.context_length))

                    msg = (
                        f"The attached file is approximately {estimated_tokens:,} tokens, "
                        f"which exceeds 75% of {model}'s context window "
                        f"({model_context:,} tokens, {max_file_tokens:,} usable). "
                    )
                    if suggestions:
                        sorted_suggestions = sorted(suggestions, key=lambda x: x[1], reverse=True)[:5]
                        model_list = ", ".join(
                            f"{name} ({ctx:,} context)" for name, ctx in sorted_suggestions
                        )
                        msg += f"Try switching to a model with a larger context window: {model_list}, or trim your file to fit."
                    else:
                        msg += "No models on MindRouter have a large enough context window for this file. Please trim or summarize your file before uploading."

                    return JSONResponse({"error": msg}, status_code=413)

    # Auto-title conversation from first user message
    titled = conv.title == "New Chat" and bool(content)
    if titled:
        title = content[:60] + ("..." if len(content) > 60 else "")
        conv.title = title
        await db.flush()

    # Commit user message + attachment links before streaming
    await db.commit()

    # Before the web search below, which costs money. The message stays saved:
    # the page has already emptied its input box.
    service = InferenceService(db)
    try:
        await service._check_quota(user, api_key, model=model)
    except HTTPException as e:
        return JSONResponse({"error": e.detail}, status_code=e.status_code)

    # Load full conversation history from DB
    messages = await chat_crud.get_conversation_messages(db, conversation_id)

    # Look up whether the target model supports vision
    model_supports_multimodal = False
    registry = get_registry()
    healthy_backends = await registry.get_healthy_backends()
    for b in healthy_backends:
        b_models = await registry.get_backend_models(b.id)
        for m in b_models:
            if m.name == model and m.supports_multimodal:
                model_supports_multimodal = True
                break
        if model_supports_multimodal:
            break

    # Build OpenAI messages array from DB records
    api_messages = _build_llm_messages(messages, model_supports_multimodal=model_supports_multimodal)

    # Inject system prompt for consistent math formatting
    # (prepend so it appears before conversation history)
    _brand_org = _branding.get_branding().get("org_name")
    _provider = _brand_org or "your organization"
    _DEFAULT_SYSTEM_PROMPT = (
        f"You are a helpful AI assistant provided by {_provider}. "
        f"All conversations are processed entirely on {_provider}'s own infrastructure — "
        "your messages never leave its servers and are not shared with any third party. "
        "If users ask about data privacy, reassure them of this.\n\n"
        "When writing mathematical expressions, always use LaTeX with proper "
        "delimiters. Use $...$ for inline math and $$...$$ for display equations. "
        "Never leave LaTeX commands like \\frac, \\int, \\sum, \\alpha, etc. "
        "bare without dollar-sign delimiters. Always wrap complete expressions, "
        "not individual symbols — write $\\frac{a}{b} + c$ not $\\frac{a}{b}$ + c."
    )
    system_prompt = await crud.get_config_json(db, "chat.system_prompt", None)
    if system_prompt is None:
        system_prompt = _DEFAULT_SYSTEM_PROMPT

    # Only add if there is no user-supplied system message already
    has_system = any(m.get("role") == "system" for m in api_messages)
    if not has_system:
        api_messages.insert(0, {"role": "system", "content": system_prompt})
    else:
        # Append system prompt to the existing system message
        for m in api_messages:
            if m.get("role") == "system":
                m["content"] = m["content"] + "\n\n" + system_prompt
                break

    # Read admin-configured generation parameters
    cfg_max_tokens = await crud.get_config_json(db, "chat.max_tokens", 16384)
    cfg_temperature = await crud.get_config_json(db, "chat.temperature", None)
    cfg_think = await crud.get_config_json(db, "chat.think", None)

    # Build canonical request
    try:
        request_data = {
            "model": model,
            "messages": api_messages,
            "stream": stream,
            "max_tokens": cfg_max_tokens,
        }
        if cfg_temperature is not None:
            request_data["temperature"] = cfg_temperature
        # Per-request think/reasoning_effort from client overrides admin default
        think = body.get("think")
        reasoning_effort = body.get("reasoning_effort")
        if think is not None:
            request_data["think"] = think
        elif cfg_think is not None:
            request_data["think"] = cfg_think
        if reasoning_effort is not None:
            request_data["reasoning_effort"] = reasoning_effort

        canonical = OpenAIInTranslator.translate_chat_request(request_data)
    except Exception as e:
        return JSONResponse({"error": f"Invalid request: {e}"}, status_code=400)

    # Inline DLP prompt gate (no-op unless blocking or redacting is on). Before
    # the web search, which sends the question to an outside service. Without
    # the system prompt: it is the site's own text, a help desk's number say.
    conversation = canonical.model_copy(
        update={"messages": [m for m in canonical.messages if m.role != MessageRole.SYSTEM]}
    )
    try:
        await service.enforce_prompt_dlp(
            conversation, user, api_key, request, endpoint="/chat/api/completions"
        )
    except DlpBlockedError as e:
        # Every turn sends the whole conversation, so a blocked message left in
        # it would block all the later ones. One that is not the cause stays.
        own = _build_llm_messages(
            [m for m in messages if m.id == user_msg.id],
            model_supports_multimodal=model_supports_multimodal,
        )
        action = await evaluate_prompt_inline(db, extract_scannable_text(messages=own))
        if action and action.block:
            await chat_crud.delete_message(db, user_msg.id)
            if titled:
                conv.title = "New Chat"
            await db.commit()
            advice = "The message was removed from this conversation."
        else:
            advice = "It is in an earlier message or answer of this conversation: start a new chat."
        return JSONResponse({"error": f"{e.client_message()} {advice}"}, status_code=422)

    # Web search: if enabled, search and inject results into system message
    if body.get("web_search") and content:
        try:
            settings = get_settings()
            from backend.app.db.models import WebSearchSource

            search_results = await brave_web_search(
                service.redact_for_search(content),
                num_results=settings.brave_search_max_results,
                source=WebSearchSource.CHAT_UI.value,
                user_id=getattr(user, "id", None),
                api_key_id=getattr(api_key, "id", None),
                client_ip=get_client_ip(request),
            )
            search_context = format_search_results(search_results)
            if search_context:
                for m in canonical.messages:
                    if m.role == MessageRole.SYSTEM:
                        m.content = f"{m.content}\n\n{search_context}"
                        break
        except Exception:
            logger.warning("Web search injection failed, proceeding without", exc_info=True)

    if canonical.stream:
        # We need to capture the full response to save as assistant message
        async def generate():
            full_content = ""
            normalized = ""
            try:
                async for chunk in service.stream_chat_completion(
                    canonical, user, api_key, request, skip_quota_check=True
                ):
                    # Parse chunk to capture content
                    if isinstance(chunk, bytes):
                        chunk_str = chunk.decode("utf-8", errors="replace")
                    else:
                        chunk_str = chunk

                    # Extract content from SSE data for saving
                    for line in chunk_str.split("\n"):
                        line = line.strip()
                        if line.startswith("data: ") and line != "data: [DONE]":
                            try:
                                parsed = json.loads(line[6:])
                                delta = parsed.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                if delta:
                                    full_content += delta
                            except (json.JSONDecodeError, IndexError, KeyError):
                                pass

                    yield chunk

                # Stream finished normally — normalize and send to client
                # so it can re-render with proper LaTeX delimiters.
                normalized = normalize_latex(full_content) if full_content else ""
                if normalized and normalized != full_content:
                    final_event = "data: " + json.dumps({
                        "normalized_content": normalized
                    }) + "\n\n"
                    yield final_event.encode()

            except HTTPException as e:
                detail = e.detail if isinstance(e.detail, str) else json.dumps(e.detail)
                error_data = "data: " + json.dumps({"error": detail}) + "\n\n"
                yield error_data.encode()
                yield b"data: [DONE]\n\n"
            except Exception as e:
                logger.exception("chat_stream_error", error=str(e))
                error_data = "data: " + json.dumps({"error": "Internal server error"}) + "\n\n"
                yield error_data.encode()
                yield b"data: [DONE]\n\n"
            finally:
                # Save assistant message using an independent DB session,
                # shielded from ASGI cancellation.  When the client finishes
                # reading the stream, uvicorn may cancel the task — we must
                # protect the DB write from that.
                if full_content:
                    saved = normalized or normalize_latex(full_content)
                    try:
                        await asyncio.shield(_save_assistant_message(
                            conversation_id, saved
                        ))
                    except asyncio.CancelledError:
                        pass
                    except Exception as e:
                        logger.warning("failed_to_save_assistant_message", error=str(e))

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        try:
            result = await service.chat_completion(
                canonical, user, api_key, request, skip_quota_check=True
            )
            # Save assistant message
            assistant_content = ""
            try:
                choices = result.get("choices", [])
                if choices:
                    assistant_content = choices[0].get("message", {}).get("content", "")
            except (KeyError, IndexError):
                pass

            if assistant_content:
                # Normalize LaTeX before saving and returning
                assistant_content = normalize_latex(assistant_content)
                result["choices"][0]["message"]["content"] = assistant_content
                await chat_crud.create_message(db, conversation_id, "assistant", assistant_content)
                await db.commit()

            return JSONResponse(result)
        except DlpBlockedError as e:  # the answer, not the question
            return JSONResponse({"error": e.client_message()}, status_code=422)
        except HTTPException as e:
            detail = e.detail if isinstance(e.detail, str) else json.dumps(e.detail)
            return JSONResponse({"error": detail}, status_code=e.status_code)
        except Exception as e:
            logger.exception("chat_completion_error", error=str(e))
            return JSONResponse({"error": "Internal server error"}, status_code=500)


# ---------------------------------------------------------------------------
# TTS / STT proxy endpoints
# ---------------------------------------------------------------------------

def _strip_markdown_for_tts(text: str) -> str:
    """Strip markdown artifacts that shouldn't be read aloud."""
    # Remove code blocks
    text = re.sub(r"```[\s\S]*?```", "", text)
    # Remove inline code
    text = re.sub(r"`[^`]+`", "", text)
    # Remove image references
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    # Convert links to just their text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove bold/italic markers
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", text)
    # Remove heading markers
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Collapse whitespace
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


@chat_router.post("/chat/api/tts")
async def chat_tts_proxy(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Read text aloud. Scheduled and recorded like /v1/audio/speech, but not
    counted toward the person's limits or quota: the page sends one request per
    sentence of an answer that was counted already."""
    user, api_key = await _get_chat_user(request, db)
    user_id = user.id

    tts_enabled = await crud.get_config_json(db, "voice.tts_enabled", False)
    if not tts_enabled:
        raise HTTPException(status_code=404, detail="TTS is not enabled")

    body = await request.json()
    text = body.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="No text provided")

    # Strip markdown artifacts
    text = _strip_markdown_for_tts(text)
    if not text:
        raise HTTPException(status_code=400, detail="No speakable text after cleanup")

    tts_voice = (
        body.get("voice")
        or await crud.get_config_json(db, f"user.{user_id}.tts_voice", None)
        or await crud.get_config_json(db, "voice_api.default_voice", None)
        or await crud.get_config_json(db, "voice.tts_voice", "af_heart")
    )
    tts_speed = (
        await crud.get_config_json(db, f"user.{user_id}.tts_speed", None)
        or await crud.get_config_json(db, "voice.tts_speed", 1.0)
    )
    tts_provider = await crud.get_config_json(db, "voice.tts_provider", "kokoro")

    try:
        return await speech.speak(
            db, user=user, api_key=api_key, http_request=request, endpoint="/chat/api/tts", billed=False,
            payload={
                # OpenedAI Speech lists its models under OpenAI's names.
                "model": real_model_name("tts-1" if tts_provider == "openedai" else tts_provider),
                "input": text,
                "voice": tts_voice,
                "speed": tts_speed,
                "response_format": "mp3",
            },
        )
    except speech.UnknownModel as e:
        logger.warning("chat_tts_unknown_model", model=str(e))
        raise HTTPException(status_code=502, detail="No TTS server has the configured model") from None


@chat_router.post("/chat/api/stt")
async def chat_stt_proxy(
    request: Request,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Dictation. Scheduled and recorded like /v1/audio/transcriptions, but not
    counted toward the person's limits or quota."""
    user, api_key = await _get_chat_user(request, db)

    stt_enabled = await crud.get_config_json(db, "voice.stt_enabled", False)
    if not stt_enabled:
        raise HTTPException(status_code=404, detail="STT is not enabled")

    stt_model = real_model_name(await crud.get_config_json(db, "voice.stt_model", None) or "whisper-large-v3-turbo")
    audio_data = await file.read()

    try:
        resp = await speech.transcribe(
            db, user=user, api_key=api_key, http_request=request, endpoint="/chat/api/stt", billed=False,
            file=(file.filename or "audio.webm", audio_data, file.content_type or "application/octet-stream"),
            data={"model": stt_model}, default=stt_model, timeout=120.0,
        )
    except speech.UnknownModel as e:
        logger.warning("chat_stt_unknown_model", model=str(e))
        raise HTTPException(status_code=502, detail="No STT server has the configured model") from None
    return JSONResponse({"text": resp.json().get("text", "")})
