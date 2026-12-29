############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_ocr_optional_libreoffice.py: OCR with and without LibreOffice
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""LibreOffice is optional at install time (GitHub issue #66).

MindRouter uses LibreOffice for one job: laying Office documents (DOCX,
PPTX, XLSX, DOC, PPT, XLS) out into PDF pages so /v1/ocr and /v1/ocrmd can
read them as page images. The Dockerfile build argument INSTALL_LIBREOFFICE
(default true) leaves it out for a much smaller image. These tests pin both
modes:

- With LibreOffice, Office documents are converted and read exactly as
  before (the same binary, the same convert-then-PDF pipeline).
- Without it, images and PDFs are unaffected, and an Office upload is
  refused with 415 and a plain message before the upload is read, the quota
  is charged, the model is looked up or a document slot is taken. Before
  this change it was admitted, charged one request, and failed deep in the
  pipeline with a 501.
- The admin OCR page, the documentation and landing pages say which mode
  the installation is in, and the admin page is actually served again (its
  route decorator sat on a helper from 2026-09-23 on, so GET answered 422).
- The Dockerfile and both compose files carry the build argument, and the
  Dockerfile's package selection is exercised with apt-get stubbed out
  (images are never built on a laptop).

The endpoint tests call the handlers directly with the OCR service,
registry and quota check stubbed, like test_ocr_load_guard.py.
"""

import asyncio
import io
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import yaml
from jinja2 import Environment, FileSystemLoader

REPO_ROOT = Path(__file__).resolve().parents[4]
_TPL = REPO_ROOT / "backend/app/dashboard/templates"
_FIXTURE_PDF = REPO_ROOT / "backend/app/tests/unit/fixtures/test_ocr.pdf"

_OFFICE = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ("report.docx", ".docx"),
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ("slides.pptx", ".pptx"),
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ("budget.xlsx", ".xlsx"),
    "application/msword": ("old.doc", ".doc"),
    "application/vnd.ms-powerpoint": ("old.ppt", ".ppt"),
    "application/vnd.ms-excel": ("old.xls", ".xls"),
}


@pytest.fixture
def ocr():
    import backend.app.services.ocr as ocr_mod
    return ocr_mod


@pytest.fixture
def api():
    import backend.app.api.v1_openai as api_mod
    return api_mod


# --------------------------------------------------------------------------
# Helpers in the OCR service
# --------------------------------------------------------------------------


@pytest.mark.parametrize("found, expected", [
    ({"libreoffice": "/usr/bin/libreoffice", "soffice": "/usr/bin/soffice"}, "/usr/bin/libreoffice"),
    ({"soffice": "/opt/lo/program/soffice"}, "/opt/lo/program/soffice"),
    ({}, None),
])
def test_libreoffice_is_found_on_path(ocr, monkeypatch, found, expected):
    monkeypatch.setattr(ocr.shutil, "which", lambda name: found.get(name))
    assert ocr.libreoffice_path() == expected
    assert ocr.office_ocr_available() is (expected is not None)


@pytest.mark.parametrize("content_type, filename, expected", [
    *[(ct, name, sfx) for ct, (name, sfx) in _OFFICE.items()],
    # A generic type falls back to the extension, any case.
    ("application/octet-stream", "Quarterly.DOCX", ".docx"),
    ("application/octet-stream", "deck.pptx", ".pptx"),
    # A PDF or an image is never an Office document, whatever its name.
    ("application/pdf", "scan.docx", None),
    ("image/png", "budget.xlsx", None),
    ("text/plain", "notes.txt", None),
    ("application/octet-stream", "", None),
    ("application/octet-stream", None, None),
])
def test_office_suffix(ocr, content_type, filename, expected):
    assert ocr.office_suffix(content_type, filename) == expected


def test_every_office_upload_the_endpoints_accept_is_an_office_type(ocr, api):
    # The endpoints refuse Office uploads by `content_type in OFFICE_TYPES`;
    # that only covers them all if every allowed type is an image, a PDF or
    # in OFFICE_TYPES, and every Office extension resolves to one.
    assert set(ocr.OFFICE_TYPES) <= api._OCR_ALLOWED_TYPES
    for ct in api._OCR_ALLOWED_TYPES:
        assert ct.startswith("image/") or ct == "application/pdf" or ct in ocr.OFFICE_TYPES, ct
    for ext, ct in api._OCR_EXT_MAP.items():
        if ext in ocr.OFFICE_EXTENSIONS:
            assert ocr.OFFICE_TYPES[ct] == ext


def test_supported_formats_says_what_this_server_reads(ocr):
    with_lo = ocr.supported_formats(True)
    without = ocr.supported_formats(False)
    assert "PDF" in with_lo and "DOCX" in with_lo and "XLS)" in with_lo
    assert "PDF" in without and "need LibreOffice" in without
    assert "(DOCX" not in without


def test_the_refusal_message_says_what_to_do(ocr):
    msg = ocr.OFFICE_UNAVAILABLE_MESSAGE
    assert "LibreOffice" in msg and "PDF" in msg
    for fmt in ("DOCX", "PPTX", "XLSX", "DOC", "PPT", "XLS"):
        assert fmt in msg
    err = ocr.OfficeConversionUnavailable()
    assert isinstance(err, RuntimeError) and str(err) == msg


# --------------------------------------------------------------------------
# Conversion and the pipeline
# --------------------------------------------------------------------------


async def test_without_libreoffice_conversion_fails_at_once_without_a_slot(ocr, monkeypatch):
    # Every conversion slot is busy; a call that waited for one would hang.
    monkeypatch.setattr(ocr, "libreoffice_path", lambda: None)
    limiter = ocr._conversions
    saved = limiter._limit
    limiter.set_limit(1)
    try:
        async with limiter:
            with pytest.raises(ocr.OfficeConversionUnavailable) as info:
                await asyncio.wait_for(ocr._office_to_pdf(b"PK\x03\x04", ".docx"), 2)
        assert str(info.value) == ocr.OFFICE_UNAVAILABLE_MESSAGE
        assert limiter._active == 0
    finally:
        limiter.set_limit(saved)


class _FakeProc:
    def __init__(self, outdir, returncode=0):
        self._outdir, self.returncode = outdir, returncode

    async def communicate(self):
        (Path(self._outdir) / "input.pdf").write_bytes(b"%PDF-1.4 converted")
        return b"", b""


async def test_with_libreoffice_conversion_runs_that_binary(ocr, monkeypatch):
    calls = []

    async def fake_exec(*args, **kwargs):
        calls.append(args)
        return _FakeProc(args[args.index("--outdir") + 1])

    monkeypatch.setattr(ocr, "libreoffice_path", lambda: "/opt/lo/program/soffice")
    monkeypatch.setattr(ocr.asyncio, "create_subprocess_exec", fake_exec)
    pdf = await ocr._office_to_pdf(b"PK\x03\x04", ".pptx")
    assert pdf == b"%PDF-1.4 converted"
    (args,) = calls
    assert args[0] == "/opt/lo/program/soffice"
    assert "--headless" in args and args[args.index("--convert-to") + 1] == "pdf"
    assert args[-1].endswith("input.pptx")
    assert ocr._conversions._active == 0


_PIPELINE_ARGS = {
    "model": "dots.MOCR", "output_format": "markdown", "chunk_size": 6, "overlap": 2, "dpi": 72,
    "ocr_config": {"max_pages": 200, "max_concurrent_chunks": 4, "prompt_ocrmd": "x"},
    "user": None, "api_key": None, "http_request": None,
}


@pytest.fixture
def registry_stub():
    reg = SimpleNamespace(resolve_alias=lambda m: (m, None))
    with patch("backend.app.core.telemetry.registry.get_registry", lambda: reg):
        yield reg


async def test_without_libreoffice_an_office_document_fails_before_any_chunk(ocr, monkeypatch, registry_stub):
    sent = []

    async def fake_chunk(*a, **k):
        sent.append(a)

    monkeypatch.setattr(ocr, "libreoffice_path", lambda: None)
    monkeypatch.setattr(ocr, "ocr_chunk", fake_chunk)
    ct = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    with pytest.raises(ocr.OfficeConversionUnavailable):
        await ocr.perform_ocr(file_bytes=b"PK\x03\x04", content_type=ct,
                              filename="report.docx", **_PIPELINE_ARGS)
    assert sent == []


@pytest.mark.parametrize("content_type", [
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.ms-excel",
])
async def test_with_libreoffice_an_office_document_is_converted_then_read_as_a_pdf(
        ocr, monkeypatch, registry_stub, content_type):
    pdf = _FIXTURE_PDF.read_bytes()
    to_pdf = AsyncMock(return_value=pdf)
    pipelined = AsyncMock(return_value={"content": "ok"})
    monkeypatch.setattr(ocr, "_office_to_pdf", to_pdf)
    monkeypatch.setattr(ocr, "_perform_ocr_pipelined", pipelined)
    name, suffix = _OFFICE[content_type]
    result = await ocr.perform_ocr(file_bytes=b"office bytes", content_type=content_type,
                                   filename=name, **_PIPELINE_ARGS)
    assert result == {"content": "ok"}
    to_pdf.assert_awaited_once_with(b"office bytes", suffix)
    assert pipelined.await_args.args[0] == pdf


async def test_a_pdf_never_touches_libreoffice(ocr, monkeypatch, registry_stub):
    to_pdf = AsyncMock()
    pipelined = AsyncMock(return_value={"content": "ok"})
    monkeypatch.setattr(ocr, "libreoffice_path", lambda: None)
    monkeypatch.setattr(ocr, "_office_to_pdf", to_pdf)
    monkeypatch.setattr(ocr, "_perform_ocr_pipelined", pipelined)
    await ocr.perform_ocr(file_bytes=b"%PDF", content_type="application/pdf",
                          filename="scan.docx", **_PIPELINE_ARGS)
    to_pdf.assert_not_awaited()
    pipelined.assert_awaited_once()


def _real_libreoffice():
    import shutil
    return shutil.which("libreoffice") or shutil.which("soffice")


@pytest.mark.skipif(not _real_libreoffice(), reason="LibreOffice is not installed here")
async def test_a_real_docx_converts_to_a_readable_pdf(ocr):
    # Runs wherever LibreOffice exists (the default image): the conversion
    # Office OCR has always used, end to end.
    import docx

    doc = docx.Document()
    doc.add_heading("Quarterly report", 1)
    doc.add_paragraph("Revenue grew in every region.")
    buf = io.BytesIO()
    doc.save(buf)
    pdf = await ocr._office_to_pdf(buf.getvalue(), ".docx")
    assert pdf.startswith(b"%PDF")
    assert await ocr._pdf_page_count(pdf) >= 1


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------


class _Upload:
    def __init__(self, filename, content_type, data=b"PK\x03\x04 document"):
        self.filename, self.content_type, self._data = filename, content_type, data
        self.reads = 0

    async def read(self):
        self.reads += 1
        return self._data


_CONFIG = {"enabled": True, "model": "dots.MOCR", "chunk_size": 4, "overlap": 1,
           "dpi": 150, "max_file_size_mb": 10, "prompt_ocr": "p", "prompt_ocrmd": "q"}
_RESULT = {"content": "# text", "format": "markdown", "pages": 1, "chunks_processed": 1,
           "usage": {"total_tokens": 3}}


async def _call(api, handler_name, upload, *, libreoffice, perform=None):
    """Run one handler. Returns (outcome, record): outcome is the response,
    or the HTTPException /v1/ocr raised."""
    from fastapi import HTTPException

    record = {"quota": 0}

    class Svc:
        def __init__(self, db):
            pass

        async def _check_quota(self, user, api_key, check_rpm=True, model=None):
            record["quota"] += 1

    perform = perform or AsyncMock(return_value=dict(_RESULT))
    availability = AsyncMock(return_value=api.AVAILABLE)
    db = SimpleNamespace(commit=AsyncMock())
    form = {"model": None, "chunk_size": None, "overlap": None, "dpi": None}
    if handler_name == "ocr":
        form["output_format"] = "markdown"
    with (
        patch("backend.app.services.ocr.get_ocr_config", AsyncMock(return_value=dict(_CONFIG))),
        patch("backend.app.services.ocr.perform_ocr", perform),
        patch("backend.app.services.ocr.libreoffice_path", lambda: libreoffice),
        patch.object(api, "get_registry", lambda: SimpleNamespace(resolve_alias=lambda m: (m, None))),
        patch.object(api, "model_availability", availability),
        patch.object(api, "bind_request_context"),
        patch.object(api, "InferenceService", Svc),
    ):
        try:
            outcome = await getattr(api, handler_name)(
                request=SimpleNamespace(), file=upload, db=db,
                auth=(SimpleNamespace(id=1), SimpleNamespace(id=2)), **form)
        except HTTPException as e:
            outcome = e
    record.update(perform=perform, availability=availability, commit=db.commit, reads=upload.reads)
    return outcome, record


def _status_and_text(outcome):
    from fastapi import HTTPException

    if isinstance(outcome, HTTPException):
        return outcome.status_code, str(outcome.detail)
    if isinstance(outcome, dict):
        return 200, outcome["content"]
    return outcome.status_code, outcome.body.decode()


_LO = "/usr/bin/libreoffice"
_OFFICE_UPLOADS = [(name, ct) for ct, (name, _) in _OFFICE.items()] + [
    ("deck.pptx", "application/octet-stream"),   # resolved by extension
]


@pytest.mark.parametrize("handler_name", ["ocr", "ocrmd"])
@pytest.mark.parametrize("filename, content_type", _OFFICE_UPLOADS)
async def test_without_libreoffice_an_office_upload_is_415_before_any_work(
        api, ocr, handler_name, filename, content_type):
    outcome, rec = await _call(api, handler_name, _Upload(filename, content_type), libreoffice=None)
    code, text = _status_and_text(outcome)
    assert code == 415
    assert text == ocr.OFFICE_UNAVAILABLE_MESSAGE
    # Refused up front: nothing read, charged, looked up, admitted or committed.
    assert rec["reads"] == 0
    assert rec["quota"] == 0
    rec["availability"].assert_not_awaited()
    rec["perform"].assert_not_awaited()
    rec["commit"].assert_not_awaited()


@pytest.mark.parametrize("handler_name", ["ocr", "ocrmd"])
@pytest.mark.parametrize("filename, content_type", _OFFICE_UPLOADS)
async def test_with_libreoffice_an_office_upload_is_read_as_before(
        api, handler_name, filename, content_type):
    outcome, rec = await _call(api, handler_name, _Upload(filename, content_type), libreoffice=_LO)
    code, text = _status_and_text(outcome)
    assert code == 200 and text == _RESULT["content"]
    assert rec["reads"] == 1 and rec["quota"] == 1
    rec["perform"].assert_awaited_once()
    sent_type = rec["perform"].await_args.kwargs["content_type"]
    expected = content_type if content_type != "application/octet-stream" else \
        "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    assert sent_type == expected


@pytest.mark.parametrize("handler_name", ["ocr", "ocrmd"])
@pytest.mark.parametrize("filename, content_type", [
    ("scan.png", "image/png"),
    ("paper.pdf", "application/pdf"),
    ("fax.tiff", "application/octet-stream"),
])
async def test_without_libreoffice_images_and_pdfs_still_work(api, handler_name, filename, content_type):
    outcome, rec = await _call(api, handler_name, _Upload(filename, content_type), libreoffice=None)
    code, text = _status_and_text(outcome)
    assert code == 200 and text == _RESULT["content"]
    rec["perform"].assert_awaited_once()


@pytest.mark.parametrize("handler_name", ["ocr", "ocrmd"])
async def test_libreoffice_gone_mid_request_is_still_415(api, ocr, handler_name):
    # The backstop: present at the check, missing by the conversion.
    perform = AsyncMock(side_effect=ocr.OfficeConversionUnavailable())
    upload = _Upload("report.docx", next(iter(_OFFICE)))
    outcome, _ = await _call(api, handler_name, upload, libreoffice=_LO, perform=perform)
    assert _status_and_text(outcome) == (415, ocr.OFFICE_UNAVAILABLE_MESSAGE)


@pytest.mark.parametrize("handler_name", ["ocr", "ocrmd"])
async def test_other_conversion_failures_keep_their_501(api, handler_name):
    perform = AsyncMock(side_effect=RuntimeError("LibreOffice conversion timed out"))
    upload = _Upload("report.docx", next(iter(_OFFICE)))
    outcome, _ = await _call(api, handler_name, upload, libreoffice=_LO, perform=perform)
    assert _status_and_text(outcome) == (501, "LibreOffice conversion timed out")


@pytest.mark.parametrize("handler_name", ["ocr", "ocrmd"])
@pytest.mark.parametrize("libreoffice, says, never", [
    (_LO, "Office documents (DOCX", "need LibreOffice"),
    (None, "need LibreOffice", "(DOCX"),
])
async def test_an_unsupported_type_lists_what_this_server_reads(api, handler_name, libreoffice, says, never):
    outcome, rec = await _call(api, handler_name, _Upload("notes.txt", "text/plain"), libreoffice=libreoffice)
    code, text = _status_and_text(outcome)
    assert code == 400 and "Unsupported file type: text/plain" in text
    assert says in text and never not in text
    rec["perform"].assert_not_awaited()


# --------------------------------------------------------------------------
# Pages: admin status, documentation, landing page
# --------------------------------------------------------------------------


def _fragment(template, start, end):
    env = Environment(loader=FileSystemLoader(str(_TPL)), autoescape=True)
    src = (_TPL / template).read_text()
    i = src.index(start)
    return env.from_string(src[i:src.index(end, i)])


def _text(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


def test_admin_page_shows_whether_office_documents_are_available():
    frag = _fragment("admin/ocr_config.html", "{% if libreoffice_path %}", "{% if success %}")
    on = _text(frag.render(libreoffice_path="/usr/bin/libreoffice"))
    off = _text(frag.render(libreoffice_path=None))
    assert "Office documents: available." in on and "/usr/bin/libreoffice" in on
    assert "Office documents: not available." in off
    assert "INSTALL_LIBREOFFICE=false" in off and "415" in off


def test_documentation_lists_formats_with_and_without_libreoffice():
    frag = _fragment("public/documentation.html", '<h4 id="ocr-formats">', "<h4>How It Works</h4>")
    always = _text(frag.render())
    for words in ("With LibreOffice (default install)", "Without LibreOffice",
                  "DOCX, PPTX, XLSX, and the older DOC, PPT, XLS", "415 Unsupported Media Type",
                  "PNG, JPEG, WebP, GIF, TIFF, BMP"):
        assert words in always, words
    # Unknown (a context without the flag): no claim about this server.
    assert "On this server" not in always
    on = _text(frag.render(office_ocr_available=True))
    off = _text(frag.render(office_ocr_available=False))
    assert "On this server: Office documents are supported" in on
    assert "Office documents are not supported" in off and "PDF instead" in off


def test_landing_page_only_advertises_office_ocr_where_it_works():
    frag = _fragment("public/index.html", "{% set _office_ocr", "Overlapping chunks")
    assert "DOCX" in _text(frag.render(office_ocr_available=True))
    assert "DOCX" in _text(frag.render())  # unchanged when the flag is absent
    off = _text(frag.render(office_ocr_available=False))
    assert "DOCX" not in off and "Office documents" not in off and "PDF" in off


# --------------------------------------------------------------------------
# Image build: Dockerfile and compose
# --------------------------------------------------------------------------

_LIBREOFFICE_PACKAGES = ("libreoffice-core", "libreoffice-writer", "libreoffice-calc", "libreoffice-impress")


def _runtime_stage():
    text = (REPO_ROOT / "Dockerfile").read_text()
    return text[text.index("\nFROM ubuntu:24.04\n"):]


def _package_step():
    """The runtime stage's apt step as one shell command line."""
    stage = _runtime_stage()
    start = stage.index("RUN case \"$INSTALL_LIBREOFFICE\"")
    lines = []
    for line in stage[start:].splitlines():
        lines.append(line.rstrip().removesuffix("\\"))
        if not line.rstrip().endswith("\\"):
            break
    return " ".join(lines).removeprefix("RUN ")


def test_dockerfile_makes_libreoffice_a_build_option_defaulting_to_true():
    stage = _runtime_stage()
    assert "\nARG INSTALL_LIBREOFFICE=true\n" in stage
    assert stage.index("ARG INSTALL_LIBREOFFICE") < stage.index("RUN case \"$INSTALL_LIBREOFFICE\"")
    step = _package_step()
    # The packages appear only in the `true` arm of the case.
    true_arm = step[step.index("true)"):step.index(";;")]
    for pkg in _LIBREOFFICE_PACKAGES:
        assert step.count(pkg) == 1 and pkg in true_arm, pkg


def _apt_installs(value):
    """Run the Dockerfile's apt step with apt-get and rm stubbed out; return
    (exit status, packages apt-get install was asked for, stderr)."""
    script = (
        'apt-get() { if [ "$1" = install ]; then shift; echo "$@"; fi; }\n'
        'rm() { :; }\n'
        + _package_step()
    )
    proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                          env={"INSTALL_LIBREOFFICE": value, "PATH": "/usr/bin:/bin"})
    words = proc.stdout.split()
    return proc.returncode, [w for w in words if not w.startswith("-")], proc.stderr


def test_dockerfile_installs_libreoffice_when_true():
    status, pkgs, _ = _apt_installs("true")
    assert status == 0
    for pkg in _LIBREOFFICE_PACKAGES + ("poppler-utils", "fonts-liberation", "python3.12"):
        assert pkg in pkgs, pkg


def test_dockerfile_leaves_libreoffice_out_when_false():
    status, pkgs, _ = _apt_installs("false")
    assert status == 0
    assert not [p for p in pkgs if p.startswith("libreoffice")]
    # PDF rendering and its fonts stay: PDFs are read either way.
    for pkg in ("poppler-utils", "fonts-liberation", "python3.12", "curl", "ca-certificates"):
        assert pkg in pkgs, pkg


@pytest.mark.parametrize("value", ["", "no", "False", "1"])
def test_dockerfile_fails_on_anything_but_true_or_false(value):
    status, pkgs, err = _apt_installs(value)
    assert status != 0 and pkgs == []
    assert "INSTALL_LIBREOFFICE must be true or false" in err


@pytest.mark.parametrize("compose, services", [
    ("docker-compose.yml", ("app",)),
    ("docker-compose.prod.yml", ("app",)),
])
def test_compose_passes_the_build_argument_through(compose, services):
    spec = yaml.safe_load((REPO_ROOT / compose).read_text())
    for name in services:
        build = spec["services"][name]["build"]
        assert build["dockerfile"] == "Dockerfile"
        assert build["args"]["INSTALL_LIBREOFFICE"] == "${INSTALL_LIBREOFFICE:-true}", (compose, name)


def test_env_examples_document_the_build_option():
    dev = (REPO_ROOT / ".env.example").read_text()
    prod = (REPO_ROOT / ".env.prod.example").read_text()
    assert "\nINSTALL_LIBREOFFICE=true\n" in dev
    # The production example is copied to .env, which Compose reads for build
    # arguments, so it sets the option like the dev example does.
    assert re.search(r"^INSTALL_LIBREOFFICE=true$", prod, re.M)


def test_install_guides_offer_the_choice_before_the_build():
    # The choice is made while configuring, not discovered after building.
    guide = (REPO_ROOT / "deploy/DEPLOYMENT.md").read_text()
    step3, step4 = guide.index("## Step 3: Configure Environment"), guide.index("## Step 4:")
    choice = guide.index("**Choose: with or without LibreOffice.**")
    assert step3 < choice < step4
    # .env starts as a copy of .env.prod.example, which already sets the
    # option, so the guide edits that line rather than appending a second one.
    assert "sed -i 's/^INSTALL_LIBREOFFICE=.*/INSTALL_LIBREOFFICE=false/' .env" in guide[choice:step4]
    for words in ("Yes | Yes", "415", "worthwhile trade", "**build** setting"):
        assert words in guide[choice:step4], words
    readme = (REPO_ROOT / "README.md").read_text()
    quick = readme.index("### Running with Docker Compose")
    assert quick < readme.index("INSTALL_LIBREOFFICE=false", quick) < readme.index("docker compose up --build", quick)
    assert "INSTALL_LIBREOFFICE=false" in (REPO_ROOT / "Makefile").read_text()
