############################################################
#
# mindrouter - unit tests for the extraction API (System One:
# Extract): services/extract, api/extract_api, the System One
# DLP layer (services/systemone_dlp) on both /v1/systemone and
# /v1/systemone/extract, the DLP worker's in-memory text items,
# and the `extract` backend engine (migration 092).
#
# No network, no model: the extraction server is replaced by
# fakes, httpx by a MockTransport.
#
############################################################

"""Unit tests for the extraction API and System One DLP."""

import asyncio
import base64
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

import backend.app.api.decisions_api as decisions_api
import backend.app.api.extract_api as api
from backend.app.core.scheduler.upstream_dispatch import DirectServer, ServerPlan
from backend.app.services import extract as pkg
from backend.app.services import systemone_audit as saudit
from backend.app.services import systemone_dlp as sdlp
from backend.app.services.decisions import upstream as dec_up
from backend.app.services.decisions.systemone import SystemOneValidationError
from backend.app.services.extract import ExtractBackendError
from backend.app.services.extract import upstream as up
from backend.app.services.extract import wire as w

_APP = Path(__file__).resolve().parents[2]
_REPO = _APP.parents[1]

SECRET = "Northwind Supply"
STATE = "Invoice from Northwind Supply. Issued 2026-09-02. Items: Pens; Paper. Total: $1080.00."
BODY = {"state": STATE, "fields": {"vendor": {"type": "text", "instructions": "The invoice vendor."},
                                   "total": {"type": "number", "decimals": 2}}}


@pytest.fixture(autouse=True)
def audit_policy(tmp_path, monkeypatch):
    """The audit policy System One follows, as on prod (prompts and responses
    kept), with media written under the test's own directory."""
    policy = SimpleNamespace(audit_log_enabled=True, audit_log_prompts=True, audit_log_responses=True,
                             artifact_storage_path=str(tmp_path))
    monkeypatch.setattr(saudit, "_settings", lambda: policy)
    return policy


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _png(size=(8, 8)) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, "red").save(buffer, format="PNG")
    return buffer.getvalue()


def _png_url(size=(8, 8)) -> str:
    return "data:image/png;base64," + base64.b64encode(_png(size)).decode()


def _pdf(text="Hello") -> bytes:
    """A one-page PDF whose text layer says ``text``."""
    stream = ("BT /F1 12 Tf 20 100 Td (%s) Tj ET" % text).encode()
    objs = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n" % len(stream) + stream + b"\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def _pdf_url(text="Hello") -> str:
    return "data:application/pdf;base64," + base64.b64encode(_pdf(text)).decode()


def _pdf_pages(n: int) -> bytes:
    """An ``n``-page PDF (empty pages)."""
    objs = [b"<</Type/Catalog/Pages 2 0 R>>",
            b"<</Type/Pages/Kids[" + b" ".join(b"%d 0 R" % (3 + i) for i in range(n)) + b"]/Count %d>>" % n]
    objs += [b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]>>"] * n
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def _pages_url(n: int) -> str:
    return "data:application/pdf;base64," + base64.b64encode(_pdf_pages(n)).decode()


def _validate(body, max_state_chars=262_144, max_fields=64):
    return w.validate_extract(body, max_state_chars=max_state_chars, max_fields=max_fields)


def _loc(excinfo):
    return excinfo.value.detail[0]["loc"]


# --------------------------------------------------------------------------
# 1. the wire
# --------------------------------------------------------------------------

class TestWire:
    def test_a_minimal_request(self):
        wire = _validate(BODY)
        assert wire.state == STATE and list(wire.fields) == ["vendor", "total"]
        assert wire.images == [] and wire.documents == [] and wire.model is None
        assert wire.payload() == {"state": STATE, "fields": BODY["fields"]}

    def test_structured_state_is_rendered_as_json_text(self):
        wire = _validate({**BODY, "state": {"vendor": "Café", "lines": [1, 2]}})
        assert wire.state == '{"vendor": "Café", "lines": [1, 2]}'

    @pytest.mark.parametrize("key", ["questions", "stream", "temperature"])
    def test_unknown_keys_are_refused_as_clairic_does(self, key):
        with pytest.raises(SystemOneValidationError) as e:
            _validate({**BODY, key: 1})
        assert _loc(e) == ["body", key] and e.value.detail[0]["type"] == "extra_forbidden"

    @pytest.mark.parametrize("body", [[], "text", None, 3])
    def test_the_body_must_be_an_object(self, body):
        with pytest.raises(SystemOneValidationError):
            _validate(body)

    @pytest.mark.parametrize("fields", [None, {}, [], "total"])
    def test_fields_are_required(self, fields):
        with pytest.raises(SystemOneValidationError) as e:
            _validate({**BODY, "fields": fields})
        assert _loc(e) == ["body", "fields"]

    def test_field_limits(self):
        many = {f"f{i}": {"type": "text"} for i in range(5)}
        with pytest.raises(SystemOneValidationError):
            _validate({**BODY, "fields": many}, max_fields=4)
        assert len(_validate({**BODY, "fields": many}, max_fields=5).fields) == 5
        huge = {"f": {"type": "text", "instructions": "x" * (w.MAX_FIELDS_CHARS + 1)}}
        with pytest.raises(SystemOneValidationError):
            _validate({**BODY, "fields": huge})

    @pytest.mark.parametrize("name", ["1st", "has space", "x" * 65, "", "é"])
    def test_field_names_follow_clairics_rule(self, name):
        with pytest.raises(SystemOneValidationError):
            _validate({**BODY, "fields": {name: {"type": "text"}}})

    @pytest.mark.parametrize("spec", ["text", {"type": "string"}, {"instructions": "no type"}, {"type": None}])
    def test_each_field_needs_a_known_type(self, spec):
        with pytest.raises(SystemOneValidationError):
            _validate({**BODY, "fields": {"f": spec}})

    def test_every_clairic_type_is_accepted(self):
        fields = {f"f_{t}": {"type": t} for t in w.FIELD_TYPES}
        assert len(_validate({**BODY, "fields": fields}).fields) == len(w.FIELD_TYPES)

    def test_state_limits(self):
        with pytest.raises(SystemOneValidationError) as e:
            _validate({**BODY, "state": "x" * 11}, max_state_chars=10)
        assert _loc(e) == ["body", "state"]
        with pytest.raises(SystemOneValidationError):
            _validate({**BODY, "state": 12})
        with pytest.raises(SystemOneValidationError):
            _validate({**BODY, "state": "   "})          # nothing to read
        assert _validate({**BODY, "state": "", "images": [_png_url()]}).state == ""

    def test_model_must_be_a_string(self):
        with pytest.raises(SystemOneValidationError):
            _validate({**BODY, "model": 7})
        assert _validate({**BODY, "model": "@cf/cloudflare/clairic"}).model == "@cf/cloudflare/clairic"

    def test_images_are_checked_and_rotation_is_kept(self):
        url = _png_url()
        raw = base64.b64encode(_png()).decode()
        wire = _validate({**BODY, "images": [url, {"content_type": "image/png", "base64": raw, "rotation": 90}]})
        assert wire.images[0].startswith("data:image/png;base64,")
        assert wire.images[1] == {"content_type": "image/png", "base64": raw, "rotation": 90}

    @pytest.mark.parametrize("image", [
        "https://example.com/a.png",
        "data:image/png;base64,bm90IGFuIGltYWdl",
        {"content_type": "image/png", "base64": "!!!"},
        {"content_type": "image/png", "base64": "AAAA", "rotation": 45},
        {"content_type": "image/png", "base64": "AAAA", "rotation": True},
    ])
    def test_bad_images_are_refused(self, image):
        with pytest.raises(SystemOneValidationError) as e:
            _validate({**BODY, "images": [image]})
        assert e.value.detail[0]["loc"][1] == "images"

    def test_documents_are_pdfs(self):
        wire = _validate({**BODY, "documents": [_pdf_url("hi"),
                                                {"content_type": "application/pdf",
                                                 "base64": base64.b64encode(_pdf()).decode()}]})
        assert len(wire.documents) == 2 and all(d.startswith("data:application/pdf;base64,") for d in wire.documents)
        assert all(b.startswith(b"%PDF-") for b in wire.document_bytes)
        assert "documents" in wire.payload() and "document_bytes" not in wire.payload()

    @pytest.mark.parametrize("document", [
        "https://example.com/a.pdf",
        "data:application/pdf;base64," + base64.b64encode(b"not a pdf").decode(),
        {"content_type": "text/plain", "base64": base64.b64encode(_pdf()).decode()},
        {"content_type": "application/pdf", "base64": base64.b64encode(_pdf()).decode(), "url": "x"},
        {"content_type": "application/pdf", "base64": "%%%"},
        7,
    ])
    def test_bad_documents_are_refused(self, document):
        with pytest.raises(SystemOneValidationError) as e:
            _validate({**BODY, "documents": [document]})
        assert e.value.detail[0]["loc"][1] == "documents"

    def test_images_and_documents_share_four_slots(self):
        with pytest.raises(SystemOneValidationError):
            _validate({**BODY, "images": [_png_url()] * 3, "documents": [_pdf_url()] * 2})
        assert _validate({**BODY, "images": [_png_url()] * 2, "documents": [_pdf_url()] * 2})

    def test_media_share_eight_mebibytes(self):
        big = b"%PDF-1.4\n" + b"0" * (3 * 1024 * 1024)
        url = "data:application/pdf;base64," + base64.b64encode(big).decode()
        with pytest.raises(SystemOneValidationError) as e:
            _validate({**BODY, "documents": [url, url, url]})
        assert "MiB in total" in e.value.detail[0]["msg"]

    @pytest.mark.parametrize("value,ok", [("2026-11-29", True), ("2026-02-30", False), ("11/29/2026", False),
                                          (20261129, False)])
    def test_reference_date(self, value, ok):
        if ok:
            assert _validate({**BODY, "reference_date": value}).reference_date == value
        else:
            with pytest.raises(SystemOneValidationError):
                _validate({**BODY, "reference_date": value})

    def test_options(self):
        wire = _validate({**BODY, "options": {"include_quantiles": True}})
        assert wire.payload()["options"] == {"include_quantiles": True}
        for bad in ({"include_quantiles": "yes"}, {"diagnostics": True}, ["include_quantiles"]):
            with pytest.raises(SystemOneValidationError):
                _validate({**BODY, "options": bad})

    def test_field_text_is_the_callers_words_not_names_or_types(self):
        fields = {"ssn": {"type": "enum", "instructions": "Pick one", "options": ["alpha", "beta"],
                          "items": {"type": "text"}}}
        assert w.field_text(fields) == ["Pick one", "alpha", "beta"]


# --------------------------------------------------------------------------
# 2. configuration
# --------------------------------------------------------------------------

class TestConfig:
    async def _cfg(self, rows):
        with patch.object(pkg, "_load_settings", AsyncMock(return_value=rows)):
            return await pkg.get_extract_config(MagicMock())

    async def test_defaults_are_off(self):
        cfg = await self._cfg({})
        assert cfg["enabled"] is False and cfg["default_model"] == "clairic" and cfg["upstreams"] == {}
        assert cfg["max_state_chars"] == 262_144 and cfg["max_fields"] == 64 and cfg["backend_concurrency"] == 4
        assert cfg["diagnostics"] is False and cfg["fallbacks"] == {}

    async def test_limits_are_clamped_and_garbage_falls_back(self):
        cfg = await self._cfg({"extract.max_state_chars": 10**9, "extract.max_fields": "lots",
                               "extract.backend_concurrency": 0})
        assert cfg["max_state_chars"] == pkg.MAX_STATE_CHARS and cfg["max_fields"] == 64
        assert cfg["backend_concurrency"] == 1

    async def test_upstreams_and_fallbacks(self):
        servers = {"clairic": {"url": "https://m:8001/", "api_key": "k", "model": "clairic", "images": True},
                   "flash": {"url": "https://n:8001"}, "bad": {"url": "ftp://x"}}
        cfg = await self._cfg({"extract.upstreams": servers,
                               "extract.fallbacks": {"clairic": "flash", "flash": "nowhere"}})
        assert set(cfg["upstreams"]) == {"clairic", "flash"}
        assert cfg["upstreams"]["clairic"].url == "https://m:8001" and cfg["upstreams"]["clairic"].images
        assert cfg["fallbacks"] == {"clairic": "flash"}

    def test_parse_fallbacks(self):
        ok, problems = pkg.parse_fallbacks({"a": "b"}, ["a", "b"])
        assert ok == {"a": "b"} and problems == []
        for raw in ({"a": "a"}, {"a": "z"}, {"z": "a"}, {"a": 1}, ["a"]):
            assert pkg.parse_fallbacks(raw, ["a", "b"])[1]

    @pytest.mark.parametrize("requested,name", [
        (None, "clairic"), ("extract-latest", "clairic"), ("@cf/cloudflare/clairic", "clairic"),
        ("clairic-27b", "clairic"), ("@cf/cloudflare/flash", "flash"), ("other", "other"),
    ])
    def test_resolve_name(self, requested, name):
        cfg = {"default_model": "clairic", "upstreams": {"clairic": 1, "flash": 2}}
        assert pkg.resolve_name(requested, cfg) == name

    def test_parse_extract_upstreams(self):
        good, problems = up.parse_extract_upstreams(
            {"c": {"url": "https://h:8001", "timeout": 300, "documents": True}})
        assert problems == [] and good["c"].documents and good["c"].timeout == 300.0
        for spec in ({"url": "https://h", "timeout": 301}, {"url": "https://h", "images": "yes"},
                     {"url": "https://h", "extra": 1}, {"url": "h"}, {"url": "https://h", "api_key": ""},
                     {"url": "https://h", "model": ""}, "https://h"):
            assert up.parse_extract_upstreams({"c": spec})[1], spec
        assert up.parse_extract_upstreams({"bad name!": {"url": "https://h"}})[1]
        assert up.parse_extract_upstreams([])[1]

    def test_keys_are_masked_for_the_form_and_restored_on_save(self):
        stored = {"c": {"url": "https://h", "api_key": "secret"}}
        masked = dec_up.mask_keys(stored)
        assert masked["c"]["api_key"] == dec_up.KEY_PLACEHOLDER
        restored, problems = dec_up.restore_keys(masked, stored)
        assert restored == stored and problems == []


# --------------------------------------------------------------------------
# 3. the extraction server's reply
# --------------------------------------------------------------------------

def _reply(**over):
    data = {
        "model": "clairic",
        "answers": {
            "vendor": {"type": "text", "value": SECRET, "confidence": 0.999, "p_null": 1e-7, "span": [13, 29],
                       "decoder": "parallel-ar-json-scalar-v1", "raw": '"Northwind Supply"', "tokens": 6,
                       "log_probability": -0.001, "span_method": "unique_literal_match",
                       "grounding_method": "literal_source", "confidence_method": "ar_sequence_probability"},
            "total": {"type": "number", "value": 1080.0, "confidence": 0.99, "p_null": 1e-6, "span": [77, 85]},
        },
        "truncated": False,
        "usage": {"state_tokens": 37, "image_tokens": 0, "schema_tokens": 1601, "input_tokens": 2008,
                  "output_tokens": 31, "passes": 6},
    }
    data.update(over)
    return data


class TestReply:
    def test_a_good_reply(self):
        answer = up.check_reply("clairic", _reply(), ["vendor", "total"])
        assert answer.input_tokens == 2008 and answer.output_tokens == 31 and answer.usage["passes"] == 6
        assert answer.upstream_model == "clairic" and answer.truncated is False and answer.state_text is None

    @pytest.mark.parametrize("change", [
        {"answers": None},
        {"answers": {"vendor": {}}},
        {"answers": {"vendor": "x", "total": {}}},
        {"answers": {"vendor": {"confidence": 1.5}, "total": {}}},
        {"answers": {"vendor": {"p_null": "low"}, "total": {}}},
        {"answers": {"vendor": {"confidences": [0.5, 2]}, "total": {}}},
        {"answers": {"vendor": {"confidences": 0.5}, "total": {}}},
        {"usage": {"input_tokens": -1}},
        {"usage": {"input_tokens": 10**10}},
        {"usage": {"output_tokens": True}},
        {"truncated": "no"},
    ])
    def test_bad_replies_are_502(self, change):
        with pytest.raises(ExtractBackendError) as e:
            up.check_reply("clairic", _reply(**change), ["vendor", "total"])
        assert e.value.status_code == 502

    def test_null_probabilities_are_allowed(self):
        assert up.check_reply("c", _reply(answers={"vendor": {"confidence": None, "confidences": [None, 0.4]},
                                                   "total": {}}), ["vendor", "total"])

    def test_diagnostics_are_stripped_but_values_are_not_touched(self):
        answer = {"type": "object", "value": {"raw": "kept", "tokens": 3}, "decoder": "x", "confidence": 0.9,
                  "p_null_method": "y",
                  "steps": [{"value": 4, "log_probability": -1.0, "median": 4}],
                  "fields": {"inner": {"value": "a", "span_method": "z"}}}
        clean = up.strip_diagnostics(answer)
        assert clean == {"type": "object", "value": {"raw": "kept", "tokens": 3}, "confidence": 0.9,
                         "steps": [{"value": 4, "median": 4}], "fields": {"inner": {"value": "a"}}}
        assert up.strip_diagnostics("not a dict") == "not a dict"

    def test_spans_are_remapped(self):
        mapper = lambda x: None if x == 5 else x + 100   # noqa: E731
        answer = {"span": [1, 2], "spans": [[1, 2], [5, 6], None], "steps": [{"span": [3, 4]}], "value": [1, 2]}
        out = up.remap_spans(answer, mapper)
        assert out["span"] == [101, 102] and out["spans"] == [[101, 102], None, None]
        assert out["steps"] == [{"span": [103, 104]}] and out["value"] == [1, 2]


class TestUpstreamClient:
    UP = up.ExtractUpstream(name="clairic", url="https://m:8001", api_key="k", model="clairic", timeout=5)

    async def _call(self, handler, upstream=None, payload=None):
        real = httpx.AsyncClient

        def client(**kw):
            kw.pop("verify", None)
            return real(transport=httpx.MockTransport(handler), **kw)

        with patch.object(up.httpx, "AsyncClient", side_effect=client):
            return await up.ExtractUpstreamBackend().extract(
                upstream or self.UP, payload or {"state": "s", "fields": BODY["fields"], "model": "anything"},
                ["vendor", "total"])

    async def test_posts_to_v1_extract_with_the_key_and_the_configured_model(self):
        seen = {}

        def handler(request):
            seen["url"], seen["auth"] = str(request.url), request.headers.get("authorization")
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json=_reply())

        answer = await self._call(handler)
        assert seen["url"] == "https://m:8001/v1/extract" and seen["auth"] == "Bearer k"
        assert seen["body"]["model"] == "clairic" and seen["body"]["state"] == "s"
        assert answer.input_tokens == 2008

    async def test_no_model_configured_omits_it(self):
        seen = {}

        def handler(request):
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json=_reply())

        await self._call(handler, upstream=up.ExtractUpstream(name="c", url="https://m"))
        assert "model" not in seen["body"]

    async def test_a_refusal_is_the_callers_422_with_a_fixed_audit_summary(self):
        handler = lambda r: httpx.Response(422, json={"detail": "fields.total: decimals must be 0-6"})  # noqa: E731
        with pytest.raises(SystemOneValidationError) as e:
            await self._call(handler)
        assert "decimals must be 0-6" in e.value.detail[0]["msg"]
        assert "decimals" not in e.value.audit_message and "HTTP 422" in e.value.audit_message

    @pytest.mark.parametrize("code,expected", [(503, 503), (429, 503), (500, 502), (401, 502)])
    async def test_http_errors(self, code, expected):
        with pytest.raises(ExtractBackendError) as e:
            await self._call(lambda r: httpx.Response(code, text="quote of the request"))
        assert e.value.status_code == expected and "quote" not in str(e.value)

    async def test_timeout_is_504_and_unreachable_is_502(self):
        def slow(request):
            raise httpx.ReadTimeout("slow", request=request)

        def down(request):
            raise httpx.ConnectError("refused", request=request)

        with pytest.raises(ExtractBackendError) as e:
            await self._call(slow)
        assert e.value.status_code == 504
        with pytest.raises(ExtractBackendError) as e:
            await self._call(down)
        assert e.value.status_code == 502

    async def test_a_malformed_reply_is_502(self):
        with pytest.raises(ExtractBackendError):
            await self._call(lambda r: httpx.Response(200, text="not json"))


# --------------------------------------------------------------------------
# 4. the route
# --------------------------------------------------------------------------

_UPSTREAMS = {
    "clairic": up.ExtractUpstream(name="clairic", url="https://m:8001", api_key="k", model="clairic",
                                  images=True, documents=True),
    "flash": up.ExtractUpstream(name="flash", url="https://n:8001", model="clairic-flash"),
}
_CFG = {"enabled": True, "default_model": "clairic", "upstreams": _UPSTREAMS, "fallbacks": {},
        "max_state_chars": 262_144, "max_fields": 64, "backend_concurrency": 4, "diagnostics": False}


class _FakeRequest:
    client = MagicMock(host="10.0.0.1")
    headers = {"user-agent": "clairic-client/1"}

    def __init__(self, body, path="/v1/systemone/extract"):
        self._body = body
        self.url = MagicMock(path=path)

    async def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def _crud():
    crud = MagicMock()
    crud.create_request = AsyncMock(return_value=MagicMock(id=55))
    for n in ("update_request_started", "update_request_completed", "update_request_failed",
              "update_quota_usage", "incr_quota_redis", "create_response"):
        setattr(crud, n, AsyncMock())
    return crud


def _plan_for(state):
    """registry.upstream_plan answering from per-server states: ``(backend id,
    problem)``, or a function of the url giving one. A registered server with
    no problem is dialed directly here (as one registered but not yet
    health-checked is); TestScheduledReplicas covers the scheduled path."""
    def plan(engine, servers, db):
        direct, reasons = None, []
        for url, api_key in servers:
            backend_id, problem = state(url) if callable(state) else state
            if problem:
                reasons.append(problem)
            elif direct is None:
                direct = DirectServer(url, api_key, backend_id)
        return ServerPlan(direct=direct) if direct else ServerPlan(reason=reasons[0] if reasons else "unavailable")
    return plan


def _registry(state=(None, None)):
    reg = MagicMock()
    reg.upstream_plan = AsyncMock(side_effect=_plan_for(state))
    reg.report_live_failure, reg.report_live_success = AsyncMock(), AsyncMock()
    return reg


def _answer(**over):
    return up.check_reply("clairic", _reply(**over), list(_reply(**over)["answers"]))


async def _call(body, cfg=None, answer=None, extract=None, registry=None, path="/v1/systemone/extract",
                screen=None, crud=None, dlp_on=True, quota=None):
    backend = MagicMock()
    backend.name = "systemone_extract_upstream"
    if extract is not None:
        backend.extract = AsyncMock(side_effect=extract)
    else:
        backend.extract = AsyncMock(return_value=answer or _answer())
    crud = crud or _crud()
    db = MagicMock(commit=AsyncMock(), rollback=AsyncMock())
    quota = quota or AsyncMock()
    response = MagicMock(headers={})
    screen_mock = AsyncMock(side_effect=screen) if callable(screen) else AsyncMock(return_value=screen)
    alert = AsyncMock()
    mocks = SimpleNamespace(backend=backend, crud=crud, quota=quota, db=db, response=response, alert=alert,
                            screen=screen_mock)
    with (
        patch.object(api, "get_extract_config", AsyncMock(return_value={**_CFG, **(cfg or {})})),
        patch.object(api, "get_registry", return_value=registry or _registry()),
        patch.object(api, "_check_quota", quota),
        patch.object(api, "get_extract_backend", return_value=backend),
        patch.object(api, "crud", crud),
        patch.object(api, "bind_request_context"),
        patch.object(sdlp, "screen", screen_mock),
        patch.object(sdlp, "queue_alert", alert),
        patch.object(sdlp, "dlp_enabled", AsyncMock(return_value=dlp_on)),
    ):
        try:
            mocks.result = await api.extract(_FakeRequest(body, path), response, db=db,
                                             auth=(MagicMock(id=1), MagicMock(id=2)))
        except HTTPException as e:
            e.mocks = mocks
            raise
    return mocks


class TestRoute:
    async def test_success_is_clairics_response_plus_id_and_metadata(self):
        m = await _call(BODY)
        r = m.result
        assert r["model"] == "clairic" and set(r["answers"]) == {"vendor", "total"}
        assert r["answers"]["vendor"] == {"type": "text", "value": SECRET, "confidence": 0.999, "p_null": 1e-7,
                                          "span": [13, 29]}              # diagnostics gone
        assert r["truncated"] is False and r["usage"]["input_tokens"] == 2008 and r["usage"]["passes"] == 6
        assert r["id"].startswith("ext-") and m.response.headers["x-typesafe-request-id"] == r["id"]
        assert r["metadata"]["backend"] == "systemone_extract_upstream" and r["metadata"]["upstream_model"] == "clairic"
        assert "fallback" not in r["metadata"] and "dlp" not in r["metadata"]

    async def test_it_is_metered_input_plus_output_with_the_state_charged_once(self):
        m = await _call(BODY)
        m.quota.assert_awaited_once()
        assert m.quota.await_args.kwargs == {"model": "clairic"}  # its own RPM limit applies
        # The row records all 2,008 input tokens processed; quota is charged the
        # state and schema once (37 + 0 + 1,601) plus 31 output, as decisions do
        # not charge prefix-cached tokens twice.
        kw = m.crud.update_request_completed.call_args.kwargs
        assert kw == {"prompt_tokens": 2008, "completion_tokens": 31, "tokens_estimated": False, "backend_id": None}
        m.crud.update_quota_usage.assert_awaited_once_with(m.db, 1, 1669)
        m.crud.incr_quota_redis.assert_awaited_once_with(1, 1669)

    async def test_it_is_recorded_as_an_extraction_and_counted_in_the_live_total(self, monkeypatch):
        total = AsyncMock()
        monkeypatch.setattr(api.redis_client, "incr_cluster_tokens", total)
        m = await _call(BODY)
        assert m.crud.create_request.call_args.kwargs["modality"].value == "extract"
        total.assert_awaited_once_with(2008, 31, 2039)

    async def test_without_the_breakdown_all_input_is_charged(self):
        m = await _call(BODY, answer=_answer(usage={"input_tokens": 500, "output_tokens": 7}))
        m.crud.update_quota_usage.assert_awaited_once_with(m.db, 1, 507)

    async def test_the_audit_row_keeps_the_request_and_its_shape(self):
        body = {**BODY, "options": {"include_quantiles": True}}
        m = await _call(body)
        kw = m.crud.create_request.call_args.kwargs
        assert kw["endpoint"] == "/v1/systemone/extract" and kw["model"] == "clairic"
        # The request as sent, like a chat request's messages; the parameters stay its shape.
        assert kw["messages"] == {"systemone": "extract", **body} and "prompt" not in kw
        stored = json.dumps(kw["parameters"])
        assert SECRET not in stored and "vendor" not in stored and "invoice" not in stored.lower()
        assert kw["parameters"]["fields"] == 2 and kw["parameters"]["types"] == ["number", "text"]
        assert kw["parameters"]["state_chars"] == len(STATE) and kw["parameters"]["options"] == ["include_quantiles"]

    async def test_the_alias_path(self):
        m = await _call(BODY, path="/v1/extract")
        assert m.crud.create_request.call_args.kwargs["endpoint"] == "/v1/extract"

    async def test_the_body_reaches_the_server(self):
        m = await _call({**BODY, "reference_date": "2026-11-29", "state": {"a": 1}})
        upstream, payload, names = m.backend.extract.call_args.args
        assert upstream.name == "clairic" and names == ["vendor", "total"]
        assert payload == {"state": '{"a": 1}', "fields": BODY["fields"], "reference_date": "2026-11-29"}

    @pytest.mark.parametrize("model,name", [(None, "clairic"), ("extract-latest", "clairic"),
                                            ("@cf/cloudflare/clairic", "clairic"), ("flash", "flash")])
    async def test_model_names(self, model, name):
        body = {**BODY, **({"model": model} if model else {})}
        m = await _call(body)
        assert m.backend.extract.call_args.args[0].name == name and m.result["model"] == name

    async def test_diagnostics_can_be_kept(self):
        m = await _call(BODY, cfg={"diagnostics": True})
        assert m.result["answers"]["vendor"]["decoder"] == "parallel-ar-json-scalar-v1"

    async def test_disabled_is_404_and_costs_nothing(self):
        with pytest.raises(HTTPException) as e:
            await _call(BODY, cfg={"enabled": False})
        assert e.value.status_code == 404
        e.value.mocks.quota.assert_not_awaited()
        e.value.mocks.crud.create_request.assert_not_awaited()

    async def test_invalid_json_and_invalid_requests_are_422_before_anything(self):
        with pytest.raises(HTTPException) as e:
            await _call(ValueError("bad"))
        assert e.value.status_code == 422 and e.value.detail[0]["type"] == "json_invalid"
        with pytest.raises(HTTPException) as e:
            await _call({**BODY, "questions": {}})
        assert e.value.status_code == 422
        e.value.mocks.quota.assert_not_awaited()
        e.value.mocks.screen.assert_not_awaited()

    async def test_an_unknown_model_lists_the_choices(self):
        with pytest.raises(HTTPException) as e:
            await _call({**BODY, "model": "gpt-oss-120b"})
        assert e.value.status_code == 422 and "extract-latest, clairic, flash" in e.value.detail[0]["msg"]
        e.value.mocks.quota.assert_not_awaited()

    async def test_media_the_server_does_not_take_is_422(self):
        with pytest.raises(HTTPException) as e:
            await _call({**BODY, "model": "flash", "images": [_png_url()]})
        assert e.value.detail[0]["loc"] == ["body", "images"]
        with pytest.raises(HTTPException) as e:
            await _call({**BODY, "model": "flash", "documents": [_pdf_url()]})
        assert e.value.detail[0]["loc"] == ["body", "documents"]

    async def test_a_refusal_by_the_model_is_422_with_a_failed_row_and_no_charge(self):
        refusal = SystemOneValidationError([{"loc": ["body"], "msg": "rejected: decimals", "type": "value_error"}],
                                           audit_message="rejected by extraction model 'clairic' (HTTP 422)")
        with pytest.raises(HTTPException) as e:
            await _call(BODY, extract=refusal)
        assert e.value.status_code == 422 and e.value.detail[0]["msg"] == "rejected: decimals"
        crud = e.value.mocks.crud
        assert crud.update_request_failed.call_args.args[2] == "rejected by extraction model 'clairic' (HTTP 422)"
        crud.update_quota_usage.assert_not_awaited()

    async def test_busy_without_a_fallback_is_503_with_retry_after(self):
        with pytest.raises(HTTPException) as e:
            await _call(BODY, extract=ExtractBackendError("extraction model 'clairic' is busy", 503))
        assert e.value.status_code == 503 and e.value.headers == {"Retry-After": "2"}

    async def test_a_failing_model_is_answered_by_its_fallback(self):
        calls = []

        async def extract(upstream, payload, names, concurrency):
            calls.append(upstream.name)
            if upstream.name == "clairic":
                raise ExtractBackendError("extraction model 'clairic' returned HTTP 500", 502)
            return _answer()

        m = await _call(BODY, cfg={"fallbacks": {"clairic": "flash"}}, extract=extract)
        assert calls == ["clairic", "flash"] and m.result["model"] == "flash"
        assert m.result["metadata"]["fallback"]["requested"] == "clairic"
        rows = [c.kwargs for c in m.crud.create_request.call_args_list]
        assert [r["model"] for r in rows] == ["clairic", "flash"] and rows[1]["parameters"]["fallback_from"] == "clairic"
        m.crud.update_quota_usage.assert_awaited_once()            # charged once, for the answer

    async def test_a_known_down_server_goes_straight_to_the_fallback(self):
        reg = _registry(lambda url: (9, "unhealthy") if url == "https://m:8001" else (None, None))
        m = await _call(BODY, cfg={"fallbacks": {"clairic": "flash"}}, registry=reg)
        assert m.backend.extract.await_count == 1 and m.result["model"] == "flash"
        assert m.result["metadata"]["fallback"] == {"requested": "clairic", "reason": "unhealthy"}

    async def test_the_alternatives_own_rpm_limit_still_applies(self, monkeypatch):
        """As on /v1/systemone: a failing model's fallback is not a way around
        the limit of the model that answers."""
        enforce = AsyncMock(side_effect=HTTPException(429, "Rate limit exceeded"))
        monkeypatch.setattr(api, "enforce_model_rpm", enforce)
        with pytest.raises(HTTPException) as e:
            await _call(BODY, cfg={"fallbacks": {"clairic": "flash"}}, extract=ExtractBackendError("busy", 503))
        assert e.value.status_code == 503 and e.value.mocks.backend.extract.await_count == 1
        assert enforce.await_args.args[1:] == ("flash",)

    @pytest.mark.parametrize("exceeded,status_code", [("model", 503), ("aggregate", 429), ("token_budget", 429)])
    async def test_a_full_alternative_to_a_server_known_to_be_down(self, exceeded, status_code):
        """A 429 must not name a model the caller never asked for."""
        from backend.app.core.limit_errors import LimitExceeded

        refused = AsyncMock(side_effect=LimitExceeded("Rate limit exceeded", {"exceeded": exceeded}, 9))
        reg = _registry(lambda url: (9, "unhealthy") if url == "https://m:8001" else (None, None))
        with pytest.raises(HTTPException) as e:
            await _call(BODY, cfg={"fallbacks": {"clairic": "flash"}}, registry=reg, quota=refused)
        assert e.value.status_code == status_code
        assert refused.await_args.kwargs == {"model": "flash"}
        e.value.mocks.backend.extract.assert_not_awaited()

    async def test_a_known_down_server_without_a_fallback_is_503(self):
        with pytest.raises(HTTPException) as e:
            await _call(BODY, registry=_registry((9, "circuit open")))
        assert e.value.status_code == 503 and "circuit open" in e.value.detail
        e.value.mocks.backend.extract.assert_not_awaited()

    async def test_a_monitored_server_reports_to_its_circuit(self):
        reg = _registry((9, None))
        m = await _call(BODY, registry=reg)
        reg.report_live_success.assert_awaited_once_with(9)
        assert m.crud.update_request_started.call_args.kwargs["backend_id"] == 9
        reg = _registry((9, None))
        with pytest.raises(HTTPException):
            await _call(BODY, registry=reg, extract=ExtractBackendError("boom", 502))
        reg.report_live_failure.assert_awaited_once_with(9)
        reg = _registry((9, None))
        with pytest.raises(HTTPException):
            await _call(BODY, registry=reg, extract=ExtractBackendError("busy", 503))
        reg.report_live_failure.assert_not_awaited()                # busy is load, not sickness

    async def test_a_lookup_failure_dials_as_if_unregistered(self):
        reg = _registry()
        reg.upstream_plan = AsyncMock(side_effect=RuntimeError("db"))
        m = await _call(BODY, registry=reg)
        assert m.result["model"] == "clairic"
        assert m.backend.extract.call_args.args[0].url == "https://m:8001"
        assert m.backend.extract.call_args.kwargs["concurrency"] == 4       # the per-process limit, as before

    async def test_an_unexpected_error_is_500_without_its_text(self):
        with pytest.raises(HTTPException) as e:
            await _call(BODY, extract=RuntimeError("quoting " + SECRET))
        assert e.value.status_code == 500 and SECRET not in str(e.value.detail)
        assert SECRET not in e.value.mocks.crud.update_request_failed.call_args.args[2]

    async def test_a_redis_failure_does_not_fail_the_request(self):
        crud = _crud()
        crud.incr_quota_redis = AsyncMock(side_effect=RuntimeError("redis"))
        m = await _call(BODY, crud=crud)
        assert m.result["model"] == "clairic"

    async def test_models_listing(self):
        with patch.object(api, "get_extract_config", AsyncMock(return_value=_CFG)):
            listing = await api.extract_models(db=MagicMock(), auth=(MagicMock(), MagicMock()))
        assert listing["default_model"] == "clairic"
        assert listing["models"][0] == {"name": "clairic", "default": True, "images": True, "documents": True,
                                        "max_state_chars": 262_144, "max_fields": 64}
        with patch.object(api, "get_extract_config", AsyncMock(return_value={**_CFG, "enabled": False})):
            with pytest.raises(HTTPException) as e:
                await api.extract_models(db=MagicMock(), auth=(MagicMock(), MagicMock()))
        assert e.value.status_code == 404


# --------------------------------------------------------------------------
# 5. DLP on the extraction route
# --------------------------------------------------------------------------

def _block(categories=("person",), severity="major", side="prompt"):
    from backend.app.services.dlp_enforcement import DlpBlockedError

    return DlpBlockedError(list(categories), severity, side)


class TestExtractDlp:
    async def test_the_alert_path_gets_the_text_in_memory(self):
        m = await _call(BODY)
        m.screen.assert_awaited_once()
        text = m.screen.call_args.args[1]
        assert STATE in text and "The invoice vendor." in text and "vendor\n" not in text
        m.alert.assert_awaited_once()
        assert m.alert.call_args.args[1] == 55 and STATE in m.alert.call_args.args[2]

    async def test_pdf_text_is_scanned(self):
        m = await _call({**BODY, "documents": [_pdf_url("Jane Roe SSN 123-45-6789")]})
        assert "Jane Roe SSN 123-45-6789" in m.screen.call_args_list[0].args[1]
        assert "dlp_unscanned_media" not in m.crud.create_request.call_args.kwargs["parameters"]

    async def test_a_block_refuses_before_any_model_and_charges_nothing(self):
        with pytest.raises(HTTPException) as e:
            await _call(BODY, screen=sdlp.Screening(block=_block()))
        assert e.value.status_code == 422
        detail = e.value.detail[0]
        assert detail["type"] == "dlp_blocked" and detail["loc"] == ["body", "state"]
        assert detail["ctx"] == {"severity": "major", "categories": ["person"]} and SECRET not in detail["msg"]
        mocks = e.value.mocks
        mocks.quota.assert_awaited_once()                  # RPM counted: PDFs are parsed only within quota
        mocks.crud.update_quota_usage.assert_not_awaited()
        mocks.backend.extract.assert_not_awaited()
        params = mocks.crud.create_request.call_args.kwargs["parameters"]
        assert params["dlp"] == "blocked" and SECRET not in json.dumps(params)
        assert mocks.crud.update_request_failed.call_args.kwargs["error_code"] == "422"
        mocks.alert.assert_awaited_once()
        assert STATE in mocks.alert.call_args.args[2]

    async def test_redaction_masks_what_the_model_sees_and_spans_come_back_in_original_offsets(self):
        redacted = STATE.replace(SECRET, "[REDACTED: organization]")
        total_at = redacted.index("$1080.00")
        answers = {
            # A span strictly inside the placeholder, and one after it.
            "vendor": {"type": "text", "value": "[REDACTED: organization]", "confidence": 0.9,
                       "span": [15, 20]},
            "total": {"type": "number", "value": 1080.0, "confidence": 0.99, "span": [total_at, total_at + 8]},
        }
        m = await _call(BODY, screen=sdlp.Screening(redactions=[(SECRET, "organization")]),
                        answer=_answer(answers=answers))
        payload = m.backend.extract.call_args.args[1]
        assert payload["state"] == redacted and SECRET not in json.dumps(payload)
        out = m.result["answers"]
        assert out["vendor"]["span"] is None
        start = STATE.index("$1080.00")
        assert out["total"]["span"] == [start, start + 8] and STATE[start:start + 8] == "$1080.00"
        assert m.result["metadata"]["dlp"] == {"action": "redacted", "categories": ["organization"]}
        assert m.crud.create_request.call_args.kwargs["parameters"]["dlp"] == "redacted"
        # The alert path still sees the original.
        assert SECRET in m.alert.call_args.args[2]

    async def test_redaction_also_masks_field_text_but_never_names(self):
        body = {**BODY, "fields": {"vendor": {"type": "text", "instructions": "Is it Northwind Supply?"}}}
        m = await _call(body, screen=sdlp.Screening(redactions=[(SECRET, "organization")]),
                        answer=_answer(answers={"vendor": {"value": "x"}}))
        fields = m.backend.extract.call_args.args[1]["fields"]
        assert list(fields) == ["vendor"] and fields["vendor"]["instructions"] == "Is it [REDACTED: organization]?"

    async def test_images_mean_the_extracted_values_are_scanned_too(self):
        seen = []

        async def screen(db, text):
            seen.append(text)
            return None

        m = await _call({**BODY, "images": [_png_url()]}, screen=screen)
        assert len(seen) == 2 and SECRET in seen[1] and "1080" in seen[1]          # text and numbers
        assert m.crud.create_request.call_args.kwargs["parameters"]["dlp_unscanned_media"] == 1
        assert SECRET in m.alert.call_args.args[2]

    async def test_text_only_requests_scan_once(self):
        m = await _call(BODY)
        assert m.screen.await_count == 1

    async def test_a_scanned_pdf_counts_as_unscanned_media(self):
        image_only_pdf = _pdf("")
        url = "data:application/pdf;base64," + base64.b64encode(image_only_pdf).decode()
        m = await _call({**BODY, "documents": [url]})
        assert m.screen.await_count == 2
        assert m.crud.create_request.call_args.kwargs["parameters"]["dlp_unscanned_media"] == 1

    async def test_an_output_block_withholds_the_answer_and_charges_nothing(self):
        async def screen(db, text):
            return sdlp.Screening(block=_block()) if SECRET in text and "invoice" not in text.lower() else None

        with pytest.raises(HTTPException) as e:
            await _call({**BODY, "images": [_png_url()]}, screen=screen)
        assert e.value.status_code == 422
        detail = e.value.detail[0]
        assert detail["type"] == "dlp_blocked" and detail["loc"] == ["body", "images"]
        assert "the response" in detail["msg"]
        mocks = e.value.mocks
        mocks.crud.update_quota_usage.assert_not_awaited()
        mocks.crud.update_request_completed.assert_not_awaited()
        assert mocks.crud.update_request_failed.call_args.args[2].startswith("Response blocked by DLP policy")
        mocks.alert.assert_awaited_once()

    async def test_output_redaction_masks_values_and_clears_their_spans(self):
        async def screen(db, text):
            if SECRET in text and "invoice" not in text.lower():
                return sdlp.Screening(redactions=[(SECRET, "organization")])
            return None

        m = await _call({**BODY, "images": [_png_url()]}, screen=screen)
        vendor = m.result["answers"]["vendor"]
        assert vendor["value"] == "[REDACTED: organization]" and vendor["span"] is None
        assert m.result["answers"]["total"]["span"] == [77, 85]
        assert m.result["metadata"]["dlp"] == {"action": "redacted", "categories": ["organization"]}


# --------------------------------------------------------------------------
# 6. DLP on /v1/systemone (decisions)
# --------------------------------------------------------------------------

_DEC_BODY = {"state": "Ticket from Jane Roe about a refund.", "model": "clef",
             "questions": {"escalate": {"type": "noul", "instructions": "Escalate Jane Roe?"},
                           "topic": {"type": "choice", "instructions": "Topic?",
                                     "criteria": {"billing": "Refunds for Jane Roe", "other": "Anything else"}}}}


async def _decide(body, screen=None, images=False, dlp_on=True):
    clef = dec_up.Upstream(name="clef", url="https://aspen4:8001", model="clef", images=images)
    upstream_backend = MagicMock()
    upstream_backend.name = "systemone_upstream"
    upstream_backend.answer = AsyncMock(return_value=dec_up.UpstreamAnswer(
        answers={"escalate": {"type": "noul", "noul": 0.8},
                 "topic": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.9, "other": 0.1},
                           "confidence": 0.8}},
        input_tokens=40, output_tokens=0, upstream_model="clef", extras={}))
    registry = MagicMock()
    registry.upstream_plan = AsyncMock(side_effect=_plan_for((None, None)))
    registry.resolve_alias = MagicMock(side_effect=lambda m: (m, None))
    cfg = {"enabled": True, "default_model": "clef", "allowed_models": [], "max_state_chars": 32_000, "fanout": 8,
           "backend_concurrency": 4, "upstreams": {"clef": clef}, "fallbacks": {},
           "permutations": {"noul": 1, "choice": 1, "score": 1}, "temperature": {"noul": 1, "choice": 1, "score": 1}}
    crud = _crud()
    quota = AsyncMock()
    alert = AsyncMock()
    screen_mock = AsyncMock(return_value=screen)
    mocks = SimpleNamespace(upstream=upstream_backend, crud=crud, quota=quota, alert=alert, screen=screen_mock)
    with (
        patch.object(decisions_api, "get_decisions_config", AsyncMock(return_value=cfg)),
        patch.object(decisions_api, "get_registry", return_value=registry),
        patch.object(decisions_api, "_check_quota", quota),
        patch.object(decisions_api, "get_upstream_backend", return_value=upstream_backend),
        patch.object(decisions_api, "crud", crud),
        patch.object(decisions_api, "bind_request_context"),
        patch.object(sdlp, "screen", screen_mock),
        patch.object(sdlp, "queue_alert", alert),
        patch.object(sdlp, "dlp_enabled", AsyncMock(return_value=dlp_on)),
    ):
        try:
            mocks.result = await decisions_api.systemone(
                _FakeRequest(body, "/v1/systemone"), MagicMock(headers={}),
                db=MagicMock(commit=AsyncMock(), rollback=AsyncMock()), auth=(MagicMock(id=1), MagicMock(id=2)))
        except HTTPException as e:
            e.mocks = mocks
            raise
    return mocks


class TestDecisionsDlp:
    async def test_state_instructions_and_criteria_are_scanned_not_ids(self):
        m = await _decide(_DEC_BODY)
        text = m.screen.call_args.args[1]
        assert "Ticket from Jane Roe" in text and "Escalate Jane Roe?" in text and "Refunds for Jane Roe" in text
        assert "billing" not in text.split("Refunds")[0].splitlines()[-1]   # option ids are not words to scan
        m.alert.assert_awaited_once()
        assert m.alert.call_args.args[1] == 55 and "Jane Roe" in m.alert.call_args.args[2]
        assert "dlp" not in m.result.get("metadata", {})

    async def test_a_block_refuses_before_quota_or_the_model(self):
        with pytest.raises(HTTPException) as e:
            await _decide(_DEC_BODY, screen=sdlp.Screening(block=_block()))
        assert e.value.status_code == 422 and e.value.detail[0]["type"] == "dlp_blocked"
        mocks = e.value.mocks
        mocks.quota.assert_not_awaited()
        mocks.upstream.answer.assert_not_awaited()
        params = mocks.crud.create_request.call_args.kwargs["parameters"]
        assert params["dlp"] == "blocked" and params["questions"] == 2 and "Jane" not in json.dumps(params)
        mocks.alert.assert_awaited_once()

    async def test_redaction_masks_values_and_keeps_every_id(self):
        m = await _decide(_DEC_BODY, screen=sdlp.Screening(redactions=[("Jane Roe", "person")]))
        state, questions = m.upstream.answer.call_args.args[1], m.upstream.answer.call_args.args[2]
        assert state == "Ticket from [REDACTED: person] about a refund."
        assert questions["escalate"]["instructions"] == "Escalate [REDACTED: person]?"
        assert questions["topic"]["criteria"] == {"billing": "Refunds for [REDACTED: person]", "other": "Anything else"}
        assert set(m.result["answers"]) == {"escalate", "topic"}
        assert m.result["metadata"]["dlp"] == {"action": "redacted", "categories": ["person"]}
        assert m.crud.create_request.call_args.kwargs["parameters"]["dlp"] == "redacted"
        assert "Jane Roe" in m.alert.call_args.args[2]       # the alert sees the original

    async def test_images_are_counted_as_unscanned(self):
        m = await _decide({**_DEC_BODY, "images": [_png_url()]}, images=True)
        assert m.crud.create_request.call_args.kwargs["parameters"]["dlp_unscanned_media"] == 1
        assert m.upstream.answer.call_args.kwargs["images"]          # the image still goes to the model


# --------------------------------------------------------------------------
# 7. the System One DLP layer itself
# --------------------------------------------------------------------------

class TestSystemOneDlp:
    async def test_nothing_is_scanned_while_inline_actions_are_off(self):
        with patch.object(sdlp, "inline_active", AsyncMock(return_value=False)), \
                patch("backend.app.services.dlp_enforcement.evaluate_prompt_inline", AsyncMock()) as evaluate:
            assert await sdlp.screen(MagicMock(), "SSN 123-45-6789") is None
        evaluate.assert_not_awaited()

    async def test_block_and_redact_are_passed_on(self):
        from backend.app.services.dlp_enforcement import InlineAction

        with patch.object(sdlp, "inline_active", AsyncMock(return_value=True)):
            with patch("backend.app.services.dlp_enforcement.evaluate_prompt_inline",
                       AsyncMock(return_value=InlineAction(block=_block()))):
                assert (await sdlp.screen(MagicMock(), "x")).block.categories == ["person"]
            with patch("backend.app.services.dlp_enforcement.evaluate_prompt_inline",
                       AsyncMock(return_value=InlineAction(redactions=[("a", "email")]))):
                screening = await sdlp.screen(MagicMock(), "x")
                assert screening.redactions == [("a", "email")] and screening.categories == ["email"]
            with patch("backend.app.services.dlp_enforcement.evaluate_prompt_inline",
                       AsyncMock(side_effect=RuntimeError("scanner down"))):
                assert await sdlp.screen(MagicMock(), "x") is None            # fails open

    async def test_the_gate_fails_closed_to_off_when_it_cannot_be_read(self):
        # A session the gate cannot use (as in the route tests) reads as "off", never raises.
        assert await sdlp.inline_active(MagicMock()) is False
        assert await sdlp.dlp_enabled(MagicMock()) is False

    async def test_alerts_go_to_the_worker_only_when_dlp_is_on(self):
        with patch.object(sdlp, "dlp_enabled", AsyncMock(return_value=True)), \
                patch("backend.app.services.dlp_worker.enqueue_text_for_dlp", AsyncMock()) as enqueue:
            await sdlp.queue_alert(MagicMock(), 7, "text")
            await sdlp.queue_alert(MagicMock(), None, "text")
            await sdlp.queue_alert(MagicMock(), 7, "  ")
        enqueue.assert_awaited_once_with(7, "text")
        with patch.object(sdlp, "dlp_enabled", AsyncMock(return_value=False)), \
                patch("backend.app.services.dlp_worker.enqueue_text_for_dlp", AsyncMock()) as enqueue:
            await sdlp.queue_alert(MagicMock(), 7, "text")
        enqueue.assert_not_awaited()

    def test_redaction_with_a_map(self):
        text = "a@b.c wrote to a@b.c and Bob"
        out, segments = sdlp.redact_with_map(text, [("a@b.c", "email"), ("Bob", "person")])
        assert out == "[REDACTED: email] wrote to [REDACTED: email] and [REDACTED: person]"
        mapped = sdlp.offset_mapper(segments)
        assert mapped(0) == 0 and mapped(len("[REDACTED: email]")) == len("a@b.c")
        assert mapped(3) is None
        after = out.index(" wrote")
        assert mapped(after) == text.index(" wrote")
        assert mapped(len(out)) == len(text)

    def test_longest_value_wins(self):
        out, _ = sdlp.redact_with_map("call 555-1234 ext 5", [("5", "x"), ("555-1234", "phone")])
        assert out == "call [REDACTED: phone] ext [REDACTED: x]"

    def test_values_change_never_keys(self):
        value = {"Bob": ["Bob", {"Bob": "hi Bob"}], "n": 3}
        assert sdlp.redact_value(value, [("Bob", "person")]) == {
            "Bob": ["[REDACTED: person]", {"Bob": "hi [REDACTED: person]"}], "n": 3}
        assert sdlp.redact_value(value, []) is value

    def test_answer_text_reads_values_and_guesses(self):
        answers = {"a": {"value": "Alice", "guess": "Al", "span": [1, 2]}, "b": {"value": ["x", "y"]},
                   "c": {"value": 3.0}, "d": {"steps": [{"value": "z"}]}}
        assert sdlp.answer_text(answers).split("\n") == ["Alice", "Al", "x", "y", "3", "z"]

    def test_redact_answers(self):
        answers = {"a": {"value": "Alice", "span": [1, 6]}, "b": {"value": ["Alice", "y"], "spans": [[1, 6], [7, 8]]},
                   "c": {"value": "safe", "span": [9, 13]}}
        out = sdlp.redact_answers(answers, [("Alice", "person")])
        assert out["a"] == {"value": "[REDACTED: person]", "span": None}
        assert out["b"] == {"value": ["[REDACTED: person]", "y"], "spans": [None, None]}
        assert out["c"] == answers["c"]

    def test_blocked_detail_names_categories_never_values(self):
        detail = sdlp.blocked_detail(_block(("us_ssn",)), ["state"])
        assert detail[0]["type"] == "dlp_blocked" and detail[0]["loc"] == ["body", "state"]
        assert "us_ssn" in detail[0]["msg"] and "your prompt" in detail[0]["msg"]
        assert "the response" in sdlp.as_response_block(_block()).client_message()

    async def test_pdf_text(self):
        text, unreadable = await sdlp.pdf_text([_pdf("Jane Roe 555-1234"), _pdf(""), b"%PDF-broken"])
        assert "Jane Roe 555-1234" in text and unreadable == 2
        assert await sdlp.pdf_text([]) == ("", 0)


# --------------------------------------------------------------------------
# 8. the DLP worker's in-memory text items
# --------------------------------------------------------------------------

class TestWorkerTextItems:
    async def test_text_items_are_queued_with_their_text(self):
        from backend.app.services import dlp_worker

        queue = asyncio.Queue()
        with patch.object(dlp_worker, "_dlp_queue", queue):
            await dlp_worker.enqueue_text_for_dlp(5, "secret text")
            await dlp_worker.enqueue_for_dlp(6)
        assert queue.get_nowait() == (5, "secret text") and queue.get_nowait() == 6

    async def test_the_consumer_hands_the_text_to_the_scan(self):
        from backend.app.services import dlp_worker

        queue = asyncio.Queue()
        seen = []

        async def process(request_id, text=None):
            seen.append((request_id, text))

        with patch.object(dlp_worker, "_dlp_queue", queue), patch.object(dlp_worker, "_process_one", process):
            queue.put_nowait((5, "secret text"))
            queue.put_nowait(6)
            task = asyncio.create_task(dlp_worker._consume_loop(0))
            await asyncio.wait_for(queue.join(), 2)
            task.cancel()
        assert seen == [(5, "secret text"), (6, None)]

    def test_given_text_replaces_the_stored_content(self):
        source = (_APP / "services" / "dlp_worker.py").read_text()
        block = source.split("async def _process_one", 1)[1].split("\nasync def ", 1)[0]
        assert "if given_text is not None:" in block and "text = given_text" in block
        # The stored request is still read (for its owner), the stored response is not.
        assert block.index("if given_text is not None:") < block.index("select(Response)")


# --------------------------------------------------------------------------
# 9. the `extract` backend engine, settings and docs
# --------------------------------------------------------------------------

class TestEngine:
    def test_extraction_servers_are_model_less(self):
        from backend.app.db.models import MODELLESS_ENGINES, BackendEngine

        assert BackendEngine.EXTRACT.value == "extract" and BackendEngine.EXTRACT in MODELLESS_ENGINES

    def test_the_registry_health_checks_one_like_a_decision_server(self):
        from backend.app.core.telemetry.adapters.decision import DecisionAdapter
        from backend.app.core.telemetry.registry import BackendRegistry
        from backend.app.db.models import BackendEngine

        registry = MagicMock()
        registry._settings.backend_health_timeout = 5
        adapter = BackendRegistry._create_adapter(registry, MagicMock(url="https://m:8001",
                                                                      engine=BackendEngine.EXTRACT))
        assert isinstance(adapter, DecisionAdapter) and adapter.base_url == "https://m:8001"

    async def test_server_state_reads_extract_servers_only(self):
        from backend.app.core.telemetry import registry as registry_mod
        from backend.app.core.telemetry.registry import BackendRegistry
        from backend.app.db.models import BackendStatus

        registry = MagicMock()
        registry.is_backend_available = AsyncMock(return_value=True)
        lookup = AsyncMock(return_value=[(9, "https://m:8001/", BackendStatus("healthy"))])
        decisions = AsyncMock(return_value=[])
        with patch.object(registry_mod.crud, "get_extract_servers", lookup), \
                patch.object(registry_mod.crud, "get_decision_servers", decisions):
            assert await BackendRegistry.extract_server_state(registry, "https://M:8001", "db") == (9, None)
        lookup.assert_awaited_once_with("db")
        decisions.assert_not_awaited()

    def test_the_lookup_query_is_for_the_extract_engine(self):
        source = (_APP / "db" / "crud.py").read_text()
        block = source.split("async def get_extract_servers", 1)[1].split("\nasync def ", 1)[0]
        assert "Backend.engine == BackendEngine.EXTRACT" in block

    def test_the_orm_enum_and_the_migration_agree(self):
        from backend.app.db.models import BackendEngine

        versions = _APP / "db" / "migrations" / "versions"
        path = versions / "20261129_000000_092_add_extract_backend_engine.py"
        spec = importlib.util.spec_from_file_location("migration_092", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.revision == "092" and module.down_revision == "091"
        assert module.NEW_ENGINE == module.OLD_ENGINE + ",'extract'"
        assert module.NEW_ENGINE == ",".join(f"'{e.value}'" for e in BackendEngine)
        previous_spec = importlib.util.spec_from_file_location(
            "migration_091", versions / "20261123_000000_091_add_mesh_generation.py")
        previous = importlib.util.module_from_spec(previous_spec)
        previous_spec.loader.exec_module(previous)
        assert module.OLD_ENGINE == previous.NEW_ENGINE
        assert sorted(p.name for p in versions.glob("*_092_*.py")) == [path.name]

    def test_admins_can_register_and_edit_one(self):
        from backend.app.db.models import ENGINE_LABELS, BackendEngine

        assert ENGINE_LABELS[BackendEngine.EXTRACT]     # both forms list these (test_model_kinds.py)


class TestSettingsAndDocs:
    def test_the_settings_card_masks_keys_and_validates(self):
        source = (_APP / "dashboard" / "routes.py").read_text()
        block = source.split('elif action == "set_extract":', 1)[1].split("\n    elif action == ", 1)[0]
        for needle in ("restore_keys(", "parse_extract_upstreams(", "parse_fallbacks(", '"extract.enabled"',
                       '"extract.upstreams"', '"extract.diagnostics"', "settings.set_extract"):
            assert needle in block, needle
        assert "api_key" not in block.split("log_admin_action", 1)[1]     # names only in the admin log
        assert '_mask_upstream_keys(await crud.get_config_json(db, "extract.upstreams"' in source
        html = (_APP / "dashboard" / "templates" / "admin" / "settings.html").read_text()
        assert 'value="set_extract"' in html and "extract_updated" in html

    def test_the_documentation(self):
        html = (_APP / "dashboard" / "templates" / "public" / "documentation.html").read_text()
        assert html.count('id="extract-api"') == 1 and 'href="#extract-api"' in html
        assert "<code>/v1/systemone/extract</code>" in html and "dlp_blocked" in html
        text = (_REPO / "docs" / "extract-api.md").read_text() + (_REPO / "clairic_service" / "README.md").read_text()
        for needle in ("/v1/systemone/extract", "/v1/extract", "extract.upstreams", "dlp_unscanned_media",
                       "state_tokens + image_tokens + schema_tokens +", "x-typesafe-request-id",
                       "engine `extract`", "Pictures cannot be masked", "CLAIRIC_QUEUE_TIMEOUT"):
            assert needle in text, needle
        index = (_REPO / "docs" / "index.md").read_text()
        assert "(extract-api.md)" in index and "| POST | `/v1/systemone/extract` |" in index
        assert "### Data-loss prevention" in (_REPO / "docs" / "decisions-api.md").read_text()

    def test_the_test_manifest_lists_this_file(self):
        assert "test_extract_api.py" in (_REPO / "TESTING.md").read_text()


class TestReviewFindings:
    """Regressions for the independent review of the first version."""

    async def test_pdf_values_are_masked_under_redact(self):
        # The PDF reaches the model as pages (it cannot be masked); a value read
        # from it that matches a finding in its text layer is masked in the answer.
        answers = {"vendor": {"type": "text", "value": "123-45-6789", "span": None},
                   "total": {"type": "number", "value": 1080.0, "span": [77, 85]}}
        m = await _call({**BODY, "documents": [_pdf_url("SSN 123-45-6789")]},
                        screen=_first_redacts("123-45-6789", "us_ssn"),
                        answer=_answer(answers=answers))
        assert m.result["answers"]["vendor"]["value"] == "[REDACTED: us_ssn]"
        assert m.screen.await_count == 2                     # documents always get the output scan
        assert m.backend.extract.call_args.args[1]["documents"]       # the PDF itself still goes

    async def test_state_text_matches_the_remapped_spans(self):
        answers = {"vendor": {"type": "text", "value": "x"}, "total": {"type": "number", "value": 1.0}}
        redacted = STATE.replace(SECRET, "[REDACTED: organization]")
        m = await _call({**BODY, "options": {"return_state_text": True}},
                        screen=sdlp.Screening(redactions=[(SECRET, "organization")]),
                        answer=_answer(answers=answers, state_text=redacted))
        assert m.result["state_text"] == STATE
        cut = redacted[:redacted.index("Total")]
        m = await _call({**BODY, "options": {"return_state_text": True}},
                        screen=sdlp.Screening(redactions=[(SECRET, "organization")]),
                        answer=_answer(answers=answers, state_text=cut))
        assert m.result["state_text"] == STATE[:STATE.index("Total")]
        m = await _call({**BODY, "options": {"return_state_text": True}},
                        screen=sdlp.Screening(redactions=[(SECRET, "organization")]),
                        answer=_answer(answers=answers, state_text="something else"))
        assert "state_text" not in m.result

    async def test_a_cancellation_after_the_answer_closes_the_row(self):
        async def screen(db, text):
            if "invoice" not in text.lower():                # the output scan
                raise asyncio.CancelledError()
            return None

        crud = _crud()
        with pytest.raises(asyncio.CancelledError):
            await _call({**BODY, "images": [_png_url()]}, screen=screen, crud=crud)
        assert crud.update_request_failed.await_args.kwargs["error_code"] == "499"
        crud.update_request_completed.assert_not_awaited()
        crud.update_quota_usage.assert_not_awaited()

    async def test_with_dlp_off_nothing_is_parsed_scanned_or_queued(self):
        with patch.object(sdlp, "pdf_text", AsyncMock()) as pdf:
            m = await _call({**BODY, "documents": [_pdf_url("x")], "images": [_png_url()]}, dlp_on=False)
        pdf.assert_not_awaited()
        m.screen.assert_not_awaited()
        m.alert.assert_not_awaited()
        params = m.crud.create_request.call_args.kwargs["parameters"]
        assert "dlp_unscanned_media" not in params and "dlp" not in params

    async def test_decisions_with_dlp_off_are_unchanged(self):
        m = await _decide({**_DEC_BODY, "images": [_png_url()]}, images=True, dlp_on=False)
        m.screen.assert_not_awaited()
        m.alert.assert_not_awaited()
        assert "dlp_unscanned_media" not in m.crud.create_request.call_args.kwargs["parameters"]

    def test_overlapping_findings_are_merged(self):
        out, segments = sdlp.redact_with_map("xx abcdef yy", [("abc", "a"), ("bcdef", "b")])
        assert out == "xx [REDACTED: b] yy" and len(segments) == 1
        mapped = sdlp.offset_mapper(segments)
        assert mapped(out.index(" yy")) == len("xx abcdef")

    def test_findings_inside_placeholders_and_repeats(self):
        out, _ = sdlp.redact_with_map("RED RED", [("RED", "x"), ("D", "y")])
        assert out == "[REDACTED: x] [REDACTED: x]"

    async def test_decisions_redact_structured_state_as_rendered(self):
        body = {**_DEC_BODY, "state": {"Jane Roe": {"note": "line one\nJane Roe"}}}
        m = await _decide(body, screen=sdlp.Screening(redactions=[("Jane Roe", "person")]))
        state = m.upstream.answer.call_args.args[1]
        assert isinstance(state, str) and "Jane Roe" not in state and "[REDACTED: person]" in state

    def test_json_content_without_findings_keeps_its_structure(self):
        value = {"a": [1, "b"]}
        assert sdlp.redact_json_content(value, [("zzz", "x")]) is value
        assert sdlp.redact_json_content("a zzz", [("zzz", "x")]) == "a [REDACTED: x]"

    def test_numbers_are_scanned_and_masked(self):
        answers = {"ssn": {"value": 123456789.0, "span": [1, 9]}, "n": {"value": 12}}
        assert sdlp.answer_text(answers).split("\n") == ["123456789", "12"]
        out = sdlp.redact_answers(answers, [("123456789", "us_ssn")])
        assert out["ssn"] == {"value": "[REDACTED: us_ssn]", "span": None} and out["n"] == {"value": 12}

    def test_schema_words_are_never_scanned_or_redacted(self):
        fields = {"t": {"type": "text", "instructions": "text here"},
                  "l": {"type": "list", "items": "text"},
                  "f": {"type": "forecast", "interval": "day", "min": 0, "max": 9, "horizon": 2},
                  "o": {"type": "object", "properties": {"name": {"type": "text", "instructions": "the text"}}}}
        assert w.field_text(fields) == ["text here", "the text"]
        out = w.redact_fields(fields, lambda text: text.replace("text", "XX"))
        assert out["t"] == {"type": "text", "instructions": "XX here"} and out["l"] == fields["l"]
        assert out["f"] == fields["f"] and out["o"]["properties"]["name"] == {"type": "text", "instructions": "the XX"}

    async def test_alert_text_is_cut_to_the_scan_limit(self):
        with patch.object(sdlp, "dlp_enabled", AsyncMock(return_value=True)), \
                patch("backend.app.db.crud.get_config_json", AsyncMock(return_value=5)), \
                patch("backend.app.services.dlp_worker.enqueue_text_for_dlp", AsyncMock()) as enqueue:
            await sdlp.queue_alert(MagicMock(), 7, "0123456789")
        enqueue.assert_awaited_once_with(7, "01234")

    async def test_the_worker_has_a_text_budget(self):
        from backend.app.services import dlp_worker

        queue = asyncio.Queue()
        with patch.object(dlp_worker, "_dlp_queue", queue), patch.object(dlp_worker, "MAX_QUEUED_TEXT_CHARS", 10), \
                patch.object(dlp_worker, "_queued_text_chars", 0):
            await dlp_worker.enqueue_text_for_dlp(1, "123456")
            await dlp_worker.enqueue_text_for_dlp(2, "123456")          # over budget: dropped
            assert queue.qsize() == 1 and dlp_worker._queued_text_chars == 6
            dlp_worker._release_text_budget(6)
            await dlp_worker.enqueue_text_for_dlp(3, "123456")
            assert queue.qsize() == 2

    async def test_a_slow_pdf_counts_as_unreadable(self):
        import time as _time

        with patch.object(sdlp, "_pdf_text_sync", lambda blobs: (_time.sleep(0.3), ("x", 0))[1]):
            assert await sdlp.pdf_text([b"%PDF-"], timeout=0.05) == ("", 1)

    async def test_the_output_block_names_documents_when_there_are_no_images(self):
        async def screen(db, text):
            return sdlp.Screening(block=_block()) if "invoice" not in text.lower() else None

        with pytest.raises(HTTPException) as e:
            await _call({**BODY, "documents": [_pdf_url("x")]}, screen=screen)
        assert e.value.detail[0]["loc"] == ["body", "documents"]


def _first_redacts(value, category):
    """A screen that redacts ``value`` on the input scan only."""
    async def screen(db, text):
        if "invoice" in text.lower():
            return sdlp.Screening(redactions=[(value, category)])
        return None
    return screen


class TestSecondReviewFindings:
    """Regressions for the second independent review."""

    def test_a_long_document_with_many_fields_is_a_valid_reply(self):
        answer = up.check_reply("c", _reply(usage={"input_tokens": 3_500_000, "state_tokens": 60_000,
                                                   "schema_tokens": 9_000, "output_tokens": 900}), ["vendor", "total"])
        assert answer.input_tokens == 3_500_000 and answer.billable_input == 69_000

    def test_deep_nesting_is_a_422_not_a_500(self):
        deep = "x"
        for _ in range(2000):
            deep = {"a": deep}
        with pytest.raises(SystemOneValidationError) as e:
            _validate({**BODY, "fields": {"f": {"type": "text", "instructions": deep}}})
        assert _loc(e) == ["body", "fields"]
        with pytest.raises(SystemOneValidationError) as e:
            _validate({**BODY, "state": deep})
        assert _loc(e) == ["body", "state"]
        ok = "x"
        for _ in range(20):
            ok = {"a": ok}
        assert _validate({**BODY, "state": ok})

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_nan_and_infinity_in_fields_are_422(self, bad):
        with pytest.raises(SystemOneValidationError) as e:
            _validate({**BODY, "fields": {"f": {"type": "estimate", "min": 0, "max": bad}}})
        assert "NaN" in e.value.detail[0]["msg"]

    def test_rotation_must_be_an_int(self):
        raw = base64.b64encode(_png()).decode()
        with pytest.raises(SystemOneValidationError):
            _validate({**BODY, "images": [{"content_type": "image/png", "base64": raw, "rotation": 90.0}]})

    def test_a_phone_mpo_becomes_a_plain_jpeg(self):
        from PIL import Image

        first, second = Image.new("RGB", (16, 16), "red"), Image.new("RGB", (16, 16), "blue")
        buffer = io.BytesIO()
        first.save(buffer, format="MPO", save_all=True, append_images=[second])
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        image = _validate({**BODY, "images": [url]}).images[0]
        data = base64.b64decode(image.split(",", 1)[1])
        with Image.open(io.BytesIO(data)) as reopened:
            assert reopened.format == "JPEG" and reopened.size == (16, 16)
        plain = io.BytesIO()
        first.save(plain, format="JPEG")
        url = "data:image/jpeg;base64," + base64.b64encode(plain.getvalue()).decode()
        assert _validate({**BODY, "images": [url]}).images[0] == url             # ordinary JPEGs untouched

    async def test_an_infinite_setting_falls_back(self):
        with patch.object(pkg, "_load_settings", AsyncMock(return_value={"extract.max_fields": float("inf")})):
            assert (await pkg.get_extract_config(MagicMock()))["max_fields"] == pkg.DEFAULT_MAX_FIELDS

    def test_only_documented_answer_keys_are_kept(self):
        answer = {"type": "text", "value": "v", "confidence": 0.9, "valid": True, "complete": True,
                  "identifier_spelling_attempt": {"value": "v2"}, "retry_input_tokens": 9, "failure_reason": "x"}
        assert up.strip_diagnostics(answer) == {"type": "text", "value": "v", "confidence": 0.9, "valid": True,
                                                "complete": True}

    def test_output_dlp_reads_every_string_in_an_answer(self):
        answers = {"id": {"type": "text", "value": "ok", "identifier_spelling_attempt": {"value": "123-45-6789"},
                          "raw": '"123-45-6789"', "unit": "text"}}
        assert "123-45-6789" in sdlp.answer_text(answers)
        masked = sdlp.redact_answers(answers, [("123-45-6789", "us_ssn")])["id"]
        assert "123-45-6789" not in json.dumps(masked) and masked["unit"] == "text" and masked["value"] == "ok"

    async def test_a_full_gateway_queue_is_busy_not_sick(self):
        backend = up.ExtractUpstreamBackend()
        upstream = up.ExtractUpstream(name="c", url="https://m", timeout=0.05)
        gate = backend._gate("c", 1)
        await gate.acquire()                                   # someone else holds the only slot
        try:
            with pytest.raises(ExtractBackendError) as e:
                await backend.extract(upstream, {"state": "s", "fields": {}}, [], concurrency=1)
        finally:
            gate.release()
        assert e.value.status_code == 503



class TestLongPdf:
    """A PDF longer than the model reads (4 pages and images together) is a 422
    that says what to do instead: its text layer as `state`, or OCR first."""

    def test_page_count(self):
        assert w.pdf_page_count(_pdf()) == 1
        assert w.pdf_page_count(_pdf_pages(5)) == 5
        assert w.pdf_page_count(b"%PDF-1.4\n" + b"garbage " * 1000) is None
        assert w.pdf_page_count(_pdf_pages(150)) == w.PAGE_COUNT_LIMIT + 1     # counting stops there

    async def test_five_pages_are_refused_with_advice(self):
        wire = _validate({**BODY, "documents": [_pages_url(5)]})      # the cheap checks pass
        with pytest.raises(SystemOneValidationError) as e:
            await w.check_pdf_pages(wire, 262_144)
        detail = e.value.detail[0]
        assert detail["loc"] == ["body", "documents"]
        msg = detail["msg"]
        assert "must not exceed 4" in msg and "this request has 5 PDF pages" in msg
        assert "text layer" in msg and "put it in state" in msg and "262,144 characters" in msg
        assert "POST /v1/ocrmd, which returns the text as Markdown" in msg and "4 at most" in msg

    async def test_pages_and_images_count_together_across_documents(self):
        wire = _validate({**BODY, "images": [_png_url()] * 2, "documents": [_pages_url(3)]})
        with pytest.raises(SystemOneValidationError) as e:
            await w.check_pdf_pages(wire)
        assert "this request has 3 PDF pages and 2 images" in e.value.detail[0]["msg"]
        wire = _validate({**BODY, "documents": [_pages_url(3), _pages_url(2)]})
        with pytest.raises(SystemOneValidationError) as e:
            await w.check_pdf_pages(wire)
        assert "this request has 5 PDF pages" in e.value.detail[0]["msg"]

    @pytest.mark.parametrize("images,documents", [(0, [4]), (2, [2]), (3, [1]), (0, [1, 1, 1, 1]), (4, [])])
    async def test_up_to_four_go_through(self, images, documents):
        wire = _validate({**BODY, "images": [_png_url()] * images, "documents": [_pages_url(n) for n in documents]})
        await w.check_pdf_pages(wire)

    async def test_a_very_long_pdf_is_counted_only_so_far(self):
        wire = _validate({**BODY, "documents": [_pages_url(150)]})
        with pytest.raises(SystemOneValidationError) as e:
            await w.check_pdf_pages(wire)
        assert f"more than {w.PAGE_COUNT_LIMIT} PDF pages" in e.value.detail[0]["msg"]

    async def test_a_pdf_that_cannot_be_counted_goes_on(self):
        broken = "data:application/pdf;base64," + base64.b64encode(b"%PDF-1.4\n" + b"x" * 2000).decode()
        await w.check_pdf_pages(_validate({**BODY, "documents": [broken]}))

    async def test_counting_that_takes_too_long_goes_on(self):
        import time

        slow = lambda data: time.sleep(0.5) or 9   # noqa: E731
        with patch.object(w, "pdf_page_count", slow):
            await w.check_pdf_pages(_validate({**BODY, "documents": [_pages_url(9)]}), timeout=0.05)

    async def test_the_route_refuses_before_quota_dlp_or_the_model(self):
        with pytest.raises(HTTPException) as e:
            await _call({**BODY, "documents": [_pages_url(21)]})
        assert e.value.status_code == 422 and "this request has 21 PDF pages" in e.value.detail[0]["msg"]
        assert "POST /v1/ocrmd" in e.value.detail[0]["msg"]
        e.value.mocks.quota.assert_not_awaited()
        e.value.mocks.screen.assert_not_awaited()
        e.value.mocks.backend.extract.assert_not_awaited()

    async def test_the_model_servers_own_page_refusal_gets_the_same_advice(self):
        message = "PDF pages and images together must not exceed 4"
        handler = lambda r: httpx.Response(422, json={"detail": message})  # noqa: E731
        with pytest.raises(SystemOneValidationError) as e:
            await TestUpstreamClient()._call(handler)
        msg = e.value.detail[0]["msg"]
        assert msg.startswith("rejected by extraction model 'clairic': " + message)
        assert "text layer" in msg and "POST /v1/ocrmd" in msg
        assert "ocr" not in e.value.audit_message.lower()


# --------------------------------------------------------------------------
# 9. The audit log keeps System One requests and answers, as it does chat's
# --------------------------------------------------------------------------

def _media_dirs(root: Path) -> list[Path]:
    base = root / "request_images"
    return sorted(p for p in base.iterdir()) if base.exists() else []


class TestSystemOneAudit:
    async def test_the_answer_is_kept_in_the_responses_row(self):
        m = await _call(BODY)
        m.crud.create_response.assert_awaited_once()
        args, kw = m.crud.create_response.call_args.args, m.crud.create_response.call_args.kwargs
        assert args == (m.db, 55) and kw["finish_reason"] == "stop"
        kept = json.loads(kw["content"])
        assert kept["model"] == "clairic" and kept["upstream_model"] == "clairic"
        assert kept["answers"] == m.result["answers"]                     # diagnostics stripped, as returned
        assert kept["truncated"] is False and kept["usage"]["input_tokens"] == 2008

    async def test_diagnostics_are_kept_when_the_server_returns_them(self):
        m = await _call(BODY, cfg={"diagnostics": True})
        kept = json.loads(m.crud.create_response.call_args.kwargs["content"])
        assert kept["answers"]["vendor"]["decoder"] == "parallel-ar-json-scalar-v1"

    async def test_images_and_pdfs_are_written_to_files_like_chat_images(self, tmp_path):
        raw = base64.b64encode(_png()).decode()
        body = {**BODY, "images": [_png_url(), {"content_type": "image/png", "base64": raw, "rotation": 90}],
                "documents": [_pdf_url("Hello")]}
        m = await _call(body)
        record = m.crud.create_request.call_args.kwargs["messages"]
        assert record["state"] == STATE and record["fields"] == BODY["fields"]
        assert "base64" not in json.dumps(record)                           # files, not inline data
        first, second = record["images"]
        assert first["content_type"] == "image/png" and first["bytes"] == len(_png())
        assert second["rotation"] == 90 and second["file"].endswith("/image1.png")
        document = record["documents"][0]
        assert document["content_type"] == "application/pdf" and document["file"].endswith("/document0.pdf")
        (folder,) = _media_dirs(tmp_path)                                     # one folder per request
        assert (folder / "image0.png").read_bytes() == _png()
        assert (folder / "document0.pdf").read_bytes() == _pdf("Hello")
        assert first["file"] == f"file://{folder / 'image0.png'}"

    async def test_the_original_request_is_kept_though_the_model_saw_it_redacted(self):
        m = await _call(BODY, screen=sdlp.Screening(redactions=[(SECRET, "organization")]),
                        answer=_answer(answers={"vendor": {"value": "x"}, "total": {"value": 1.0}}))
        assert SECRET not in json.dumps(m.backend.extract.call_args.args[1])
        assert m.crud.create_request.call_args.kwargs["messages"]["state"] == STATE

    async def test_the_original_answer_is_kept_though_the_caller_got_it_masked(self):
        async def screen(db, text):
            if SECRET in text and "invoice" not in text.lower():
                return sdlp.Screening(redactions=[(SECRET, "organization")])
            return None

        m = await _call({**BODY, "images": [_png_url()]}, screen=screen)
        assert m.result["answers"]["vendor"]["value"] == "[REDACTED: organization]"
        kept = json.loads(m.crud.create_response.call_args.kwargs["content"])
        assert kept["answers"]["vendor"]["value"] == SECRET

    async def test_a_request_dlp_blocked_on_input_is_kept_with_no_answer(self):
        with pytest.raises(HTTPException) as e:
            await _call(BODY, screen=sdlp.Screening(block=_block()))
        mocks = e.value.mocks
        assert mocks.crud.create_request.call_args.kwargs["messages"]["state"] == STATE
        mocks.crud.create_response.assert_not_awaited()

    async def test_an_answer_dlp_blocked_on_output_is_kept_and_marked(self):
        async def screen(db, text):
            return sdlp.Screening(block=_block()) if SECRET in text and "invoice" not in text.lower() else None

        with pytest.raises(HTTPException) as e:
            await _call({**BODY, "images": [_png_url()]}, screen=screen)
        mocks = e.value.mocks
        kw = mocks.crud.create_response.call_args.kwargs
        assert kw["finish_reason"] == "dlp_blocked" and json.loads(kw["content"])["answers"]["vendor"]["value"] == SECRET
        assert mocks.crud.update_request_failed.call_args.args[2].startswith("Response blocked by DLP policy")

    async def test_a_failed_answer_keeps_the_request_and_writes_no_response(self):
        with pytest.raises(HTTPException) as e:
            await _call(BODY, extract=ExtractBackendError("extraction model 'clairic' returned HTTP 500", 502))
        assert e.value.mocks.crud.create_request.call_args.kwargs["messages"]["state"] == STATE
        e.value.mocks.crud.create_response.assert_not_awaited()

    async def test_a_fallback_shares_one_record_and_one_set_of_files(self, tmp_path):
        async def extract(upstream, payload, names, concurrency):
            if upstream.name == "clairic":
                raise ExtractBackendError("extraction model 'clairic' returned HTTP 500", 502)
            return _answer()

        flash = up.ExtractUpstream(name="flash", url="https://n:8001", model="clairic-flash", images=True)
        m = await _call({**BODY, "images": [_png_url()]}, extract=extract,
                        cfg={"fallbacks": {"clairic": "flash"}, "upstreams": {**_UPSTREAMS, "flash": flash}})
        assert m.result["model"] == "flash"
        first, second = (c.kwargs["messages"] for c in m.crud.create_request.call_args_list)
        assert first == second and first["images"][0]["file"]
        assert len(_media_dirs(tmp_path)) == 1
        m.crud.create_response.assert_awaited_once()                       # for the answer, on the second row

    async def test_a_request_refused_before_any_row_leaves_no_files(self, tmp_path):
        with pytest.raises(HTTPException) as e:
            await _call({**BODY, "documents": [_pages_url(9)]})               # refused for its length
        e.value.mocks.crud.create_request.assert_not_awaited()
        assert _media_dirs(tmp_path) == []

    async def test_with_the_policy_off_nothing_is_kept_and_no_files_are_written(self, audit_policy, tmp_path):
        audit_policy.audit_log_prompts = audit_policy.audit_log_responses = False
        m = await _call({**BODY, "images": [_png_url()]})
        assert m.crud.create_request.call_args.kwargs["messages"] is None
        assert m.crud.create_response.call_args.kwargs["content"] is None
        assert _media_dirs(tmp_path) == []

    async def test_responses_alone(self, audit_policy):
        audit_policy.audit_log_prompts = False
        m = await _call(BODY)
        assert m.crud.create_request.call_args.kwargs["messages"] is None
        assert json.loads(m.crud.create_response.call_args.kwargs["content"])["answers"]

    async def test_a_capture_failure_never_fails_the_request(self):
        with patch.object(saudit, "_write_media", side_effect=RuntimeError("disk full")):
            m = await _call({**BODY, "images": [_png_url()]})
        assert m.result["answers"]["vendor"]["value"] == SECRET
        assert m.crud.create_request.call_args.kwargs["messages"] is None

    async def test_decisions_keep_the_original_request_and_the_answer(self):
        m = await _decide(_DEC_BODY, screen=sdlp.Screening(redactions=[("Jane Roe", "person")]))
        assert "Jane Roe" not in m.upstream.answer.call_args.args[1]       # the model saw it masked
        record = m.crud.create_request.call_args.kwargs["messages"]
        assert record == {"systemone": "decisions", **_DEC_BODY}
        # The response the caller received, its DLP note included.
        kept = json.loads(m.crud.create_response.call_args.kwargs["content"])
        assert kept == m.result and kept["metadata"]["dlp"] == {"action": "redacted", "categories": ["person"]}

    async def test_a_decision_dlp_blocked_is_kept(self):
        with pytest.raises(HTTPException) as e:
            await _decide(_DEC_BODY, screen=sdlp.Screening(block=_block()))
        record = e.value.mocks.crud.create_request.call_args.kwargs["messages"]
        assert record["state"] == _DEC_BODY["state"] and record["questions"] == _DEC_BODY["questions"]

    async def test_decision_images_are_written_to_files(self, tmp_path):
        m = await _decide({**_DEC_BODY, "images": [_png_url()]}, images=True)
        record = m.crud.create_request.call_args.kwargs["messages"]
        (folder,) = _media_dirs(tmp_path)
        assert record["images"][0]["file"] == f"file://{folder / 'image0.png'}"
        assert (folder / "image0.png").read_bytes() == _png()


class TestAuditHelpers:
    def test_media_items_are_split_into_type_data_and_the_rest(self):
        assert saudit._split("data:image/PNG;base64,AAAA") == ("image/png", "AAAA", {})
        assert saudit._split({"content_type": "image/jpeg", "base64": "AAAA", "rotation": 180}) == (
            "image/jpeg", "AAAA", {"rotation": 180})
        assert saudit._split(42) == (None, None, {}) and saudit._split("https://x/y.png") == (None, None, {})

    def test_an_unrecognized_item_is_noted_not_fatal(self, tmp_path):
        record = saudit._write_media({"state": "s", "images": [42]})
        assert record["images"] == [{"content_type": None, "file": None, "error": "unrecognized item"}]
        assert _media_dirs(tmp_path) == []

    def test_a_long_answer_is_truncated_for_the_column(self, monkeypatch):
        monkeypatch.setattr(saudit, "MAX_RESPONSE_CHARS", 50)
        text = saudit.response_text({"answers": "x" * 500})
        assert len(text) < 120 and text.endswith("(truncated for the audit log)")

    async def test_the_record_is_built_once(self, tmp_path):
        lazy = saudit.LazyRecord("extract", {**BODY, "images": [_png_url()]})
        first, second = await lazy.get(), await lazy.get()
        assert first is second and len(_media_dirs(tmp_path)) == 1


# --------------------------------------------------------------------------
# 9. Scheduled copies (core/scheduler/upstream_dispatch.py)
# --------------------------------------------------------------------------

_COPY_URLS = {21: "https://m:8001", 82: "https://marten:8001"}


def _copy_rows(max_concurrent=1, ids=(21, 82)):
    from backend.app.db.models import Backend, BackendEngine, BackendStatus

    return [Backend(id=i, name=f"clairic-{i}", url=_COPY_URLS[i], engine=BackendEngine.EXTRACT,
                    status=BackendStatus.HEALTHY, max_concurrent=max_concurrent, current_concurrent=0,
                    priority=0, throughput_score=1.0, gpu_memory_gb=None) for i in ids]


def _scheduled_registry(ids=(21, 82)):
    """clairic's copies are registered and healthy; flash is not registered."""
    from backend.app.core.scheduler.upstream_dispatch import Replica

    copies = tuple(Replica(i, _COPY_URLS[i], f"key-{i}") for i in ids)
    reg = _registry()
    reg.upstream_plan = AsyncMock(side_effect=lambda engine, servers, db: (
        ServerPlan(scheduled=copies) if servers[0][0] == "https://m:8001"
        else ServerPlan(direct=DirectServer(*servers[0]))))
    reg.is_backend_available = AsyncMock(return_value=True)
    reg.get_gpu_utilizations = AsyncMock(return_value={})
    reg.latency_tracker.get_all_latencies = AsyncMock(return_value={})
    reg.latency_tracker.record_latency = AsyncMock()
    return reg


class _Scheduler:
    """A real scheduler for the route, over stub backend rows."""

    def __init__(self, rows):
        from backend.app.core.scheduler.policy import SchedulerPolicy

        self.sched, self.rows = SchedulerPolicy(), {r.id: r for r in rows}

    def __enter__(self):
        from contextlib import ExitStack

        from backend.app.core.scheduler import policy, routing
        from backend.app.core.scheduler import upstream_dispatch as ud

        async def load(ids):
            return [self.rows[i] for i in ids if i in self.rows]

        self._stack = ExitStack()
        for target, name, value in ((policy, "get_scheduler", lambda: self.sched), (ud, "_load_backends", load),
                                    (ud, "_user_weight", AsyncMock(return_value=("", 1.0))),
                                    (routing.redis_client, "_redis", None), (routing.redis_client, "_available", False),
                                    (routing.redis_client, "_adm_snapshot", None)):
            self._stack.enter_context(patch.object(target, name, value))
        return self

    def __exit__(self, *exc):
        self._stack.close()

    def depth(self, backend_id):
        return self.sched.router._backend_queue_depths.get(backend_id, 0)

    async def idle(self):
        return all(self.depth(i) == 0 for i in self.rows) and not await self.sched.router.queue.get_all_jobs()


def _crud_with_uuid():
    crud = _crud()
    crud.create_request = AsyncMock(return_value=MagicMock(id=55, request_uuid="5c1f0e3a-row"))
    return crud


def _short_wait(seconds=0.3):
    import dataclasses

    return {"upstreams": {**_UPSTREAMS, "clairic": dataclasses.replace(_UPSTREAMS["clairic"], timeout=seconds)}}


class TestScheduledReplicas:
    async def test_registered_copies_are_scheduled_and_the_process_gate_is_skipped(self):
        reg = _scheduled_registry()
        with _Scheduler(_copy_rows()) as s:
            m = await _call(BODY, registry=reg, crud=_crud_with_uuid())
            upstream = m.backend.extract.call_args.args[0]
            assert m.backend.extract.call_args.kwargs["concurrency"] is None       # the scheduler holds the limit
            backend_id = m.crud.update_request_started.call_args.kwargs["backend_id"]
            assert upstream.url == _COPY_URLS[backend_id] and upstream.api_key == f"key-{backend_id}"
            assert upstream.name == "clairic" and upstream.model == "clairic"     # the rest of the setting is shared
            assert m.crud.update_request_completed.call_args.kwargs["backend_id"] == backend_id
            reg.report_live_success.assert_awaited_once_with(backend_id)
            charged = m.crud.update_quota_usage.call_args.args[2]
            assert s.sched.router.fair_share._user_states[1].recent_tokens == charged   # fair share sees the cost
            assert await s.idle()
        assert m.result["model"] == "clairic" and "fallback" not in m.result["metadata"]

    async def test_a_failing_copy_fails_over_inside_the_same_request(self):
        reg = _scheduled_registry()
        urls = []

        async def extract(upstream, payload, names, concurrency):
            urls.append(upstream.url)
            if len(urls) == 1:
                raise ExtractBackendError("extraction model 'clairic' is unreachable", 502)
            return _answer()

        with _Scheduler(_copy_rows()) as s:
            m = await _call(BODY, registry=reg, extract=extract, crud=_crud_with_uuid())
            assert await s.idle()
        assert len(urls) == 2 and urls[0] != urls[1]
        first = next(i for i, u in _COPY_URLS.items() if u == urls[0])
        second = next(i for i, u in _COPY_URLS.items() if u == urls[1])
        reg.report_live_failure.assert_awaited_once_with(first)
        assert m.result["model"] == "clairic" and "fallback" not in m.result["metadata"]
        m.crud.create_request.assert_awaited_once()                    # one request, one row
        m.crud.update_request_failed.assert_not_awaited()
        assert m.crud.update_request_completed.call_args.kwargs["backend_id"] == second

    async def test_a_timeout_is_not_retried_on_another_copy(self):
        with _Scheduler(_copy_rows()) as s:
            with pytest.raises(HTTPException) as e:
                await _call(BODY, registry=_scheduled_registry(), crud=_crud_with_uuid(),
                            extract=ExtractBackendError("extraction model 'clairic' timed out", 504))
            assert await s.idle()
        assert e.value.status_code == 504
        assert e.value.mocks.backend.extract.await_count == 1
        assert e.value.mocks.crud.update_request_failed.call_args.kwargs["error_code"] == "504"

    async def test_when_every_copy_fails_the_fallback_answers(self):
        with _Scheduler(_copy_rows()) as s:
            calls = []

            async def extract(upstream, payload, names, concurrency):
                calls.append((upstream.name, concurrency))
                if upstream.name == "clairic":
                    raise ExtractBackendError("extraction model 'clairic' returned HTTP 500", 502)
                return _answer()

            m = await _call(BODY, cfg={"fallbacks": {"clairic": "flash"}}, registry=_scheduled_registry(),
                            extract=extract, crud=_crud_with_uuid())
            assert await s.idle()
        assert calls == [("clairic", None), ("clairic", None), ("flash", 4)]    # both copies, then flash, gated
        assert m.result["model"] == "flash" and m.result["metadata"]["fallback"]["requested"] == "clairic"

    async def test_copies_busy_for_the_whole_wait_is_503_and_nothing_is_dialed(self):
        from backend.app.core.scheduler.queue import JobModality
        from backend.app.core.scheduler.upstream_dispatch import Replica, UpstreamDispatch

        rows = _copy_rows(ids=(21,))
        with _Scheduler(rows) as s:
            holder = UpstreamDispatch(model="extract:clairic", modality=JobModality.EXTRACT,
                                      replicas=[Replica(21, _COPY_URLS[21])], user=MagicMock(id=9), api_key_id=1,
                                      request_uuid="holder", registry=_scheduled_registry(ids=(21,)))
            held = await holder.claim(1)
            with pytest.raises(HTTPException) as e:
                await _call(BODY, cfg=_short_wait(), registry=_scheduled_registry(ids=(21,)), crud=_crud_with_uuid())
            assert e.value.status_code == 503 and e.value.headers == {"Retry-After": "2"} and "busy" in e.value.detail
            e.value.mocks.backend.extract.assert_not_awaited()
            e.value.mocks.crud.update_request_started.assert_not_awaited()      # never left the queue
            assert e.value.mocks.crud.update_request_failed.call_args.kwargs["error_code"] == "503"
            # With a fallback configured, the busy model hands the request on.
            m = await _call(BODY, cfg={**_short_wait(), "fallbacks": {"clairic": "flash"}},
                            registry=_scheduled_registry(ids=(21,)), crud=_crud_with_uuid())
            assert m.result["model"] == "flash"
            await holder.succeeded(held, 1)
            assert await s.idle()

    async def test_a_client_that_leaves_gives_the_slot_back(self):
        entered = asyncio.Event()

        async def extract(upstream, payload, names, concurrency):
            entered.set()
            await asyncio.sleep(60)

        with _Scheduler(_copy_rows(ids=(21,))) as s:
            crud = _crud_with_uuid()
            task = asyncio.create_task(_call(BODY, registry=_scheduled_registry(ids=(21,)), extract=extract,
                                             crud=crud))
            await asyncio.wait_for(entered.wait(), 2)
            assert s.depth(21) == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await s.idle()
        assert crud.update_request_failed.call_args.kwargs["error_code"] == "499"
