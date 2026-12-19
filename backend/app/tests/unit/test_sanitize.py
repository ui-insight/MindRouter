"""Unit tests for admin-HTML sanitization (core/sanitize.py).

F-361b56cc2c: the use agreement is admin-authored HTML rendered with |safe
into every dashboard user's page, so a stored <script>/on*/javascript: is a
stored-XSS primitive against all viewers. sanitize_admin_html strips active
content. The module has no heavy imports, so it loads directly.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_SAN_PATH = Path(__file__).resolve().parents[2] / "core" / "sanitize.py"


def _load():
    spec = importlib.util.spec_from_file_location("sanitize_under_test", _SAN_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sanitize_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def san():
    return _load()


def test_strips_script_tag(san):
    out = san.sanitize_admin_html('<p>ok</p><script>alert(1)</script>')
    assert "<script" not in out.lower()
    assert "<p>ok</p>" in out


def test_strips_iframe_object_embed(san):
    out = san.sanitize_admin_html(
        '<iframe src="//evil"></iframe><object data="x"></object>safe'
    )
    assert "<iframe" not in out.lower()
    assert "<object" not in out.lower()
    assert "safe" in out


def test_strips_inline_event_handlers(san):
    out = san.sanitize_admin_html('<a href="#" onclick="steal()">x</a>')
    assert "onclick" not in out.lower()
    assert "<a" in out  # the anchor itself is preserved


def test_neutralizes_javascript_uri(san):
    out = san.sanitize_admin_html('<a href="javascript:alert(1)">x</a>')
    assert "javascript:" not in out.lower()
    assert "unsafe:" in out


def test_preserves_plain_formatting(san):
    out = san.sanitize_admin_html(
        "<h2>Terms</h2><p>Some <strong>bold</strong> text.</p>"
        "<ul><li>one</li><li>two</li></ul>"
    )
    assert "<h2>Terms</h2>" in out
    assert "<strong>bold</strong>" in out
    assert "<li>one</li>" in out


def test_empty_and_none_return_empty(san):
    assert san.sanitize_admin_html("") == ""
    assert san.sanitize_admin_html(None) == ""


def test_routes_render_agreement_sanitized():
    """The two user-facing agreement routes pass the text through
    sanitize_admin_html before |safe rendering (F-361b56cc2c)."""
    routes = (Path(__file__).resolve().parents[2] / "dashboard" / "routes.py").read_text()
    # Both render sites sanitize; neither passes agreement["text"] raw.
    assert routes.count("sanitize_admin_html(agreement[\"text\"])") == 2
    assert "from backend.app.core.sanitize import sanitize_admin_html" in routes