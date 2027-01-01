"""Text from outside is shown as text, never run as HTML or script (2.9.144).

Model names, error texts, answers, file names and titles come from model
servers, from other people and from the web. These tests render the public
models page with hostile values and hold every template to the rules that keep
such text harmless. They cannot run a page's script: when a page builds HTML in
JavaScript, open it with a hostile value in a browser too.
"""

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

TEMPLATES = Path(__file__).resolve().parents[2] / "dashboard" / "templates"
PAGES = {str(p.relative_to(TEMPLATES)): p.read_text() for p in sorted(TEMPLATES.rglob("*.html"))}
SCRIPT = "x</script><script>alert(1)</script>"
QUOTE = "x'+alert(1)+'"


# -- rules for every template --------------------------------------------------


@pytest.mark.parametrize("page", PAGES)
def test_no_value_is_written_into_the_script_text_of_a_handler(page):
    """onclick="f('{{ name }}')" is not safe: the browser turns &#39; back into '
    before it runs the handler. Put the value into data-name="{{ name }}" and use
    this.dataset.name, or write {{ name|tojson }} in a handler with single quotes."""
    harmless = {"k.key_prefix", "loop.index", "req.id"}  # made by the gateway itself
    handlers = re.findall(r"""\son[a-z]+=("[^"]*"|'[^']*')""", PAGES[page])
    in_quotes = [
        value.strip()
        for handler in handlers
        for value in re.findall(r"""['"`][^'"`{}]*\{\{(.*?)\}\}""", handler[1:-1])
    ]
    assert [v for v in in_quotes if v not in harmless and "|tojson" not in v.replace(" ", "")] == []
    # tojson writes double quotes, so the handler itself must use single ones
    assert [h for h in handlers if h[0] == '"' and re.search(r"\|\s*tojson", h)] == []


def test_only_cleaned_html_is_marked_as_safe():
    """`|safe` switches the escaping off. Each of these values goes through
    core/sanitize.py or the mini_md filter first."""
    found = {
        (page, " ".join(value.split()))
        for page, source in PAGES.items()
        for value in re.findall(r"\{\{(.*?)\}\}", source, re.S)
        if re.search(r"\|\s*safe\b", value)
    }
    assert found == {
        ("admin/models.html", "first.description|mini_md|safe"),
        ("admin/settings.html", "agreement_html|safe if agreement_html else '<em class=\"text-muted\">No agreement text configured.</em>'|safe"),
        ("blog/post.html", "content_html | safe"),
        ("chat.html", "chat_notice.html|safe"),
        ("public/guide.html", "guide.html|safe"),
        ("user/agreement.html", "agreement_text|safe"),
        ("user/use_agreement.html", "agreement_text|safe"),
    }


@pytest.mark.parametrize("page", [p for p, source in PAGES.items() if "function escapeHtml(" in source])
def test_every_escape_helper_covers_quotes(page):
    """Without them the text is safe between tags, but not in an attribute."""
    helper = PAGES[page].split("function escapeHtml(")[1][:400]
    assert "&quot;" in helper and "&#39;" in helper


@pytest.mark.parametrize("page, harmless", [
    ("admin/models.html", {"cardId", "nq.backendId", "totalModels", "backendId", "html", "(isError ? 'alert-danger' : 'alert-success')"}),
    ("public/models.html", {
        "logo", "DEFAULT_LOGO", "hfIcon", "subtitle", "icon", "label", "chipsHtml", "descBody", "m.backend_count", "m.embedding_dimensions",
        "chips.join('')", "caps.join('')", "stats.join(' ')", "(m.context_length/1024).toFixed(0)", "(m.model_max_context/1024).toFixed(0)",
        "inlineFmt(bullet[1])", "inlineFmt(trimmed)", "type",
    }),
])
def test_html_built_on_the_models_pages_escapes_its_values(page, harmless):
    """Every value put into a string with a tag is escaped, or made by the page."""
    script = PAGES[page].split("{% block extra_js %}")[-1] if "{% block extra_js %}" in PAGES[page] else PAGES[page]
    lines = [line for line in script[script.index("<script>"):].splitlines() if re.search(r"<\w|</\w|class=|data-", line)]
    values = [v for line in lines for v in re.findall(r"\$\{((?:[^{}])*)\}", line)]
    values += [v.strip() for line in lines for v in re.findall(r"' \+ (.+?)(?= \+ ?'| \+$|, (?:true|false)\);)", line)]
    unknown = {v for v in values if not v.startswith("escapeHtml(") and v not in harmless and not v.startswith("m.is_alias ?")}
    assert unknown == set() and len(values) > 8


@pytest.mark.parametrize("page, safe_line", [
    ("admin/audit.html", "CSS.escape(focusUuid)"),
    ("admin/blog_edit.html", "        url = escapeHtml(url);\n        filename = escapeHtml(filename);\n"),
    ("admin/dlp.html", "div.querySelector('.sev-category').value = cat;"),
    ("admin/dlp.html", "div.querySelector('input').value = cat;"),
    ("admin/email.html", "badge.textContent = newUser.username + ' ';"),
    ("admin/search_config.html", "{% if (r.url or '').startswith(('https://', 'http://')) %}<a href=\"{{ r.url }}\""),
    ("user/images.html", "+ escapeHtml(name || 'image') +"),
    ("user/images.html", "${escapeHtml(img.size)}"),
])
def test_other_places_that_build_html(page, safe_line):
    """File names, user names and search results on pages without a rule of their own."""
    assert safe_line in PAGES[page]


def test_the_code_examples_quote_the_model_name():
    """People paste them into a terminal: a ' in a name must not end the text there."""
    page = PAGES["public/models.html"]
    assert page.count('"model": ${shellName},') == 2 and page.count("model=${codeName},") == 2
    assert """const shellName = codeName.replace(/'/g, "'\\\\''");""" in page
    assert '"${m.name}"' not in page


def test_an_answer_cannot_bring_its_own_styles_forms_or_ids():
    chat = PAGES["chat.html"]
    assert chat.count("DOMPurify.sanitize(html, ANSWER_HTML)") == chat.count("DOMPurify.sanitize(") == 2
    rules = chat.split("const ANSWER_HTML = {")[1].split("};")[0]
    for rule in ("FORBID_TAGS: ['style', 'form', 'dialog', 'button', 'select', 'textarea']", "FORBID_ATTR: ['style', 'for', 'popover', 'popovertarget']",
                 "ALLOW_DATA_ATTR: false", "SANITIZE_NAMED_PROPS: true"):
        assert rule in rules
    # Bootstrap's classes would do what styles are forbidden for
    assert "filter(c => c.startsWith('language-'))" in chat
    # A drawing or a formula can be larger than its box. The box is as wide as the
    # message, or the first digits of a list that starts at 1969 would be cut off.
    assert re.search(r"\.message-content \{[^}]*overflow-x: auto;[^}]*overflow-y: hidden;", chat)
    for side in ("1.5rem", "0.6rem"):
        assert re.search(r"\.message \{[^}]*padding: [\d.]+rem %s;" % side, chat)
        assert re.search(r"\.message-content \{[^}]*padding: 0\.5rem %s;\s+margin: -0\.5rem -%s;" % (side, side), chat)
    assert "if (node.nodeName === 'INPUT' && node.getAttribute('type') !== 'checkbox') { node.remove(); return; }" in chat
    # Older versions let crafted HTML through; the checksum keeps the file as it was tested.
    version, integrity = re.search(r'dompurify@([\d.]+)/dist/purify\.min\.js" integrity="(sha384-[^"]+)" crossorigin="anonymous"', chat).groups()
    assert tuple(map(int, version.split("."))) >= (3, 5, 0) and len(integrity) == 71


# -- the public models page ----------------------------------------------------


class _Scripts(HTMLParser):
    """The texts of the <script> elements, cut where a browser cuts them."""

    def __init__(self, page):
        super().__init__()
        self.scripts, self._inside = [], False
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self._inside = True
            self.scripts.append("")

    def handle_endtag(self, tag):
        self._inside = self._inside and tag != "script"

    def handle_data(self, data):
        if self._inside:
            self.scripts[-1] += data


async def _models_page(monkeypatch, *models):
    from starlette.requests import Request

    from backend.app.core import redis_client
    from backend.app.dashboard import routes

    monkeypatch.setattr(routes, "get_session_user_id", lambda request: None)
    registry = NS(
        get_healthy_backends=AsyncMock(return_value=[NS(id=1, engine=routes.BackendEngine.OLLAMA)]),
        get_backend_models=AsyncMock(return_value=list(models)),
    )
    monkeypatch.setattr(routes, "get_registry", lambda: registry)
    monkeypatch.setattr(routes.crud, "get_all_model_aliases", AsyncMock(return_value=[]))
    usage = [{"model": m.name, "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2} for m in models]
    monkeypatch.setattr(redis_client, "is_available", lambda: True)
    monkeypatch.setattr(redis_client, "_redis", NS(get=AsyncMock(return_value=json.dumps(usage))))
    request = Request({"type": "http", "method": "GET", "path": "/models", "headers": [], "query_string": b"", "session": {}})
    return (await routes.models_catalog(request, db=MagicMock())).body.decode()


def _model(**values):
    fields = ("name family parameter_count quantization context_length model_max_context embedding_length model_format "
              "description model_url huggingface_url supports_multimodal supports_thinking supports_tools modality")
    return NS(**{**dict.fromkeys(fields.split()), **values})


class TestPublicModelsPage:
    async def test_no_text_of_a_model_can_leave_the_script(self, monkeypatch):
        page = await _models_page(monkeypatch, _model(name=SCRIPT, quantization=SCRIPT, description=SCRIPT), _model(name=QUOTE))
        clean = await _models_page(monkeypatch, _model(name="plain"))
        scripts, expected = _Scripts(page).scripts, _Scripts(clean).scripts
        assert len(scripts) == len(expected)  # none was cut short, none was added
        (data,) = [s for s in scripts if "const MODELS = " in s]
        models = json.loads(data.split("const MODELS = ")[1].split(";\n")[0])
        assert {m["name"] for m in models} == {SCRIPT, QUOTE}  # and the names are unchanged
        totals = json.loads(data.split("const TOKEN_TOTALS = ")[1].split(";\n")[0])
        assert {t["model"] for t in totals} == {SCRIPT, QUOTE}

    async def test_only_web_links_are_given_to_the_page(self, monkeypatch):
        page = await _models_page(
            monkeypatch,
            _model(name="bad", model_url="javascript:alert(1)", huggingface_url="data:text/html,x"),
            _model(name="good", model_url="https://example.org/m", huggingface_url="https://huggingface.co/a/b"),
        )
        models = {m["name"]: m for m in json.loads(page.split("const MODELS = ")[1].split(";\n")[0])}
        assert (models["bad"]["model_url"], models["bad"]["huggingface_url"]) == (None, None)
        assert (models["good"]["model_url"], models["good"]["huggingface_url"]) == ("https://example.org/m", "https://huggingface.co/a/b")

    async def test_an_embedding_model_without_embed_in_its_name(self, monkeypatch):
        from backend.app.db.models import Modality

        page = await _models_page(monkeypatch, _model(name="bge-m3", modality=Modality.EMBEDDING), _model(name="qwen3"))
        models = {m["name"]: m for m in json.loads(page.split("const MODELS = ")[1].split(";\n")[0])}
        assert {n: m["capabilities"]["embeddings"] for n, m in models.items()} == {"bge-m3": True, "qwen3": False}


def test_the_admin_page_shows_only_web_links_of_a_model():
    """A link saved before the check existed can still be anything."""
    from backend.app.dashboard.routes import templates

    links = re.findall(r'href="(\{\{ first\.model_url.*?\}\})"', PAGES["admin/models.html"])
    assert len(links) == 1 and "{% if first.model_url|safe_link %}" in PAGES["admin/models.html"]
    for saved, shown in (("javascript:alert(1)", "None"), ("https://example.org/m", "https://example.org/m")):
        assert templates.env.from_string(links[0]).render(first=NS(model_url=saved)) == shown


async def test_only_web_links_are_saved_for_a_model(monkeypatch):
    from backend.app.dashboard import routes

    monkeypatch.setattr(routes, "get_session_user_id", lambda request: 1)
    monkeypatch.setattr(routes.crud, "get_user_by_id", AsyncMock(return_value=NS(group=NS(is_admin=True))))
    monkeypatch.setattr(routes.crud, "log_admin_action", AsyncMock())
    save = AsyncMock()
    monkeypatch.setattr(routes.crud, "update_model_overrides_by_name", save)
    others = dict.fromkeys(("family parameter_count quantization context_length embedding_length head_count layer_count "
                            "feed_forward_length model_format parent_model capabilities description").split())
    for link, saved in (("javascript:alert(1)", None), (" https://example.org/m ", "https://example.org/m"), ("", None)):
        await routes.update_model_metadata(NS(headers={}, client=None), model_name="m", model_url=link, huggingface_url=link, db=AsyncMock(), **others)
        assert (save.await_args.args[2]["model_url"], save.await_args.args[2]["huggingface_url"]) == (saved, saved)


# -- the Python side of the other pages ----------------------------------------


@pytest.mark.parametrize("name, download", [("logo.svg", True), ("logo.png", False)])
async def test_an_uploaded_svg_is_a_download_when_opened(monkeypatch, tmp_path, name, download):
    from backend.app.dashboard import routes

    (tmp_path / name).write_text("<svg/>")
    monkeypatch.setattr(routes.branding_service, "asset_path", lambda filename: tmp_path / filename)
    monkeypatch.setattr(routes.branding_service, "storage_dir", lambda: str(tmp_path))
    headers = (await routes.branding_asset(name)).headers
    assert (headers.get("content-disposition"), headers.get("x-content-type-options")) == (("attachment", "nosniff") if download else (None, None))
    assert "immutable" in headers["cache-control"]


@pytest.mark.parametrize("url, taken", [
    ("https://huggingface.co/org/model-7b", True),
    ("https://www.huggingface.co/org/model-7b", True),
    ("https://evil.example/huggingface.co/org/model-7b", False),
    ("https://huggingface.co.evil.example/org/model-7b", False),
    ("http://huggingface.co/org/model-7b", False),
    ('https://huggingface.co/a"onmouseover="alert(1)', False),
    ("javascript:alert(1)//https://huggingface.co/org/model-7b", False),
    (None, False),
])
def test_the_model_card_link_from_a_web_search_leads_to_hugging_face(url, taken):
    from backend.app.services.model_enrichment import _extract_huggingface_url

    assert _extract_huggingface_url([{"url": url}], "model-7b") == (url if taken else None)


async def test_a_scan_server_cannot_put_text_into_its_error():
    from backend.app.services import dlp_scanner

    async def ask(body):
        transport = httpx.MockTransport(lambda request: httpx.Response(503, json=body))
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(dlp_scanner.DlpRemoteOversubscribed) as error:
                await dlp_scanner.scan_gliner_remote("x", url="https://scan", key="k", client=client)
        return str(error.value)

    assert "(queue_depth=64, max_queue=8)" in await ask({"queue_depth": 64, "max_queue": 8})
    assert "(queue_depth=None, max_queue=None)" in await ask({"queue_depth": '" onmouseover="alert(1)', "max_queue": [1]})


async def test_an_alert_mail_shows_categories_as_text(monkeypatch):
    from backend.app.db import crud
    from backend.app.services import dlp_worker, email_service

    monkeypatch.setattr(crud, "get_config_json", AsyncMock(side_effect=lambda db, key, default=None: default))
    monkeypatch.setattr(dlp_worker, "_alert_recipients", AsyncMock(return_value=["a@example.org"]))
    monkeypatch.setattr(dlp_worker, "_email_allowed", lambda severity: (True, 0))
    monkeypatch.setattr(email_service, "get_smtp_config", AsyncMock(return_value={}))
    monkeypatch.setattr(email_service, "is_smtp_configured", lambda config: True)
    monkeypatch.setattr(email_service, "get_base_url", AsyncMock(return_value="https://gateway"))
    send = AsyncMock(return_value=1)
    monkeypatch.setattr(email_service, "send_notification_email", send)
    await dlp_worker._maybe_send_email(
        MagicMock(), NS(categories=['<a href="https://evil.example">sign in</a>'], request_id=5),
        NS(severity="major", scanner="gliner", findings=[], scan_latency_ms=1),
    )
    body = str(send.await_args)
    assert "&lt;a href=" in body and '<a href="https://evil.example"' not in body.split("body_html=")[1]
