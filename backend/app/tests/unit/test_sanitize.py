############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_sanitize.py: the cleaner for HTML shown unescaped
#     (backend/app/core/sanitize.py), and the pages that use it
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""What must not run, and what must stay."""

from html.parser import HTMLParser
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.core.sanitize import sanitize_html

RUN = "alert(1)"
SCRIPTS = [
    f"<script>{RUN}</script>",
    f"<svg/onload={RUN}>",
    f"<img/src/onerror={RUN}>",
    f'<img src="x"onerror={RUN}>',
    f"<details/open/ontoggle={RUN}>x</details>",
    f"<input/autofocus/onfocus={RUN}>",
    f"<button/onclick={RUN}>Accept</button>",
    f"<scr<script></script>ipt>{RUN}</scr<script></script>ipt>",
    f'<iframe srcdoc="&lt;script&gt;{RUN}&lt;/script&gt;" ',
    f'<a href="javascript:{RUN}">x</a>',
    f'<a href="javascript&colon;{RUN}">x</a>',
    f'<a href="&#106;avascript:{RUN}">x</a>',
    f'<a href="java&#9;script:{RUN}">x</a>',
    f'<a href="java\nscript:{RUN}">x</a>',
    f'<svg><a xlink:href="java&#10;script:{RUN}"><text y="20">x</text></a></svg>',
    f'<form><button formaction="javascript:{RUN}">x</button></form>',
    f'<noscript><p title="</noscript><img/src/onerror={RUN}>"></noscript>',
    f"<!--><img/src/onerror={RUN}>-->",
    f'<math><mtext><table><mglyph><style><!--</style><img title="--&gt;&lt;img src=1 onerror={RUN}&gt;">',
]


class _Active(HTMLParser):
    """Collects what could run: other tags, event handlers, other link kinds."""

    def __init__(self):
        super().__init__()
        self.found = []

    def handle_starttag(self, tag, attrs):
        if tag not in {"a", "img", "p", "b", "div", "details", "table", "tbody"}:
            self.found.append(tag)
        for name, value in attrs:
            if name.startswith("on") or name in {"srcdoc", "formaction", "xlink:href"}:
                self.found.append(name)
            if name in {"href", "src"} and ":" in (value or "") and not value.startswith(("http", "mailto:", "tel:")):
                self.found.append(value)


def _active(html):
    parser = _Active()
    parser.feed(html)
    parser.close()
    return parser.found


@pytest.mark.parametrize("script", SCRIPTS)
def test_nothing_that_runs_is_left(script):
    out = sanitize_html(f"<p>before</p>{script}")
    assert out.startswith("<p>before</p>") and _active(out) == []


@pytest.mark.parametrize("html", [
    "<h2>Terms</h2><p>Some <strong>bold</strong> and <em>other</em> text.</p><ul><li>one</li></ul><hr>",
    '<h2 id="part-1">Part 1</h2><a href="#part-1">up</a> <a href="/x">in</a> <a href="mailto:a@example.com">mail</a>',
    '<div class="codehilite"><pre><span></span><code><span class="k">def</span></code></pre></div>',
    '<table><thead><tr><th style="text-align:right">n</th></tr></thead><tbody><tr><td colspan="2">1</td></tr></tbody></table>',
    '<img src="/blog/images/a.png" alt="a" width="40" height="30" style="max-width:100%;border-radius:8px">',
    '<details><summary style="cursor:pointer">More</summary>text</details><blockquote>q</blockquote><mark>m</mark>',
    '<p style="color:#b00;margin-top:4px" class="small text-muted" title="t">x</p>',
    '<ol type="a" start="2"><li value="4">lettered</li></ol><center>c</center><p align="center">p</p>',
    '<img src="/a.png" style="display:block;margin:0 auto;float:right">',
    '<table border="1" width="100%"><caption>c</caption><tbody><tr><td align="right">1</td></tr></tbody></table>',
])
def test_formatting_is_kept(html):
    assert sanitize_html(html).replace(' rel="noopener noreferrer"', "") == html


def test_a_style_cannot_place_a_text_over_the_page():
    out = sanitize_html('<div style="position:fixed;inset:0;z-index:9;color:red">x</div>')
    assert out == '<div style="color:red">x</div>'


@pytest.mark.parametrize("empty", ["", None])
def test_no_text_is_an_empty_text(empty):
    assert sanitize_html(empty) == ""


def test_without_nh3_the_tags_are_shown_not_run(monkeypatch):
    """New code on an old image: the gateway starts, and nothing gets through."""
    import sys

    monkeypatch.setitem(sys.modules, "nh3", None)
    assert sanitize_html("<b>x</b><script>") == "&lt;b&gt;x&lt;/b&gt;&lt;script&gt;"


# -- the pages ----------------------------------------------------------------

DIRTY = "<p>Be kind.</p><svg/onload=alert(1)>"


@pytest.fixture
def shown(monkeypatch):
    """Call a page's function; get what its template was given."""
    from backend.app.dashboard import chat, routes

    user = NS(id=1, agreement_version_accepted=1, group=NS(is_admin=False, is_auditor=True, has_admin_read=True))
    contexts = []
    for module in (routes, chat):
        monkeypatch.setattr(module, "get_session_user_id", lambda request: 1)
        monkeypatch.setattr(module.templates, "TemplateResponse", lambda request, name, context: contexts.append(context))
        monkeypatch.setattr(module.crud, "get_user_by_id", AsyncMock(return_value=user))
        monkeypatch.setattr(module.crud, "get_agreement", AsyncMock(return_value={"text": DIRTY, "version": 2}))
    monkeypatch.setattr(chat, "get_effective_user_id", AsyncMock(return_value=1))
    monkeypatch.setattr(routes, "_needs_agreement", AsyncMock(return_value=False))
    monkeypatch.setattr(chat.crud, "get_user_api_keys", AsyncMock(return_value=[]))
    monkeypatch.setattr(chat.crud, "get_config_json", AsyncMock(
        side_effect=lambda db, key, default=None: {"chat.notice_html": DIRTY, "chat.notice_enabled": True}.get(key, default)))

    async def call(page):
        db = AsyncMock()
        db.execute.return_value = MagicMock(**{"scalars.return_value.all.return_value": [], "all.return_value": []})
        await page(NS(session={}, cookies={}, query_params={}), db=db)
        return contexts[-1]

    return call


async def test_the_use_agreement_is_cleaned_on_both_pages(shown):
    from backend.app.dashboard import routes

    for page in (routes.agreement_page, routes.view_agreement):
        assert (await shown(page))["agreement_text"] == "<p>Be kind.</p>"


async def test_the_chat_notice_is_cleaned(shown):
    from backend.app.dashboard import chat

    assert (await shown(chat.chat_page))["chat_notice"]["html"] == "<p>Be kind.</p>"


@pytest.mark.parametrize("read_only", [True, False])
async def test_the_settings_page_shows_the_text_only_cleaned_or_escaped(shown, read_only):
    """An auditor sees the agreement as a page, an admin as text in a form."""
    from backend.app.dashboard import routes

    context = await shown(routes.admin_settings)
    env = routes.templates.env
    source, _, _ = env.loader.get_source(env, "admin/settings.html")
    block = source[source.index("The use agreement is shown to users"):]
    block = block[block.index("{% if not is_read_only %}"):block.index("{% endif %}") + len("{% endif %}")]
    out = env.from_string(block).render(**{**context, "is_read_only": read_only})
    assert "<svg" not in out and "Be kind." in out
    assert ("<p>Be kind.</p>" in out) is read_only


def test_the_feed_for_other_sites_is_cleaned():
    from backend.app.dashboard.blog_export import render_markdown

    assert render_markdown("Hello <svg/onload=alert(1)>**you**") == "<p>Hello <strong>you</strong></p>"
