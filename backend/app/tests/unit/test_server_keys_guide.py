############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_server_keys_guide.py: The guide for the inference servers as a page
#
############################################################

"""docs/server-keys.md is shown at /documentation/server-keys."""

import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.dashboard import guide, routes
from backend.app.db.session import get_async_db

ROOT = Path(__file__).resolve().parents[4]
TEXT = (ROOT / guide.SERVER_KEYS).read_text()
TEMPLATES = ROOT / "backend/app/dashboard/templates"


@pytest.fixture
def fresh():
    guide.load.cache_clear()
    yield
    guide.load.cache_clear()


@pytest.fixture
def browser(fresh):
    app = FastAPI()
    app.include_router(routes.dashboard_router)
    app.dependency_overrides[get_async_db] = lambda: None
    return TestClient(app, follow_redirects=False)


def test_the_whole_guide_is_on_the_page(browser):
    answer = browser.get("/documentation/server-keys")  # without a login
    assert answer.status_code == 200
    page = answer.text
    assert "```" not in page and "**" not in re.sub(r"<pre>.*?</pre>", "", page, flags=re.S)
    assert page.count("<pre>") == len(re.findall(r"^\s*```", TEXT, re.M)) // 2
    for heading in re.findall(r"^## (.+)$", TEXT, re.M):
        anchor = guide._anchor(heading)
        assert f'<h2 id="{anchor}">' in page and f'<li class="mb-1"><a href="#{anchor}">' in page


def test_every_link_leads_somewhere(fresh):
    page = guide.load()
    links = re.findall(r'<a href="([^"]+)"', page.html)
    ids = re.findall(r' id="([^"]+)"', page.html)
    assert len(ids) == len(set(ids)) and any(not link.startswith("#") for link in links)
    for link in links:
        if link.startswith("#"):
            assert link[1:] in ids
        else:  # another file of the repository
            assert link.startswith(guide.REPOSITORY) and (ROOT / link.removeprefix(guide.REPOSITORY)).is_file()


def test_the_pages_lead_to_the_guide():
    for page in ("public/documentation.html", "admin/nodes.html"):
        assert 'href="/documentation/server-keys"' in (TEMPLATES / page).read_text()


def test_the_image_has_the_guide():
    assert f"COPY {guide.SERVER_KEYS} docs/" in (ROOT / "Dockerfile").read_text()


def test_an_image_without_the_guide_sends_the_reader_to_the_repository(browser, monkeypatch, tmp_path):
    monkeypatch.setattr(guide, "_ROOT", tmp_path)
    answer = browser.get("/documentation/server-keys")
    assert (answer.status_code, answer.headers["location"]) == (302, guide.REPOSITORY + guide.SERVER_KEYS)


def test_html_in_a_guide_is_shown_as_text(fresh, monkeypatch, tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/x.md").write_text("# T\n\n## A *b* `c`: d\n\n<script>alert(1)</script>\n\n[x](javascript:alert(1)) [y](z.md)\n")
    monkeypatch.setattr(guide, "_ROOT", tmp_path)
    page = guide.load("docs/x.md")
    assert page.title == "T" and page.contents == [("a-b-c-d", "A b c: d")]
    assert "<script" not in page.html and 'href="javascript' not in page.html
    assert f'href="{guide.REPOSITORY}docs/z.md"' in page.html
