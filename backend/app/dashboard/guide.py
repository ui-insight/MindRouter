############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# guide.py: Show a guide from docs/ as a page
#
############################################################

"""The guide for the inference servers as a page of MindRouter.

It is the file of the repository, so the page always describes the installed
version, and there is no second copy of the text to keep up to date.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional
from urllib.parse import urljoin

from markdown_it import MarkdownIt

from backend.app.core.sanitize import sanitize_html

_ROOT = Path(__file__).resolve().parents[3]
SERVER_KEYS = "docs/server-keys.md"
REPOSITORY = "https://github.com/ui-insight/MindRouter/blob/main/"


class Guide(NamedTuple):
    title: str
    html: str  # cleaned, for ``|safe``
    contents: list[tuple[str, str]]  # (id, heading) of every section


def _anchor(heading: str) -> str:
    """The id GitHub gives a heading, so that the links work in both places."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).strip().replace(" ", "-")


@lru_cache(maxsize=4)
def load(path: str = SERVER_KEYS) -> Optional[Guide]:
    """The guide, or None when the file is not there: an image that was built
    before the guide was added, with newer code mounted into it."""
    try:
        text = (_ROOT / path).read_text(encoding="utf-8")
    except OSError:
        return None
    markdown = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = markdown.parse(text)
    title, contents = path, []
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            words = "".join(c.content for c in tokens[i + 1].children or [])
            token.attrSet("id", _anchor(words))
            if token.tag == "h1":
                title = words
            elif token.tag == "h2":
                contents.append((_anchor(words), words))
        elif token.type == "table_open":
            token.attrSet("class", "table table-bordered table-sm")
        for child in token.children or []:
            href = child.attrGet("href") if child.type == "link_open" else None
            if href and not href.startswith("#"):
                # Another file of the repository; a full address stays as it is.
                child.attrSet("href", urljoin(REPOSITORY + path, str(href)))
    return Guide(title, sanitize_html(markdown.renderer.render(tokens, markdown.options, {})), contents)
