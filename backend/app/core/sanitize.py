############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# sanitize.py: One cleaner for all HTML that people write and
#     MindRouter shows unescaped
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Remove everything that can run from HTML before it is shown with ``|safe``.

Used for the use agreement, the chat notice and the public blog. Admins write
all three, but everybody sees them, so one misused admin account must not be
able to run a script in every visitor's session.

The work is done by nh3, a real HTML parser with a list of what is allowed. It
is a required dependency on purpose: a filter made of regular expressions let
``<svg/onload=...>``, ``<img src="x"onerror=...>`` and an entity-encoded
``javascript:`` through.
"""

from html import escape
from typing import Optional

from backend.app.logging_config import get_logger

logger = get_logger(__name__)

# Formatting only. Anything else is removed: script, style, iframe, object,
# embed, form and its fields, svg, math, link, meta, base.
_TAGS = {
    "a", "abbr", "b", "blockquote", "br", "caption", "center", "cite", "code",
    "col", "colgroup", "dd", "del", "details", "div", "dl", "dt", "em",
    "figcaption", "figure", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i", "img",
    "ins", "kbd", "li", "mark", "ol", "p", "pre", "q", "s", "section", "small",
    "span", "strong", "sub", "summary", "sup", "table", "tbody", "td", "tfoot",
    "th", "thead", "tr", "u", "ul",
}
_ATTRIBUTES = {
    # `id` is what the links of a table of contents point to.
    "*": {"align", "class", "id", "style", "title", "role"},
    "a": {"href", "name", "target"},
    "img": {"src", "alt", "width", "height"},
    "details": {"open"},
    "ol": {"reversed", "start", "type"},
    "li": {"value"},
    "table": {"border", "width"},
    "td": {"colspan", "rowspan"},
    "th": {"colspan", "rowspan", "scope"},
}
# Layout within the text; no `position`, `z-index` or `opacity`.
_STYLES = {
    "background", "background-color", "border", "border-bottom", "border-collapse",
    "border-color", "border-left", "border-radius", "border-right", "border-top",
    "clear", "color", "cursor", "display", "float", "font-family", "font-size",
    "font-style", "font-weight", "height", "line-height", "list-style",
    "list-style-type", "margin", "margin-bottom", "margin-left", "margin-right",
    "margin-top", "max-height", "max-width", "min-width", "overflow", "overflow-x",
    "overflow-y", "padding", "padding-bottom", "padding-left", "padding-right",
    "padding-top", "text-align", "text-decoration", "text-indent",
    "text-transform", "vertical-align", "white-space", "width",
}
_URL_SCHEMES = {"http", "https", "mailto", "tel"}


def sanitize_html(html: Optional[str]) -> str:
    """The HTML with its formatting and without anything that can run."""
    if not html:
        return ""
    try:
        import nh3
    except ImportError:
        # This code on an image built before nh3 was added: show the text with
        # its tags visible. A page must not keep the gateway from starting.
        logger.error("nh3_missing", fix="rebuild the image")
        return escape(html)
    return nh3.clean(
        html,
        tags=_TAGS,
        attributes=_ATTRIBUTES,
        filter_style_properties=_STYLES,
        url_schemes=_URL_SCHEMES,
    )
