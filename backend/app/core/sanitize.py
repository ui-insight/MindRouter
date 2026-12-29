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

from typing import Optional

import nh3

# Formatting only. Anything else is removed: script, style, iframe, object,
# embed, form and its fields, svg, math, link, meta, base.
_TAGS = {
    "a", "abbr", "b", "blockquote", "br", "code", "dd", "del", "details", "div",
    "dl", "dt", "em", "figcaption", "figure", "h1", "h2", "h3", "h4", "h5", "h6",
    "hr", "i", "img", "ins", "kbd", "li", "mark", "ol", "p", "pre", "s", "small",
    "span", "strong", "sub", "summary", "sup", "table", "tbody", "td", "tfoot",
    "th", "thead", "tr", "u", "ul",
}
_ATTRIBUTES = {
    # `id` is what the links of a table of contents point to.
    "*": {"class", "id", "style", "title", "role"},
    "a": {"href", "target"},
    "img": {"src", "alt", "width", "height"},
    "details": {"open"},
    "ol": {"start"},
    "td": {"align", "colspan", "rowspan"},
    "th": {"align", "colspan", "rowspan", "scope"},
}
# Layout within the text. No `position`, `z-index` or `opacity`: with those a
# text could cover the rest of the page.
_STYLES = {
    "background", "background-color", "border", "border-bottom", "border-collapse",
    "border-color", "border-left", "border-radius", "border-right", "border-top",
    "color", "cursor", "font-family", "font-size", "font-style", "font-weight",
    "height", "line-height", "list-style-type", "margin", "margin-bottom",
    "margin-left", "margin-right", "margin-top", "max-width", "min-width",
    "overflow-x", "padding", "padding-bottom", "padding-left", "padding-right",
    "padding-top", "text-align", "text-decoration", "vertical-align",
    "white-space", "width",
}
_URL_SCHEMES = {"http", "https", "mailto", "tel"}


def sanitize_html(html: Optional[str]) -> str:
    """The HTML with its formatting and without anything that can run."""
    if not html:
        return ""
    return nh3.clean(
        html,
        tags=_TAGS,
        attributes=_ATTRIBUTES,
        filter_style_properties=_STYLES,
        url_schemes=_URL_SCHEMES,
    )
