############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# sanitize.py: HTML sanitization for admin-authored content
#     rendered with |safe (defense-in-depth)
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Strip active content from admin-authored HTML before |safe rendering.

The use agreement (and the chat notice) is HTML an administrator types in the
admin panel, stored verbatim, and rendered with ``|safe`` into pages every
dashboard user sees. Without sanitization a single admin-controlled field is a
stored-XSS primitive against every user (F-361b56cc2c): ``<script>``, an
``on*`` handler, or a ``javascript:`` URI runs in each viewer's session.

When a real sanitizer (nh3) is installed we use it with an allowlist that
covers the formatting an agreement actually needs; otherwise we fall back to a
conservative regex scrub that removes the active constructs. Either way the
goal is the same: keep the admin's formatting, drop anything that executes.
"""

import re
from typing import Optional

try:  # pragma: no cover - optional dependency
    import nh3 as _nh3
except Exception:  # pragma: no cover
    _nh3 = None

# Tags/attributes an agreement (or chat notice) legitimately uses. Anything
# not listed — script, iframe, object, embed, form, style, link, meta, base,
# on* handlers, javascript: — is removed.
_ALLOW_TAGS = {
    "a", "abbr", "b", "blockquote", "br", "code", "div", "em", "h1", "h2",
    "h3", "h4", "h5", "h6", "hr", "i", "img", "li", "ol", "p", "pre",
    "span", "strong", "sub", "sup", "table", "tbody", "td", "th", "thead",
    "tr", "ul", "u", "s", "small", "dl", "dt", "dd",
}
_ALLOW_ATTRS = {
    "a": {"href", "title"},
    "img": {"src", "alt", "title"},
    "span": {"class"},
    "code": {"class"},
    "pre": {"class"},
    "div": {"class"},
    "table": {"class"},
    "th": {"align"},
    "td": {"align"},
}

_ACTIVE_TAG_PAIR_RE = re.compile(
    r"<\s*(script|iframe|object|embed|form|style|link|meta|base)\b[^>]*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_ACTIVE_TAG_RE = re.compile(
    r"<\s*/?\s*(script|iframe|object|embed|form|style|link|meta|base)\b[^>]*>",
    re.IGNORECASE,
)
_ON_ATTR_RE = re.compile(
    r"""\son\w+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)""", re.IGNORECASE
)
_JS_URI_RE = re.compile(r"""(=\s*["']?)\s*javascript:""", re.IGNORECASE)


def sanitize_admin_html(html: Optional[str]) -> str:
    """Neutralize active content in admin-authored HTML (defense-in-depth).

    Returns the input unchanged when it is None/empty. With nh3 present, an
    allowlist clean; otherwise a conservative regex scrub that removes active
    tag pairs, active tags, on* handlers, and javascript: URIs.
    """
    if not html:
        return ""
    if _nh3 is not None:
        return _nh3.clean(html, tags=_ALLOW_TAGS, attributes=_ALLOW_ATTRS)
    html = _ACTIVE_TAG_PAIR_RE.sub("", html)
    html = _ACTIVE_TAG_RE.sub("", html)
    html = _ON_ATTR_RE.sub("", html)
    html = _JS_URI_RE.sub(r"\1unsafe:", html)
    return html