############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# core/claude_code_ids.py: the id scheme Claude Code's /model
#     picker accepts, and the reverse mapping on requests.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Claude Code's model picker only offers ids that name Claude.

Claude Code's ``/model`` picker keeps an entry from a gateway's ``/v1/models``
list only when the entry's ``id`` contains ``claude`` or ``anthropic``
(case-insensitive) — a hardcoded client-side filter no gateway response can
override. A gateway serving ``Qwen3.8-27B`` therefore shows an empty picker.

The fix (the scheme LiteLLM uses, see litellm/rust/crates/claude/src/listing.rs):
list every non-Claude model under a reversible id that *does* contain the word
``claude`` — ``claude-router-<hex of the real name>`` — and decode that id back
to the real catalog name on the way in, so a request naming the listed id is
routed to the model it stands for. The encoding is lossless and the decode only
accepts an id that re-encodes to itself, so a forged or stale id is never
trusted as a real model.

Both directions live here so the listing (``api/models_api.py``) and the
request path (``api/anthropic_api.py``) agree on one scheme.
"""
from __future__ import annotations

import binascii
import re

# The prefix every rewritten id carries. It contains "claude", so the picker
# keeps the entry.
ROUTER_PREFIX = "claude-router-"

# The words Claude Code's picker looks for in an id, in any case.
PICKER_WORDS = ("claude", "anthropic")

# The mark Claude Code reads off an id for a one-million-token context window.
ONE_MILLION_MARK = "[1m]"

# User-Agent prefixes Claude Code sends: its API calls go through the Anthropic
# SDK as `claude-cli/<version>`, its own fetches (gateway model discovery) as
# `claude-code/<version>`.
_CLAUDE_CODE_USER_AGENT_PREFIXES = ("claude-cli/", "claude-code/")

# Claude Desktop (third-party inference, gateway provider) discovers models
# through Electron's network stack, so it sends a browser-style User-Agent with
# the app's own product token: "Mozilla/5.0 (...) ... Claude/<version>
# Chrome/<version> Electron/<version> ...".
_CLAUDE_DESKTOP_USER_AGENT = re.compile(r"(?:^|\s)claude/\d", re.IGNORECASE)


def is_claude_code_user_agent(user_agent: str) -> bool:
    """True when the request comes from Claude Code itself (either its SDK
    calls or its own discovery fetches)."""
    return (user_agent or "").lower().startswith(_CLAUDE_CODE_USER_AGENT_PREFIXES)


def is_claude_desktop_user_agent(user_agent: str) -> bool:
    """True when the request comes from the Claude Desktop app itself."""
    return bool(_CLAUDE_DESKTOP_USER_AGENT.search(user_agent or ""))


def wants_picker_view(user_agent: str) -> bool:
    """Whether the client's model picker drops ids that do not name Claude, so
    the listing must rewrite them. Claude Code and Claude Desktop both do;
    Desktop also drops any id naming another vendor (qwen, gemma, llama, gpt,
    ...), which the hex form hides."""
    return is_claude_code_user_agent(user_agent) or is_claude_desktop_user_agent(user_agent)


def picker_accepts(name: str) -> bool:
    """Whether Claude Code's picker offers ``name`` as it is: its id contains
    ``claude`` or ``anthropic`` anywhere, case-insensitive."""
    lowered = (name or "").lower()
    return any(word in lowered for word in PICKER_WORDS)


def encode(name: str, *, one_million: bool = False) -> str:
    """The id Claude Code lists ``name`` under.

    A name the picker already accepts is listed as itself (a real Claude id, or
    an alias an operator named with "claude" in it). Any other name is listed
    under its hex behind ``claude-router-`` so the picker keeps it; a
    one-million-token window carries the ``[1m]`` mark Claude Code reads off
    the id.
    """
    if not name:
        return name
    if picker_accepts(name):
        # Already acceptable: keep it, but never double-mark an id that
        # already carries the window mark.
        return name
    encoded = f"{ROUTER_PREFIX}{name.encode('utf-8').hex()}"
    if one_million:
        encoded += ONE_MILLION_MARK
    return encoded


def decode(listed_id: str) -> str | None:
    """The real catalog name a listed ``id`` stands for, or None when it is not
    a listed id, or does not re-encode to itself.

    Only an id that looks listed is decoded, and only when re-encoding the
    decoded name reproduces the id exactly — so a forged, truncated, or stale
    id is never trusted as a real model. A ``[1m]`` mark is stripped before the
    hex is read; the mark itself is not part of the name.
    """
    if not listed_id:
        return None
    unmarked = listed_id
    if unmarked.endswith(ONE_MILLION_MARK):
        unmarked = unmarked[: -len(ONE_MILLION_MARK)]
    if not unmarked.startswith(ROUTER_PREFIX):
        return None
    hex_part = unmarked[len(ROUTER_PREFIX):]
    if not hex_part:
        return None
    try:
        name = bytes.fromhex(hex_part).decode("utf-8")
    except (ValueError, UnicodeDecodeError, binascii.Error):
        return None
    if not name:
        return None
    # The decode is only valid when it is the exact inverse of the encode:
    # re-encoding the recovered name (without the mark) must reproduce the id.
    if encode(name) != unmarked:
        return None
    return name


def looks_listed(listed_id: str) -> bool:
    """Whether ``id`` has the shape of a listed id (a ``claude-router-`` prefix,
    with or without the ``[1m]`` mark). Used to skip the decode for ordinary
    model names without paying for it."""
    if not listed_id:
        return False
    unmarked = listed_id
    if unmarked.endswith(ONE_MILLION_MARK):
        unmarked = unmarked[: -len(ONE_MILLION_MARK)]
    return unmarked.startswith(ROUTER_PREFIX)