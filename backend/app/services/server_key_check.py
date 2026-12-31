############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# server_key_check.py: Ask a server whether it accepts a key
#
############################################################

"""Ask an inference server whether it accepts its key, and whether it needs one.

Two uses: the "Check" button of a node, and the test before a key is saved. A
server that asks for its key refuses everything else, so saving the wrong one
would stop every request to it.
"""

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.server_answers import BadAnswer, fetch, server_client
from backend.app.core.server_keys import HEADER, KEY_FORM, REFUSED, ServerKeys, is_private, sidecar_key
from backend.app.db import crud
from backend.app.db.models import BackendEngine
from backend.app.settings import get_settings

TIMEOUT_SECONDS = 5.0

# What to ask, elsewhere /health. The list of models says more than /health, which
# a server may leave open to everybody. But on video and speech servers the list can
# need a key of their own, and their refusal would look like one of the server key.
_PATHS = {
    BackendEngine.OLLAMA: "/api/tags",
    BackendEngine.DLP: "/healthz",
    BackendEngine.VLLM: "/v1/models",
    BackendEngine.DIFFUSION: "/v1/models",
    BackendEngine.MESH: "/v1/models",
}


class KeyNotSaved(Exception):
    """A new key was not saved. The text is for the administrator."""

    def __init__(self, message: str, status_code: int = 409):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class _Address:
    name: str
    url: str
    path: str
    headers: dict  # with the keys MindRouter sends there
    is_sidecar: bool = False


def _addresses(node: Any, nodes: list, backends: list) -> list[_Address]:
    """Everything MindRouter asks on this node. ``node`` may differ from the one
    in ``nodes``, to see what a change would do."""
    keys = ServerKeys()
    keys.replace([node if n.id == node.id else n for n in nodes], backends)

    def headers(url: str) -> dict:
        key = keys.get(url)
        return {HEADER: key} if key else {}

    found = [
        _Address(b.name, b.url, _PATHS.get(b.engine, "/health"), headers(b.url))
        for b in backends
        if b.node_id == node.id
    ]
    if url := node.sidecar_url:
        own = {"X-Sidecar-Key": key} if (key := sidecar_key(node)) else {}
        found.append(_Address("sidecar", url, "/gpu-info", headers(url) | own, is_sidecar=True))
    return found


async def _accepts(address: _Address, headers: dict) -> Optional[bool]:
    """Whether the server lets a request with these headers in. None: no answer."""
    try:
        async with server_client(
            headers,
            stored_key=False,
            timeout=TIMEOUT_SECONDS,
            verify=bool(get_settings().internal_tls_verify),
        ) as client:
            url = address.url.rstrip("/") + address.path
            answer = await fetch(client, "GET", url, timeout=TIMEOUT_SECONDS)
        return answer.status_code not in REFUSED
    except BadAnswer:
        return True
    except Exception:
        return None


async def check(db: AsyncSession, node: Any) -> list[dict]:
    """How each address of the node reacts to its keys and to a request without any:

    protected    lets MindRouter in, and refuses the same request without a key
    open         also answers without a key: to everybody, or to MindRouter's address
    refused      does not let MindRouter in
    unreachable  no answer
    """

    async def one(address: _Address) -> dict:
        with_key, without = await asyncio.gather(
            _accepts(address, address.headers), _accepts(address, {})
        )
        if with_key is None:
            result = "unreachable"
        elif not with_key:
            result = "refused"
        else:
            result = "protected" if without is False else "open"
        return {
            "name": address.name,
            "url": address.url,
            "result": result,
            "is_sidecar": address.is_sidecar,
            "key_sent": HEADER in address.headers,
        }

    addresses = _addresses(node, await crud.get_all_nodes(db), await crud.get_all_backends(db))
    return list(await asyncio.gather(*(one(a) for a in addresses)))


async def check_change(db: AsyncSession, node: Any, changes: dict) -> None:
    """Raise KeyNotSaved when ``changes``, as for ``registry.update_node``, set
    or remove a key in a way that would lock MindRouter out. ``node`` is None
    for a new one.

    An address that does not answer, or already refuses, does not count: it must
    be possible to correct a wrong key and to prepare a server that is off. Nor
    does the sidecar when the server key is replaced: it knows one key at a time,
    so it can only follow afterwards, and it carries no requests of users.
    """
    cleared = [
        field for field in changes.get("_clear_fields", [])
        if field != "sidecar_key" or node is not None and node.sidecar_key  # else there is none to remove
    ]
    key = changes.get("server_key")
    nodes = await crud.get_all_nodes(db) if key is not None else []
    if key is not None:
        if not KEY_FORM.fullmatch(key):
            raise KeyNotSaved("A server key has 32 to 46 characters: letters, digits, - and _.", 400)
        for other in nodes:
            if other.server_key == key and (node is None or other.id != node.id):
                raise KeyNotSaved(
                    f"{other.name} has this key already. Every server needs its own: "
                    "with one key for two, either of them could use the other."
                )
    changed = key is not None or "server_key" in cleared or "sidecar_key" in cleared and node.server_key
    if node is None or not changed:
        return

    after = SimpleNamespace(
        id=node.id,
        sidecar_url=None if "sidecar_url" in cleared else changes.get("sidecar_url", node.sidecar_url),
        server_key=None if "server_key" in cleared else key or node.server_key,
        sidecar_key=None if "sidecar_key" in cleared else changes.get("sidecar_key", node.sidecar_key),
    )
    nodes, backends = nodes or await crud.get_all_nodes(db), await crud.get_all_backends(db)
    only_sidecar_key = "sidecar_key" in cleared and "server_key" not in cleared

    async def locks_out(old: _Address, new: _Address) -> bool:
        if await _accepts(new, new.headers) is not False:
            return False
        if only_sidecar_key and new.is_sidecar and not new.headers:
            return True  # without any key it never works, whether or not it does today
        return bool(await _accepts(old, old.headers))

    pairs = [
        (old, new)
        for old, new in zip(_addresses(node, nodes, backends), _addresses(after, nodes, backends))
        if key is None or not old.is_sidecar or "sidecar_key" in cleared
    ]
    refused = await asyncio.gather(*(locks_out(old, new) for old, new in pairs))
    names = ", ".join(old.name for (old, _), r in zip(pairs, refused) if r)
    if names:
        if only_sidecar_key and names == "sidecar" and not is_private(after.sidecar_url):
            key = None  # a new server key never goes there: the sidecar needs the key being removed
        what = "does not accept this key yet" if key is not None else "still asks for the key you are removing"
        first = "Change the server first, then save here."
        if key is None and names == "sidecar":
            if only_sidecar_key:
                first = "Give the sidecar the server key first. That works only with an https address."
            elif changes.get("sidecar_key"):
                first = (
                    "Check the sidecar key you entered. If it is right, open the sidecar's port "
                    "in the gate on the server first."
                )
            elif after.sidecar_key:
                first = "Open the sidecar's port in the gate on the server first."
            else:
                first = "Enter the key that the sidecar uses now under Edit first."
        raise KeyNotSaved(
            f"Not saved: the server {what} ({names}), so MindRouter could no longer use it. {first}"
        )
