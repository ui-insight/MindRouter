############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# server_keys.py: The key MindRouter shows to its inference servers
#
############################################################

"""Show each inference server its own key.

A server that asks for this key cannot be used by anybody but MindRouter. What
checks it is on the server (docs/server-keys.md); here it is only sent.

``client(...)`` is ``httpx.AsyncClient(...)`` plus one thing: a request to a
server with a key carries it. Every client that talks to our own servers must be
made with it, or its requests fail as soon as the server asks for the key. The
key is looked up when a request is sent. So a client that lives for weeks
follows a change, and a request or a redirect to any other address carries none.
"""

import re
from typing import Any, Iterable, Optional

import httpx

from backend.app.logging_config import get_logger

logger = get_logger(__name__)

HEADER = "X-MindRouter-Server-Key"

# 32 random characters cannot be guessed, these need no quoting in a server's
# configuration, and nginx compares at most 46 with its usual settings.
KEY_FORM = re.compile(r"[A-Za-z0-9_-]{32,46}")

# A server that answers so refuses MindRouter. It cannot mean the user, whose
# own key never leaves MindRouter.
REFUSED = frozenset({401, 403})
REFUSED_DETAIL = (
    "The server of this model refused the request from MindRouter. "
    "This is not a problem with your API key. Please tell the administrator."
)


class ServerRefused(Exception):
    """The server refuses MindRouter: it expects another key, or an address."""


_Address = tuple[str, str, int]


def _address(url: Any) -> Optional[_Address]:
    try:
        u = httpx.URL(str(url or "").strip())
        port = u.port or {"https": 443, "http": 80}.get(u.scheme)
        return (u.scheme, u.host.lower().rstrip("."), port) if u.host and port else None
    except Exception:
        return None


def is_private(url: Any) -> bool:
    """Whether a key can be sent there without others on the network reading it."""
    address = _address(url)
    return bool(address) and (
        address[0] == "https" or address[1] in ("localhost", "127.0.0.1", "::1")
    )


class ServerKeys:
    """Which address gets which key. The registry fills it."""

    def __init__(self) -> None:
        self._by_address: dict[_Address, Optional[str]] = {}
        self._by_host: dict[str, Optional[str]] = {}

    def replace(self, nodes: Iterable[Any], backends: Iterable[Any]) -> None:
        keys: dict[int, Optional[str]] = {}
        for node in nodes:
            keys[node.id] = node.server_key or None
            if node.server_key and not KEY_FORM.fullmatch(node.server_key):
                # Such as one with a line end, from a changed backup: no header can hold it.
                logger.warning("server_key_not_usable", node_id=node.id)
                keys[node.id] = None
        backends = list(backends)
        owned = [(node.id, node.sidecar_url) for node in nodes]
        owned += [(b.node_id, b.url) for b in backends if b.node_id in keys]
        by_address: dict[_Address, Optional[str]] = {}
        nodes_of_host: dict[str, set[int]] = {}
        for node_id, url in owned:
            if address := _address(url):
                # Two nodes behind one address: neither may get the other's key.
                same = by_address.get(address, keys[node_id]) == keys[node_id]
                by_address[address] = keys[node_id] if same else None
                nodes_of_host.setdefault(address[1], set()).add(node_id)
        # A server that belongs to no node, on a host name that a node uses as well:
        # it may be another machine behind the same name.
        for b in backends:
            if b.node_id not in keys and (address := _address(b.url)):
                by_address.setdefault(address, None)
        self._by_address = by_address
        # Services that are only an address in the settings, such as a scan
        # service, are not in the list above. They get the key of the server
        # they run on, unless several servers share the host name.
        self._by_host = {
            host: keys[next(iter(ids))] for host, ids in nodes_of_host.items() if len(ids) == 1
        }

    def get(self, url: Any) -> Optional[str]:
        address = _address(url)
        if address is None or not is_private(url):
            return None
        if address in self._by_address:
            return self._by_address[address]
        return self._by_host.get(address[1])


table = ServerKeys()


def sidecar_key(node: Any) -> Optional[str]:
    """What the node's sidecar is asked with: its own key or, when it has none,
    the key of the server, like everything else there."""
    if node.sidecar_key or not is_private(node.sidecar_url):
        return node.sidecar_key
    return node.server_key if KEY_FORM.fullmatch(node.server_key or "") else None


async def _add_key(request: httpx.Request) -> None:
    request.headers.pop(HEADER, None)  # httpx copies it onto a redirect
    if key := table.get(request.url):
        request.headers[HEADER] = key


def client(**kwargs: Any) -> httpx.AsyncClient:
    """An ``httpx.AsyncClient`` for requests to our own servers."""
    return httpx.AsyncClient(event_hooks={"request": [_add_key]}, **kwargs)
