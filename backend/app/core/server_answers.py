############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# server_answers.py: Read status answers of other machines safely
#
############################################################

"""Read what model servers, scan services and sidecars say about themselves.

They run on other machines, so their answers are untrusted input: one broken or
taken-over server must not fill the gateway's memory, hold up the poll of the
others without end, or put impossible values into the database.

This is for status answers (health, models, versions, metrics), which are
small. Answers to users' requests do not pass through here.
"""

import asyncio
import json
from dataclasses import dataclass
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any, AsyncIterator, Optional

import httpx

# Of body. The largest honest ones, a model's details from Ollama and the
# metrics of a vLLM server, are around 100 KB.
MAX_ANSWER_BYTES = 4 * 1024 * 1024
MAX_LOGGED_CHARS = 200
MAX_COLUMN_INT = 2**31 - 1  # of an INTEGER column


class BadAnswer(Exception):
    """The server answered, but not with something MindRouter can use."""


def server_client(headers: Optional[dict] = None, **kwargs) -> httpx.AsyncClient:
    """A client for status requests. It asks for uncompressed answers, so the
    size limit counts what is really read, and takes no cookies: they would
    pile up as long as the client lives."""
    return httpx.AsyncClient(
        headers={"Accept-Encoding": "identity", **(headers or {})},
        cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),
        **kwargs,
    )


@dataclass
class Answer:
    status_code: int
    headers: httpx.Headers
    body: bytes
    compressed: bool = False

    def text(self) -> str:
        return self._plain().decode("utf-8", "replace")

    def json_object(self) -> dict:
        try:
            data = json.loads(self._plain())
        except (ValueError, RecursionError) as e:
            raise BadAnswer("not JSON") from e
        if not isinstance(data, dict):
            raise BadAnswer("not a JSON object")
        return data

    def _plain(self) -> bytes:
        if self.compressed:
            raise BadAnswer("compressed, although not asked for")
        return self.body


async def fetch(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    timeout: float,
    max_bytes: int = MAX_ANSWER_BYTES,
    **kwargs,
) -> Answer:
    """Send a request and read the whole answer, within `timeout` seconds.

    httpx's own timeout starts again with every byte, so a server that sends
    one now and then would never reach it. Raises TimeoutError or one of
    httpx's errors, and BadAnswer when the body is larger than `max_bytes`.
    """
    async with asyncio.timeout(timeout):
        async with client.stream(method, url, timeout=timeout, **kwargs) as response:
            encoding = response.headers.get("Content-Encoding", "identity")
            compressed = encoding.lower() != "identity"
            body = await _read(
                response.aiter_raw() if compressed else response.aiter_bytes(), max_bytes
            )
            return Answer(response.status_code, response.headers, body, compressed)


async def answer_lines(response: httpx.Response, max_bytes: int = 64 * 1024) -> AsyncIterator[str]:
    """The lines of a streamed answer. Raises BadAnswer when one is longer than
    `max_bytes`: httpx would collect it without limit."""
    rest = b""
    async for chunk in response.aiter_bytes():
        *lines, rest = (rest + chunk).split(b"\n")
        for line in lines:
            yield line.decode("utf-8", "replace").strip()
        if len(rest) > max_bytes:
            raise BadAnswer(f"a line larger than {max_bytes} bytes")
    if rest:
        yield rest.decode("utf-8", "replace").strip()


async def _read(chunks: AsyncIterator[bytes], max_bytes: int) -> bytes:
    body = bytearray()
    async for chunk in chunks:
        body += chunk
        if len(body) > max_bytes:
            raise BadAnswer(f"larger than {max_bytes} bytes")
    return bytes(body)


def text(value: Any, max_length: int) -> Optional[str]:
    """A string without control and invisible characters, cut to the length of
    its column. It can still contain HTML: pages must escape it."""
    if not isinstance(value, str):
        return None
    cleaned = "".join(c for c in value if c.isprintable()).strip()
    return cleaned[:max_length] or None


def error_text(error: BaseException) -> str:
    """An error for the log. A protocol error can quote what the server sent."""
    return text(str(error), MAX_LOGGED_CHARS) or type(error).__name__


def number(value: Any, low: float, high: float) -> Optional[float]:
    """A number between low and high, or None: a missing value is shown as
    missing, a wrong one would count in averages and in routing."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if low <= value <= high else None  # also refuses NaN


def whole_number(value: Any, low: int, high: int) -> Optional[int]:
    checked = number(value, low, high)
    return None if checked is None else round(checked)


# -- what a model server says about its models ---------------------------------

MAX_MODELS = 1000  # per server
MAX_MODEL_NAME = 200  # the length of its column


def model_name(value: Any) -> Optional[str]:
    """A model's name, or None when it cannot be used. Requests to the server
    carry the name, so it is taken as it is or not at all. It can still contain
    HTML: pages must escape it."""
    if isinstance(value, str) and 0 < len(value) <= MAX_MODEL_NAME and value.isprintable():
        return value
    return None


def model_entries(data: dict, list_key: str, name_key: str) -> tuple[list[tuple[str, dict]], int]:
    """The usable entries of a model list with their names, and how many were
    left out: those without a usable name, and those after MAX_MODELS."""
    raw = data.get(list_key) or []
    if not isinstance(raw, list):
        raise BadAnswer(f"{list_key} is not a list")
    entries: dict[str, dict] = {}
    skipped = 0
    for entry in raw:
        name = model_name(entry.get(name_key)) if isinstance(entry, dict) else None
        if name is None or (name not in entries and len(entries) >= MAX_MODELS):
            skipped += 1
        else:
            entries.setdefault(name, entry)
    return list(entries.items()), skipped
