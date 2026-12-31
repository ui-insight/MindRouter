############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# whole_characters.py: replace halves of characters in JSON
#
############################################################

"""Half an emoji in JSON, and what to do with it.

JSON can write an emoji as two codes, ``\\ud83d\\ude00``. A program that shortens
a text to a fixed length can cut between them. Python reads the half that is
left, but UTF-8 cannot hold it. So the request failed later: with a 500, or, if
it asked for a stream, with an answer that was empty or just ended. A model can
write such a half too, in the arguments of a tool call.

Here a half becomes ``\\ufffd``, the usual sign for a character that cannot be
read. ``Utf8StreamDecoder`` does the same with broken bytes. This works on the
JSON itself, before it is parsed, so it covers keys and every depth. Both codes
have the same length, so a request's Content-Length stays right.
"""

import re

# A backslash that starts an escape has an even number of backslashes before it:
# "\\ud83d" is a backslash and the word ud83d. The first alternative is a whole
# character. It is matched so that its second code is not taken for a half.
# "*+" does not remember every pair of backslashes, of which there can be millions.
_HALF = (
    r"(?<!\\)((?:\\\\)*+)"
    r"(\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|\\u[dD][89a-fA-F][0-9a-fA-F]{2})"
)
_HALF_TEXT, _HALF_BYTES = re.compile(_HALF), re.compile(_HALF.encode())

# The end of a piece of a body, if the next piece decides what it means: an
# escape that is not complete, or the first code of two.
_OPEN_END = re.compile(
    rb"\\(?:u(?:[0-9a-fA-F]{0,3}|[dD][89abAB][0-9a-fA-F]{2}(?:\\(?:u[0-9a-fA-F]{0,3})?)?))?\Z"
)
_LONGEST_OPEN_END = 11   # \ud83d\ude0

_FORMS = (b"multipart/", b"application/x-www-form-urlencoded")


def whole_characters(text: str) -> str:
    """The JSON ``text`` with U+FFFD for every half of a character."""
    if "\\ud" not in text and "\\uD" not in text:
        return text
    return _HALF_TEXT.sub(lambda m: m[0] if len(m[2]) == 12 else m[1] + "\\ufffd", text)


def _whole_bytes(data: bytes) -> bytes:
    if b"\\ud" not in data and b"\\uD" not in data:
        return data
    return _HALF_BYTES.sub(lambda m: m[0] if len(m[2]) == 12 else m[1] + b"\\ufffd", data)


def _without_open_end(data: bytes) -> int:
    """How much of ``data`` can be passed on before the next piece is there."""
    at = max(0, len(data) - _LONGEST_OPEN_END)
    while end := _OPEN_END.search(data, at):
        start = end.start()
        before = data[:start]
        if (start - len(before.rstrip(b"\\"))) % 2 == 0:
            return start
        at = start + 1   # this backslash belongs to the one before it
    return len(data)


class WholeCharactersMiddleware:
    """Replaces halves of characters in the JSON body of a request.

    It works on the pieces as they arrive and keeps back at most a few bytes, so
    nothing is read before the login is checked. JSON is accepted without its
    content type, as the addresses do. Left alone are forms and uploads, the
    paths in ``not_for``, and a body with a zero byte: that is not JSON in UTF-8.
    """

    def __init__(self, app, not_for: tuple = ()) -> None:
        self.app = app
        self.not_for = not_for

    @staticmethod
    def _path(scope) -> str:
        """The path as the routes have it: without the prefix of a gateway that
        is served under one."""
        return scope["path"].removeprefix(scope.get("root_path", ""))

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or self._path(scope) in self.not_for or any(
            name == b"content-type" and value.lower().startswith(_FORMS)
            for name, value in scope["headers"]
        ):
            await self.app(scope, receive, send)
            return

        kept, other = b"", False

        async def receive_whole():
            nonlocal kept, other
            message = await receive()
            if message["type"] != "http.request":
                return message
            data, kept = kept + message.get("body", b""), b""
            other = other or b"\0" in data
            if other:
                return {**message, "body": data}
            if message.get("more_body"):
                size = _without_open_end(data)
                data, kept = data[:size], data[size:]
            return {**message, "body": _whole_bytes(data)}

        await self.app(scope, receive_whole, send)
