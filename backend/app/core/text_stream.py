############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# text_stream.py: Decode a byte stream to text without
#     breaking on characters split across network chunks
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Reading a model server's stream: incremental UTF-8 decoding, and errors.

A backend's stream arrives as arbitrary byte chunks. A character that takes
more than one byte (an emoji, a dash, any non-Latin text) can be cut in two by
a chunk boundary, and ``chunk.decode("utf-8")`` on the first half raises
``UnicodeDecodeError: ... unexpected end of data``. That failed the whole
request mid-stream (seen in production on Kimi K3 and GLM 5.3, always just
under a 4,096-byte boundary).

``Utf8StreamDecoder`` keeps the incomplete tail and prepends it to the next
chunk, so text comes out whole. Bytes that are not valid UTF-8 at all become
U+FFFD instead of ending the stream: one bad byte from a model is not worth a
failed request.

``read_event`` reads the JSON of one event from vLLM.

``raise_for_stream_error`` finds an error that a server reports inside a
stream. The status was already sent as 200 by then, so nothing else shows it.
``incomplete_stream`` is the error for a stream that just stops.

``end_last_line`` is for servers that send their last line without a line break,
as Ollama does when it only loads a model. The readers wait for that break.

``whole_tool_calls`` is for vLLM, which can send text in the middle of a tool call.
"""

import codecs
import json
import math
from typing import Any, AsyncIterator, Dict, List, Union

from backend.app.core.whole_characters import whole_characters


def _refuse(name: str) -> None:
    raise ValueError(f"{name} is not JSON")


def _finite(digits: str) -> float:
    number = float(digits)
    return number if math.isfinite(number) else _refuse(digits)


def _whole(digits: str) -> Union[int, float]:
    if len(digits) < 19 or -2**63 <= int(digits) < 2**64:
        return int(digits)
    return _finite(digits)


_EVENT = json.JSONDecoder(parse_constant=_refuse, parse_float=_finite, parse_int=_whole)


def read_event(text: str) -> Any:
    """The JSON of one event from vLLM. Half a character becomes U+FFFD.

    The fields of an event are passed on as they are, so this is stricter than
    Python: NaN and infinite numbers are errors, and a whole number beyond 64
    bits becomes a float. Every error is a ``json.JSONDecodeError``, also for
    nesting that is too deep.
    """
    try:
        return _EVENT.decode(whole_characters(text))
    except json.JSONDecodeError:
        raise
    except (ValueError, RecursionError) as e:
        raise json.JSONDecodeError(str(e), "", 0) from None


class BackendStreamError(Exception):
    """A model server reported an error inside a stream it had answered with 200.

    ``body`` is the server's own error, as it would be in an answer with an
    error status.
    """

    def __init__(self, message: str, status_code: int, body: Dict[str, Any]) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


async def end_last_line(stream: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """The stream, and then an empty line, which every reader skips."""
    async for chunk in stream:
        yield chunk
    yield b"\n\n"


def incomplete_stream() -> BackendStreamError:
    """For a stream that ended without the server's end mark: Ollama's line with
    ``done: true``, vLLM's ``[DONE]`` or at least a ``finish_reason``."""
    return BackendStreamError(
        "The model server stopped before the answer was complete", 502, {"error": "incomplete stream"},
    )


def raise_for_stream_error(data: Dict[str, Any]) -> None:
    """Raise BackendStreamError if this event of a stream is an error.

    vLLM sends ``{"error": {"message": ..., "type": ..., "code": 500}}``,
    Ollama ``{"error": "..."}``. A 4xx code is kept, because the request is at
    fault then; anything else becomes 502.
    """
    error = data.get("error")
    if not error:
        return
    code = None
    message = error
    if isinstance(error, dict):
        code = error.get("code")
        message = error.get("message") or json.dumps(error)
    raise BackendStreamError(
        f"The model server reported an error: {str(message)[:2000]}",
        code if isinstance(code, int) and 400 <= code < 500 else 502,
        {"error": error},
    )


async def whole_tool_calls(chunks: AsyncIterator[Dict[str, Any]]) -> AsyncIterator[Dict[str, Any]]:
    """The chunks of an answer in OpenAI's format, without text or thinking in the
    middle of a tool call.

    vLLM can send that while a call's arguments are still coming in, for example
    the line break between two calls. Formats made of blocks (/v1/messages,
    /v1/responses) would end the call there. So it waits until the arguments are
    complete, but never more than three pieces of it: a call that is never
    completed must not hold back the answer.
    """
    call: Any = None               # the index of the tool call that is coming in
    arguments: List[str] = []
    waiting: List[Dict[str, Any]] = []

    def complete() -> bool:
        text = "".join(arguments).rstrip()
        if not text.endswith("}"):
            return False
        try:
            json.loads(text, strict=False)
            return True
        except (ValueError, RecursionError):
            return False

    def part(chunk: Dict[str, Any], delta: Dict[str, Any]) -> Dict[str, Any]:
        rest = {key: value for key, value in chunk.items() if key != "usage"}
        return {**rest, "choices": [{"index": 0, "delta": delta}]}

    try:
        async for chunk in chunks:
            choice = next((c for c in chunk["choices"] if c["index"] == 0), None)
            if choice is None:
                yield chunk
                continue
            delta = choice["delta"]
            finish_reason = choice.get("finish_reason")

            if call is not None:
                text = {key: delta[key] for key in ("reasoning_content", "content") if delta.get(key)}
                if text and not waiting and complete():
                    call = None
                elif text:
                    waiting.append(part(chunk, text))
                    for key in text:
                        del delta[key]

            if waiting:
                pieces = delta.pop("tool_calls", None) or []
                own = [piece for piece in pieces if piece["index"] == call]
                others = [piece for piece in pieces if piece["index"] != call]
                ended = False
                if own:
                    yield part(chunk, {"tool_calls": own})
                    new = [(piece.get("function") or {}).get("arguments") or "" for piece in own]
                    arguments += new
                    ended = "}" in "".join(new) and complete()
                if ended or others or finish_reason or len(waiting) > 3:
                    for held in waiting:
                        yield held
                    waiting, call = [], None
                if others:
                    delta["tool_calls"] = others
                if not (delta or finish_reason or chunk.get("usage") or len(chunk["choices"]) > 1):
                    continue       # nothing is left in this chunk

            for piece in delta.get("tool_calls") or ():
                if piece["index"] != call:
                    call, arguments = piece["index"], []
                arguments.append((piece.get("function") or {}).get("arguments") or "")
            yield chunk
    except Exception:              # also when the connection breaks
        for held in waiting:
            yield held
        raise
    for held in waiting:
        yield held


class Utf8StreamDecoder:
    """Feed byte chunks, get text; a split character waits for its other half."""

    __slots__ = ("_decoder",)

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, chunk: Union[bytes, bytearray, memoryview, str]) -> str:
        """Text for this chunk, minus any incomplete character at its end.
        A ``str`` passes through unchanged (some inner streams already yield text)."""
        if isinstance(chunk, str):
            return chunk
        return self._decoder.decode(bytes(chunk), final=False)

    def flush(self) -> str:
        """Call when the stream ends. A character still incomplete then is
        malformed, and comes out as U+FFFD."""
        return self._decoder.decode(b"", final=True)
