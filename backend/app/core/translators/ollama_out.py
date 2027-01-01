############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# ollama_out.py: Canonical schema to Ollama API format translator
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Canonical schema to Ollama API format translator."""

import json
import struct
import time
from base64 import b64encode
from typing import Any, AsyncIterator, Dict, List, Optional, Union

from backend.app.core.text_stream import Utf8StreamDecoder, end_last_line, incomplete_stream, raise_for_stream_error
from backend.app.core.server_answers import MAX_COLUMN_INT, BadAnswer, whole_number
from backend.app.core.whole_characters import whole_characters
from backend.app.core.canonical_schemas import (
    CanonicalChatRequest,
    CanonicalChatResponse,
    CanonicalChoice,
    CanonicalCompletionRequest,
    CanonicalEmbeddingRequest,
    CanonicalEmbeddingResponse,
    CanonicalFunctionCall,
    CanonicalMessage,
    CanonicalStreamChunk,
    CanonicalStreamChoice,
    CanonicalStreamDelta,
    CanonicalToolCall,
    ImageBase64Content,
    ImageUrlContent,
    MessageRole,
    ResponseFormatType,
    TextContent,
    UsageInfo,
)


class OllamaOutTranslator:
    """Translate canonical requests to Ollama API format."""

    @staticmethod
    def translate_chat_request(canonical: CanonicalChatRequest) -> Dict[str, Any]:
        """Translate canonical chat request to Ollama /api/chat format.

        Args:
            canonical: Canonical chat request

        Returns:
            Ollama API request body
        """
        messages = []
        for msg in canonical.messages:
            messages.append(OllamaOutTranslator._translate_message(msg))

        # Ensure system messages come first and are merged into one —
        # some backends reject multiple system messages or system messages
        # after non-system messages.
        system = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]
        if len(system) > 1:
            merged = "\n\n".join(m.get("content", "") for m in system if m.get("content"))
            messages = [{"role": "system", "content": merged}] + non_system
        else:
            messages = system + non_system

        payload: Dict[str, Any] = {
            "model": canonical.model,
            "messages": messages,
            "stream": canonical.stream,
        }

        # Build options dict
        options = OllamaOutTranslator._build_options(canonical)
        if options:
            payload["options"] = options

        # Handle structured output
        if canonical.response_format:
            format_spec = OllamaOutTranslator._translate_response_format(canonical)
            if format_spec:
                payload["format"] = format_spec

        # Handle tool calling
        if canonical.tools:
            payload["tools"] = [t.model_dump() for t in canonical.tools]

        # Thinking mode goes at top level, NOT inside options
        think = OllamaOutTranslator._ollama_think(canonical)
        if think is not None:
            payload["think"] = think

        return payload

    @staticmethod
    def _ollama_think(canonical) -> Optional[Union[bool, str]]:
        """Ollama's ``think`` carries both the switch and, for gpt-oss, the
        level (``think: "low"``).  A family with an on/off switch gets the
        boolean; one whose thinking cannot be switched off gets the level
        name (already the family's own, resolved by the inference policy).
        """
        from backend.app.core.reasoning import profile_for

        effort = getattr(canonical, "reasoning_effort", None)
        think = canonical.think
        if effort is not None and not profile_for(canonical.model).toggleable:
            return effort
        if isinstance(think, str):
            return think  # legacy string effort that bypassed the validator
        return think

    @staticmethod
    def translate_generate_request(
        canonical: CanonicalCompletionRequest,
    ) -> Dict[str, Any]:
        """Translate canonical completion request to Ollama /api/generate format.

        Args:
            canonical: Canonical completion request

        Returns:
            Ollama API request body
        """
        prompt = canonical.prompt if isinstance(canonical.prompt, str) else canonical.prompt[0]

        payload: Dict[str, Any] = {
            "model": canonical.model,
            "prompt": prompt,
            "stream": canonical.stream,
        }

        # Build options
        options = OllamaOutTranslator._build_options_from_completion(canonical)
        if options:
            payload["options"] = options

        # Thinking mode goes at top level, NOT inside options
        think = OllamaOutTranslator._ollama_think(canonical)
        if think is not None:
            payload["think"] = think

        return payload

    @staticmethod
    def translate_embedding_request(
        canonical: CanonicalEmbeddingRequest,
    ) -> Dict[str, Any]:
        """Translate canonical embedding request to Ollama format.

        Args:
            canonical: Canonical embedding request

        Returns:
            Request body for Ollama's /api/embed
        """
        payload: Dict[str, Any] = {
            "model": canonical.model,
            "input": canonical.input,
            # Ollama's default is to cut a text that is too long and not say so.
            "truncate": canonical.truncate,
        }
        if canonical.dimensions is not None:
            payload["dimensions"] = canonical.dimensions
        return payload

    @staticmethod
    def _finish_reason(data: Dict[str, Any], called_tool: bool) -> Optional[str]:
        """OpenAI's reason for the end of an Ollama answer; None if it goes on.

        As in Ollama's own OpenAI endpoint, "length" comes before "tool_calls":
        an answer that ran into its limit may have an incomplete call.
        """
        if data.get("done_reason") == "length":
            return "length"
        if called_tool:
            return "tool_calls"
        return "stop" if data.get("done") else None

    @staticmethod
    def translate_chat_response(
        ollama_response: Dict[str, Any],
        request_id: str,
        model: str,
    ) -> CanonicalChatResponse:
        """Translate Ollama chat response to canonical format.

        Ollama response format:
        {
            "model": "llama3.2",
            "message": {"role": "assistant", "content": "..."},
            "done": true,
            "total_duration": 123456789,
            "load_duration": 1234567,
            "prompt_eval_count": 10,
            "prompt_eval_duration": 12345678,
            "eval_count": 50,
            "eval_duration": 123456789
        }

        Args:
            ollama_response: Raw Ollama response
            request_id: Request ID for the response
            model: Model name

        Returns:
            CanonicalChatResponse
        """
        message = ollama_response.get("message", {})

        # Parse tool_calls from Ollama response (dict arguments → JSON string)
        tool_calls = None
        if "tool_calls" in message and message["tool_calls"]:
            tool_calls = []
            for i, tc in enumerate(message["tool_calls"]):
                func = tc.get("function", {})
                args = func.get("arguments", {})
                if isinstance(args, dict):
                    args = json.dumps(args)
                tool_calls.append(
                    CanonicalToolCall(
                        id=tc.get("id", f"call_{i}"),
                        type="function",
                        function=CanonicalFunctionCall(
                            name=func.get("name", ""),
                            arguments=args,
                        ),
                    )
                )

        choice = CanonicalChoice(
            index=0,
            message=CanonicalMessage(
                role=MessageRole(message.get("role", "assistant")),
                content=message.get("content") or None,
                reasoning=message.get("thinking") or None,
                tool_calls=tool_calls,
            ),
            finish_reason=OllamaOutTranslator._finish_reason(ollama_response, bool(tool_calls)),
        )

        # Extract usage info
        usage = OllamaOutTranslator._usage(ollama_response)

        return CanonicalChatResponse(
            id=request_id,
            created=int(time.time()),
            model=model,
            choices=[choice],
            usage=usage,
        )

    @staticmethod
    async def translate_chat_stream(
        ollama_stream: AsyncIterator[bytes],
        request_id: str,
        model: str,
    ) -> AsyncIterator[CanonicalStreamChunk]:
        """Translate Ollama streaming response to canonical stream chunks.

        Ollama streams JSON objects line by line:
        {"model":"llama3.2","message":{"role":"assistant","content":"Hello"},"done":false}
        {"model":"llama3.2","message":{"role":"assistant","content":" there"},"done":false}
        {"model":"llama3.2","message":{"role":"assistant","content":"!"},"done":true,...}

        Args:
            ollama_stream: Async iterator of response bytes
            request_id: Request ID
            model: Model name

        Yields:
            CanonicalStreamChunk objects

        Raises:
            BackendStreamError: the server reported an error in the stream, or
                ended it without a "done" line
        """
        buffer = ""
        decoder = Utf8StreamDecoder()   # a character split across chunks must not fail the stream
        # Ollama sends each call whole, mostly in a line of its own before the
        # "done" line. Clients put calls together by index, so it runs on.
        tool_calls_sent = 0
        finished = False

        async for chunk_bytes in end_last_line(ollama_stream):
            buffer += decoder.feed(chunk_bytes)

            # Process complete lines
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()

                if not line:
                    continue

                try:
                    data = json.loads(whole_characters(line))
                    raise_for_stream_error(data)

                    message = data.get("message", {})
                    content = message.get("content", "")
                    is_done = data.get("done", False)

                    # Parse tool_calls from streaming chunk
                    tc_deltas = None
                    if "tool_calls" in message and message["tool_calls"]:
                        from backend.app.core.canonical_schemas import CanonicalStreamToolCallDelta
                        tc_deltas = []
                        for tc in message["tool_calls"]:
                            func = tc.get("function", {})
                            args = func.get("arguments", {})
                            if isinstance(args, dict):
                                args = json.dumps(args)
                            tc_deltas.append(
                                CanonicalStreamToolCallDelta(
                                    index=tool_calls_sent,
                                    id=tc.get("id", f"call_{tool_calls_sent}"),
                                    type="function",
                                    function={
                                        "name": func.get("name", ""),
                                        "arguments": args,
                                    },
                                )
                            )
                            tool_calls_sent += 1

                    finish_reason = None
                    if is_done:
                        finished = True
                        finish_reason = OllamaOutTranslator._finish_reason(data, tool_calls_sent > 0)

                    thinking = message.get("thinking", "")

                    delta = CanonicalStreamDelta(
                        role=MessageRole.ASSISTANT if content or thinking or tc_deltas else None,
                        content=content if content else None,
                        reasoning=thinking if thinking else None,
                        tool_calls=tc_deltas,
                    )

                    choice = CanonicalStreamChoice(
                        index=0,
                        delta=delta,
                        finish_reason=finish_reason,
                    )

                    # Include usage in final chunk, if the server counted
                    usage = None
                    if is_done and ("prompt_eval_count" in data or "eval_count" in data):
                        usage = OllamaOutTranslator._usage(data)

                    yield CanonicalStreamChunk(
                        id=request_id or f"chatcmpl-{int(time.time())}",
                        created=int(time.time()),
                        model=model,
                        choices=[choice],
                        usage=usage,
                    )

                except json.JSONDecodeError:
                    continue

        if not finished:
            raise incomplete_stream()

    @staticmethod
    def translate_embedding_response(
        ollama_response: Dict[str, Any],
        request: CanonicalEmbeddingRequest,
    ) -> CanonicalEmbeddingResponse:
        """Translate the answer of Ollama's /api/embed to canonical format.

        Args:
            ollama_response: Raw Ollama response
            request: The request it answers

        Returns:
            CanonicalEmbeddingResponse

        Raises:
            BadAnswer: not one embedding for each text, so the client could not
                tell which text one belongs to, or one that is not numbers.
        """
        vectors = ollama_response.get("embeddings") or []
        if not isinstance(vectors, list):
            raise BadAnswer("something else than a list of embeddings")
        if request.input == "" and not vectors:
            vectors = [[]]  # Ollama has none for an empty text
        elif not all(vectors):
            raise BadAnswer("an empty embedding")
        texts = 1 if isinstance(request.input, str) else len(request.input)
        if len(vectors) != texts:
            raise BadAnswer(f"{len(vectors)} embeddings for {texts} texts")
        try:
            packed = [struct.pack(f"<{len(vector)}f", *vector) for vector in vectors]
        except (TypeError, struct.error, OverflowError):
            raise BadAnswer("an embedding that is not a list of numbers") from None
        if request.encoding_format == "base64":
            vectors = [b64encode(numbers).decode() for numbers in packed]

        return CanonicalEmbeddingResponse(
            data=[
                {"object": "embedding", "embedding": vector, "index": index}
                for index, vector in enumerate(vectors)
            ],
            model=request.model,
            usage=OllamaOutTranslator._usage(ollama_response),
        )

    @staticmethod
    def _usage(answer: Dict[str, Any]) -> UsageInfo:
        """The server's token counts. One that cannot be is 0, as on /api/chat."""
        prompt_tokens, completion_tokens = (
            whole_number(answer.get(key), 0, MAX_COLUMN_INT // 2) or 0  # their sum has a column too
            for key in ("prompt_eval_count", "eval_count")
        )
        return UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

    @staticmethod
    def _translate_message(msg: CanonicalMessage) -> Dict[str, Any]:
        """Translate canonical message to Ollama format."""
        result: Dict[str, Any] = {
            "role": msg.role.value,
        }

        # Handle multimodal content
        if isinstance(msg.content, list):
            text_parts = []
            images = []

            for block in msg.content:
                if isinstance(block, TextContent):
                    text_parts.append(block.text)
                elif isinstance(block, ImageBase64Content):
                    images.append(block.data)
                elif isinstance(block, ImageUrlContent):
                    # Ollama doesn't support URLs directly, would need to fetch
                    # For now, skip or log warning
                    pass
                elif isinstance(block, dict):
                    if block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                    elif block.get("type") == "image_base64":
                        images.append(block.get("data", ""))

            result["content"] = " ".join(text_parts)
            if images:
                result["images"] = images
        else:
            result["content"] = msg.content if msg.content is not None else ""

        # An earlier turn's reasoning, kept by the gateway policy for this
        # model: Ollama takes it as the assistant message's `thinking`.
        if msg.reasoning and msg.role == MessageRole.ASSISTANT:
            result["thinking"] = msg.reasoning

        # Add tool_calls with arguments converted from JSON string to dict
        if msg.tool_calls:
            result["tool_calls"] = []
            for tc in msg.tool_calls:
                args = tc.function.arguments
                if isinstance(args, str):
                    try:
                        args = json.loads(whole_characters(args))
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                result["tool_calls"].append({
                    "function": {
                        "name": tc.function.name,
                        "arguments": args,
                    },
                })

        return result

    @staticmethod
    def _build_options(canonical: CanonicalChatRequest) -> Dict[str, Any]:
        """Build Ollama options dict from canonical request."""
        options: Dict[str, Any] = {}

        if canonical.temperature is not None:
            options["temperature"] = canonical.temperature
        if canonical.top_p is not None:
            options["top_p"] = canonical.top_p
        if canonical.max_tokens is not None:
            options["num_predict"] = canonical.max_tokens
        if canonical.stop is not None:
            options["stop"] = canonical.stop
        if canonical.presence_penalty is not None:
            options["presence_penalty"] = canonical.presence_penalty
        if canonical.frequency_penalty is not None:
            options["frequency_penalty"] = canonical.frequency_penalty
        if canonical.seed is not None:
            options["seed"] = canonical.seed
        if canonical.top_k is not None:
            options["top_k"] = canonical.top_k
        if canonical.repeat_penalty is not None:
            options["repeat_penalty"] = canonical.repeat_penalty
        if canonical.min_p is not None:
            options["min_p"] = canonical.min_p

        # Merge opaque backend options (mirostat, tfs_z, num_ctx, etc.)
        if canonical.backend_options:
            options.update(canonical.backend_options)

        return options

    @staticmethod
    def _build_options_from_completion(
        canonical: CanonicalCompletionRequest,
    ) -> Dict[str, Any]:
        """Build Ollama options dict from canonical completion request."""
        options: Dict[str, Any] = {}

        if canonical.temperature is not None:
            options["temperature"] = canonical.temperature
        if canonical.top_p is not None:
            options["top_p"] = canonical.top_p
        if canonical.max_tokens is not None:
            options["num_predict"] = canonical.max_tokens
        if canonical.stop is not None:
            options["stop"] = canonical.stop
        if canonical.presence_penalty is not None:
            options["presence_penalty"] = canonical.presence_penalty
        if canonical.frequency_penalty is not None:
            options["frequency_penalty"] = canonical.frequency_penalty
        if canonical.seed is not None:
            options["seed"] = canonical.seed
        if canonical.top_k is not None:
            options["top_k"] = canonical.top_k
        if canonical.repeat_penalty is not None:
            options["repeat_penalty"] = canonical.repeat_penalty
        if canonical.min_p is not None:
            options["min_p"] = canonical.min_p

        # Merge opaque backend options
        if canonical.backend_options:
            options.update(canonical.backend_options)

        return options

    @staticmethod
    def _translate_response_format(canonical: CanonicalChatRequest) -> Optional[Any]:
        """Translate response format to Ollama format."""
        if not canonical.response_format:
            return None

        if canonical.response_format.type == ResponseFormatType.JSON_OBJECT:
            return "json"

        if canonical.response_format.type == ResponseFormatType.JSON_SCHEMA:
            schema = canonical.response_format.json_schema
            if schema:
                # Ollama expects the schema directly
                return schema.get("schema", schema)

        return None
