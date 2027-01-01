############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# canonical_schemas.py: Internal canonical request/response schemas
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Canonical request/response schemas for API translation.

These schemas serve as the internal representation that all incoming requests
are converted to, and from which backend-specific requests are generated.
"""

import json
import re
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

# Permitted characters in a model name. Deliberately broad enough for
# HuggingFace-style ids ("black-forest-labs/FLUX.2-dev") and served-model
# aliases, while rejecting the HTML/script metacharacters (< > " ' & space …)
# that would let a hostile model name become stored XSS in admin views.
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:/\-]{1,128}$")


class ContentType(str, Enum):
    """Types of content in a message."""
    TEXT = "text"
    IMAGE_URL = "image_url"
    IMAGE_BASE64 = "image_base64"


class ImageDetail(str, Enum):
    """Image detail level for vision models."""
    AUTO = "auto"
    LOW = "low"
    HIGH = "high"


class MessageRole(str, Enum):
    """Message roles in a conversation."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ResponseFormatType(str, Enum):
    """Response format types."""
    TEXT = "text"
    JSON_OBJECT = "json_object"
    JSON_SCHEMA = "json_schema"


# Content Block Types
class TextContent(BaseModel):
    """Text content block."""
    type: Literal["text"] = "text"
    text: str


class ImageUrlContent(BaseModel):
    """Image URL content block."""
    type: Literal["image_url"] = "image_url"
    image_url: Dict[str, Any]  # {"url": "...", "detail": "auto|low|high"}


class ImageBase64Content(BaseModel):
    """Base64 encoded image content block."""
    type: Literal["image_base64"] = "image_base64"
    data: str
    media_type: str = "image/png"


ContentBlock = Union[TextContent, ImageUrlContent, ImageBase64Content]


class CanonicalFunctionCall(BaseModel):
    """Function call within a tool call."""
    name: str
    arguments: str  # JSON string


class CanonicalToolCall(BaseModel):
    """A tool call from the assistant."""
    id: str
    type: str = "function"
    function: CanonicalFunctionCall


class CanonicalToolDefinition(BaseModel):
    """A tool definition provided in the request."""
    type: str = "function"
    function: Dict[str, Any]  # name, description, parameters


class CanonicalStreamToolCallDelta(BaseModel):
    """Delta for a tool call in a streaming response."""
    index: int
    id: Optional[str] = None
    type: Optional[str] = None
    function: Optional[Dict[str, Any]] = None  # name, arguments (partial)


# Replacements that turn a JSON text into one JSON string in which only the
# escapes of letters are still escapes. The order matters.
_ONLY_LETTERS_ESCAPED = (
    ("\\\\", "\0"),  # a backslash, held by "\0": a "u" after it is just a letter
    ("\\u005c", "\0"), ("\\u005C", "\0"), ("\\u0022", '\\"'),  # JSON has to escape these two
    ("\\", "\\\\"), ("\\\\u", "\\u"),
    ("\\u000", "\\\\u000"), ("\\u001", "\\\\u001"),  # and control characters
    ('"', '\\"'),
)


def _with_letters(text: str) -> str:
    """JSON text with letters in place of their ``\\uXXXX`` escapes.

    The text is not parsed: that is slow for a long one, and a repeated key or
    spaces would be missing from the count.
    """
    if "\\u" not in text:
        return text
    quoted = text
    for old, new in _ONLY_LETTERS_ESCAPED:
        quoted = quoted.replace(old, new)
    try:
        return json.loads(f'"{quoted}"', strict=False).replace("\0", "\\\\")
    except ValueError:  # a broken escape: measure the text as it is
        return text


class CanonicalMessage(BaseModel):
    """Canonical message representation."""
    role: MessageRole
    content: Optional[Union[str, List[ContentBlock]]] = None
    reasoning: Optional[str] = Field(default=None, serialization_alias="reasoning_content")
    name: Optional[str] = None  # For tool messages
    tool_calls: Optional[List[CanonicalToolCall]] = None
    tool_call_id: Optional[str] = None  # For tool response messages

    def get_text_content(self) -> str:
        """Extract text content from message."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        text_parts = []
        for block in self.content:
            if isinstance(block, TextContent):
                text_parts.append(block.text)
            elif isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(block.get("text", ""))
        return " ".join(text_parts)

    def tool_call_texts(self) -> List[str]:
        """The names and arguments of the called tools, for measuring them.

        Arguments are JSON, where a letter outside ASCII is often written as an
        escape of six characters. The model reads the letter.
        """
        texts = []
        for call in self.tool_calls or []:
            texts += [call.function.name, _with_letters(call.function.arguments)]
        return texts

    def has_images(self) -> bool:
        """Check if message contains images."""
        if self.content is None or isinstance(self.content, str):
            return False
        for block in self.content:
            if isinstance(block, (ImageUrlContent, ImageBase64Content)):
                return True
            if isinstance(block, dict) and block.get("type") in ("image_url", "image_base64"):
                return True
        return False


class ResponseFormat(BaseModel):
    """Response format specification."""
    type: ResponseFormatType = ResponseFormatType.TEXT
    json_schema: Optional[Dict[str, Any]] = None  # For json_schema type


class CanonicalChatRequest(BaseModel):
    """Canonical chat completion request."""
    # Required
    model: str
    messages: List[CanonicalMessage]

    # Optional parameters
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    stream: bool = False
    include_usage: bool = False  # client requested usage in the stream (stream_options.include_usage)
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = Field(default=None, ge=-2, le=2)
    frequency_penalty: Optional[float] = Field(default=None, ge=-2, le=2)
    seed: Optional[int] = None

    # Extended sampling parameters
    top_k: Optional[int] = Field(default=None, ge=1)
    repeat_penalty: Optional[float] = None  # vLLM calls this "repetition_penalty"
    min_p: Optional[float] = Field(default=None, ge=0, le=1)

    # Reasoning mode: the on/off switch and the level, as one setting.
    # `think` is the switch; `reasoning_effort` is a gateway level
    # (core/reasoning.py GATEWAY_LEVELS) that the inference policy translates
    # to the target family's own name. A string `think` is the legacy form
    # ("low" meant gpt-oss effort) and is folded into the pair by the
    # validator below, so translators downstream only ever see a bool here.
    think: Optional[Union[bool, str]] = None
    reasoning_effort: Optional[str] = None

    # vLLM chat_template_kwargs the gateway does not model (e.g. Qwen's
    # preserve_thinking); forwarded unchanged to vLLM backends.
    chat_template_kwargs: Optional[Dict[str, Any]] = None

    # Opaque backend-specific options (e.g. Ollama mirostat, tfs_z, num_ctx)
    backend_options: Optional[Dict[str, Any]] = None

    # Server-side context truncation (Responses API truncation:"auto"):
    # on context overflow, drop oldest turns instead of failing.
    auto_truncate: bool = False

    # Tool calling
    tools: Optional[List[CanonicalToolDefinition]] = None
    tool_choice: Optional[Any] = None

    # Structured output
    response_format: Optional[ResponseFormat] = None

    # Additional OpenAI-compatible fields
    n: int = 1  # Number of completions
    user: Optional[str] = None

    # MindRouter metadata (not sent to backend)
    request_id: Optional[str] = None
    user_id: Optional[int] = None
    api_key_id: Optional[int] = None

    @field_validator("n")
    @classmethod
    def _clamp_n(cls, v: int) -> int:
        """Clamp the completion count to a sane bound.

        Guards against a single request asking for an unbounded number of
        parallel completions (a resource-amplification DoS). Non-breaking for
        any request with n in [1, settings.max_completions_n].
        """
        from backend.app.settings import get_settings

        if v is None or v < 1:
            return 1
        # getattr fallback keeps this robust if the shared setting has not yet
        # been added (concurrent settings work); default matches the contract.
        max_n = getattr(get_settings(), "max_completions_n", 8)
        return min(v, max_n)

    @model_validator(mode="after")
    def _normalize_reasoning(self) -> "CanonicalChatRequest":
        """Fold legacy string `think` into the (switch, level) pair and
        validate the level against the gateway vocabulary.

        An unknown level raises here, which every inbound route already
        turns into a 400 naming the accepted values, instead of a vLLM
        template exception surfacing from the backend.
        """
        from backend.app.core.reasoning import normalize_level, split_legacy_think

        think, effort = split_legacy_think(self.think, self.reasoning_effort)
        if effort is not None:
            effort = normalize_level(effort)
        self.think = think
        self.reasoning_effort = effort
        return self

    def requires_multimodal(self) -> bool:
        """Check if request requires multimodal capabilities."""
        return any(msg.has_images() for msg in self.messages)

    def requires_structured_output(self) -> bool:
        """Check if request requires structured output."""
        return (
            self.response_format is not None
            and self.response_format.type != ResponseFormatType.TEXT
        )

    def get_system_prompt(self) -> Optional[str]:
        """Extract system prompt from messages."""
        for msg in self.messages:
            if msg.role == MessageRole.SYSTEM:
                return msg.get_text_content()
        return None


class CanonicalCompletionRequest(BaseModel):
    """Canonical text completion request (legacy endpoint)."""
    model: str
    prompt: Union[str, List[str]]

    # Optional parameters
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = Field(default=None, ge=-2, le=2)
    frequency_penalty: Optional[float] = Field(default=None, ge=-2, le=2)
    seed: Optional[int] = None
    suffix: Optional[str] = None
    echo: bool = False
    n: int = 1
    best_of: int = 1

    # Extended sampling parameters
    top_k: Optional[int] = Field(default=None, ge=1)
    repeat_penalty: Optional[float] = None  # vLLM calls this "repetition_penalty"
    min_p: Optional[float] = Field(default=None, ge=0, le=1)

    # Opaque backend-specific options (e.g. Ollama mirostat, tfs_z, num_ctx)
    backend_options: Optional[Dict[str, Any]] = None

    # Structured output
    response_format: Optional[ResponseFormat] = None

    # Thinking mode (same contract as CanonicalChatRequest)
    think: Optional[Union[bool, str]] = None
    reasoning_effort: Optional[str] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None

    # MindRouter metadata
    request_id: Optional[str] = None
    user_id: Optional[int] = None
    api_key_id: Optional[int] = None

    def to_chat_request(self) -> CanonicalChatRequest:
        """Convert to chat request format."""
        prompt_text = self.prompt if isinstance(self.prompt, str) else self.prompt[0]
        return CanonicalChatRequest(
            model=self.model,
            messages=[CanonicalMessage(role=MessageRole.USER, content=prompt_text)],
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stream=self.stream,
            stop=self.stop,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
            seed=self.seed,
            top_k=self.top_k,
            repeat_penalty=self.repeat_penalty,
            min_p=self.min_p,
            backend_options=self.backend_options,
            response_format=self.response_format,
            think=self.think,
            reasoning_effort=self.reasoning_effort,
            chat_template_kwargs=self.chat_template_kwargs,
            n=self.n,
            request_id=self.request_id,
            user_id=self.user_id,
            api_key_id=self.api_key_id,
        )


class CanonicalEmbeddingRequest(BaseModel):
    """Canonical embedding request."""
    model: str
    input: Union[str, List[str]]

    # Optional parameters
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: Optional[int] = None
    # Ollama's own field: cut a text that is too long for the model. Without it
    # such a text is an error, as it is on vLLM.
    truncate: bool = False

    # MindRouter metadata
    request_id: Optional[str] = None
    user_id: Optional[int] = None
    api_key_id: Optional[int] = None


# Response Schemas
class UsageInfo(BaseModel):
    """Token usage information."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    is_estimated: bool = False


class CanonicalChoice(BaseModel):
    """A single completion choice."""
    index: int = 0
    message: Optional[CanonicalMessage] = None
    text: Optional[str] = None  # For completion response
    finish_reason: Optional[str] = None
    logprobs: Optional[Any] = None


class CanonicalStreamDelta(BaseModel):
    """Delta content for streaming responses."""
    role: Optional[MessageRole] = None
    content: Optional[str] = None
    reasoning: Optional[str] = Field(default=None, serialization_alias="reasoning_content")
    tool_calls: Optional[List[CanonicalStreamToolCallDelta]] = None


class CanonicalStreamChoice(BaseModel):
    """A streaming choice."""
    index: int = 0
    delta: CanonicalStreamDelta
    finish_reason: Optional[str] = None


class CanonicalChatResponse(BaseModel):
    """Canonical chat completion response."""
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[CanonicalChoice]
    usage: Optional[UsageInfo] = None

    # MindRouter additions
    backend_id: Optional[int] = None
    queue_delay_ms: Optional[int] = None
    processing_time_ms: Optional[int] = None


class CanonicalStreamChunk(BaseModel):
    """Canonical streaming chunk."""
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[CanonicalStreamChoice]
    usage: Optional[UsageInfo] = None  # Only in final chunk


class CanonicalEmbeddingResponse(BaseModel):
    """Canonical embedding response."""
    object: str = "list"
    data: List[Dict[str, Any]]  # [{"object": "embedding", "embedding": [...], "index": 0}]
    model: str
    usage: UsageInfo


# Rerank / Score Schemas
class CanonicalRerankRequest(BaseModel):
    """Canonical rerank request."""
    model: str
    query: str
    documents: List[str]
    top_n: Optional[int] = None
    return_documents: bool = True

    # MindRouter metadata
    request_id: Optional[str] = None
    user_id: Optional[int] = None
    api_key_id: Optional[int] = None


class CanonicalRerankResult(BaseModel):
    """A single rerank result."""
    index: int
    relevance_score: float
    document: Optional[Dict[str, Any]] = None


class CanonicalRerankResponse(BaseModel):
    """Canonical rerank response."""
    id: str = ""
    model: str = ""
    results: List[CanonicalRerankResult] = []
    usage: UsageInfo = UsageInfo()


class CanonicalScoreRequest(BaseModel):
    """Canonical score request."""
    model: str
    text_1: str
    text_2: Union[str, List[str]]

    # MindRouter metadata
    request_id: Optional[str] = None
    user_id: Optional[int] = None
    api_key_id: Optional[int] = None


class CanonicalScoreData(BaseModel):
    """A single score data point."""
    index: int
    score: float


class CanonicalScoreResponse(BaseModel):
    """Canonical score response."""
    id: str = ""
    object: str = "list"
    model: str = ""
    data: List[CanonicalScoreData] = []
    usage: UsageInfo = UsageInfo()


# Image Generation Schemas
class CanonicalImageRequest(BaseModel):
    """Canonical image generation request (OpenAI /v1/images/generations compatible)."""
    model: str
    prompt: str

    # Generation parameters
    n: int = 1  # Number of images
    size: str = "1024x1024"  # e.g. "1024x1024", "512x512", "1024x1792"
    quality: str = "standard"  # "standard" or "hd"
    style: Optional[str] = None  # "vivid" or "natural" (optional)
    response_format: Optional[str] = "url"  # "url" or "b64_json"

    # Extended parameters (FLUX-specific)
    num_inference_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = None

    # Image-to-image / reference-edit (img2img). When `image` is set the request
    # is routed to the backend's /v1/images/edits route instead of /generations.
    # Each entry is a base64-encoded reference image (data-URI accepted).
    # `strength` is carried for forward-compat; FLUX.2 Klein (distilled) ignores it.
    image: Optional[List[str]] = None
    strength: Optional[float] = None

    # "transparent" | "opaque" | "auto" (OpenAI's field), or None when the
    # caller did not send it. Transparency is made after generation by a
    # matting server (services/image_matting.py), never by the diffusion
    # backend, so this is not forwarded to it.
    background: Optional[str] = None

    # MindRouter metadata
    request_id: Optional[str] = None
    user_id: Optional[int] = None
    api_key_id: Optional[int] = None
    user: Optional[str] = None
    policy_verdict: Optional[dict] = None  # Populated by LLM-as-judge

    @field_validator("model")
    @classmethod
    def _validate_model_format(cls, v: str) -> str:
        """Reject model names carrying HTML/script metacharacters.

        The model name is echoed into admin request views; a name like
        ``<script>…`` would otherwise be stored and rendered there. This is a
        pure format check — it does NOT validate against the model registry,
        so any legitimately-installed diffusion model name still passes.
        """
        if not isinstance(v, str) or not _MODEL_NAME_RE.match(v):
            raise ValueError("invalid model name")
        return v


class CanonicalImageData(BaseModel):
    """A single generated image."""
    url: Optional[str] = None
    b64_json: Optional[str] = None
    revised_prompt: Optional[str] = None
    # Set only when the caller sent `background`: whether THIS image has
    # transparent pixels.
    has_alpha: Optional[bool] = None


class CanonicalImageResponse(BaseModel):
    """Canonical image generation response."""
    created: int
    data: List[CanonicalImageData]
    # Set only when the caller sent `background`: what was produced,
    # "transparent" or "opaque" (OpenAI's response field).
    background: Optional[str] = None

    # MindRouter additions
    backend_id: Optional[int] = None
    processing_time_ms: Optional[int] = None


class CanonicalErrorResponse(BaseModel):
    """Canonical error response."""
    error: Dict[str, Any]  # {"message": "...", "type": "...", "code": "..."}


# Model Information
class CanonicalModelInfo(BaseModel):
    """Model information for /v1/models listing."""
    id: str
    object: str = "model"
    created: int
    owned_by: str = "mindrouter"

    # What kind of model this is (api/models_api.py TYPES: chat, embedding,
    # reranking, tts, stt, image, video, mesh, decision, extract) and the
    # endpoint that uses it.
    type: str = "chat"
    endpoint: Optional[str] = None

    # Extended info
    capabilities: Optional[Dict[str, bool]] = None  # vision, embeddings, structured_output
    backends: Optional[List[str]] = None  # List of backend names

    # Model details
    context_length: Optional[int] = None  # Effective context window (num_ctx injected)
    model_max_context: Optional[int] = None  # Architectural maximum
    parameter_count: Optional[str] = None  # e.g. "7B", "70B"
    quantization: Optional[str] = None  # e.g. "Q4_K_M", "FP16"
    family: Optional[str] = None  # e.g. "llama", "qwen2"

    # Reasoning controls this model understands (core/reasoning.py
    # ReasoningProfile.describe): toggleable, native levels, default level.
    reasoning: Optional[Dict[str, Any]] = None

    # Gateway sampling for this model (core/sampling_policy.py
    # SamplingPolicy.describe): default_temperature, default_top_p,
    # min_temperature, max_tokens; None = the model server decides.
    sampling: Optional[Dict[str, Any]] = None

    # Alias info
    is_alias: Optional[bool] = None
    alias_target: Optional[str] = None


class CanonicalModelList(BaseModel):
    """List of available models."""
    object: str = "list"
    data: List[CanonicalModelInfo]


# Video Generation Schemas
#
# v1 scope: text-to-video, single clip. Fields for image conditioning,
# keyframes, and multi-shot storyboards are deliberately NOT modeled here yet
# (see docs/video-generation-plan.md — deferred to later phases). The request
# is structured so those extend additively without reshaping v1.
class VideoJobStatus(str, Enum):
    """Lifecycle states for a video generation job (gateway-side)."""
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class CanonicalVideoRequest(BaseModel):
    """Canonical video generation request (text-to-video, single clip).

    Deliberately OpenAI-video-shaped where a convention exists (``seconds`` as a
    string, ``size`` as ``"WIDTHxHEIGHT"``) so stock clients interoperate. The
    worker-facing translation lives in ``translators/video_out.py``.
    """
    model: str
    prompt: str

    # Generation parameters. size/seconds/fps/quality are snapped to the legal
    # preset grid before dispatch (torch.compile is warmed per-shape on the
    # worker, so off-menu values are rejected, not silently recompiled).
    size: str = "1280x704"          # "WIDTHxHEIGHT"; must be multiples of 32 for the video model
    seconds: str = "5"              # clip duration, string per OpenAI video convention
    fps: int = 24
    quality: str = "standard"       # "draft" | "standard" | "final"
    negative_prompt: Optional[str] = None
    seed: Optional[int] = None

    # MindRouter metadata (mirrors CanonicalImageRequest)
    request_id: Optional[str] = None
    user_id: Optional[int] = None
    api_key_id: Optional[int] = None
    user: Optional[str] = None
    policy_verdict: Optional[dict] = None  # Populated by LLM-as-judge


class CanonicalVideoJob(BaseModel):
    """Canonical view of a video job, echoed by every video endpoint.

    Shaped like OpenAI's video job object (``status`` uses ``in_progress``) so
    stock SDK polling loops work unmodified.
    """
    id: str                               # "vid-<24hex>"
    object: str = "video"
    status: VideoJobStatus = VideoJobStatus.QUEUED
    progress: float = 0.0                 # 0-100
    created_at: int
    started_at: Optional[int] = None
    completed_at: Optional[int] = None
    expires_at: Optional[int] = None
    eta_seconds: Optional[int] = None

    # Echoed request parameters
    model: str
    prompt: Optional[str] = None
    size: Optional[str] = None
    seconds: Optional[str] = None
    fps: Optional[int] = None
    quality: Optional[str] = None
    seed: Optional[int] = None

    # Output + accounting
    content_url: Optional[str] = None
    error: Optional[Dict[str, Any]] = None  # {"code": ..., "message": ...}
    usage: Optional[Dict[str, Any]] = None  # {duration_seconds, gpu_seconds, token_equivalent}

    # MindRouter internals
    backend_id: Optional[int] = None


class CanonicalVideoList(BaseModel):
    """List of a caller's video jobs."""
    object: str = "list"
    data: List[CanonicalVideoJob]
    total: int = 0
