############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# ollama.py: Ollama backend adapter for telemetry collection
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Ollama backend adapter for capability discovery and telemetry."""

import asyncio
from typing import Any, Optional
import time

import httpx

from backend.app.core.server_answers import (
    MAX_COLUMN_INT,
    Answer,
    error_text,
    fetch,
    model_entries,
    number,
    server_client,
    text,
    whole_number,
)
from backend.app.core.server_keys import REFUSED, ServerRefused
from backend.app.core.telemetry.models import (
    ERROR_KIND_TIMEOUT,
    BackendCapabilities,
    BackendHealth,
    GPUInfo,
    ModelInfo,
    TelemetrySnapshot,
    classify_transport_error,
)
from backend.app.logging_config import get_logger
from backend.app.settings import get_settings

logger = get_logger(__name__)

# Largest context a model gets unless its Modelfile sets num_ctx or an admin
# overrides it, so small models don't consume excessive VRAM.
_MAX_DEFAULT_CTX = 32768

# Asking for the details of every model: how many at the same time, how long
# for one, and how long for all of them.
_SHOW_CONCURRENCY = 8
_SHOW_SECONDS = 15.0
_SHOW_ALL_SECONDS = 60.0
_SHOW_MAX_BYTES = 1024 * 1024  # the largest honest ones are around 100 KB


class OllamaAdapter:
    """
    Adapter for Ollama backend telemetry and capability discovery.

    Ollama API endpoints used:
    - GET /api/version - Engine version
    - GET /api/tags - List available models
    - POST /api/ps - List running/loaded models
    - GET /api/show - Get model details (optional)
    """

    def __init__(self, base_url: str, timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._settings = get_settings()
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = server_client(base_url=self.base_url, timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def _get(self, client: httpx.AsyncClient, path: str) -> Answer:
        return await fetch(client, "GET", path, timeout=self.timeout)

    async def health_check(self) -> BackendHealth:
        """
        Perform a health check on the Ollama backend.

        Returns:
            BackendHealth result
        """
        start_time = time.monotonic()
        try:
            client = await self._get_client()
            response = await self._get(client, "/api/tags")

            latency_ms = (time.monotonic() - start_time) * 1000

            if response.status_code == 200:
                return BackendHealth(
                    is_healthy=True,
                    status_code=response.status_code,
                    latency_ms=latency_ms,
                )
            else:
                return BackendHealth(
                    is_healthy=False,
                    status_code=response.status_code,
                    latency_ms=latency_ms,
                    error_message=f"HTTP {response.status_code}",
                )

        except (httpx.TimeoutException, TimeoutError):
            latency_ms = (time.monotonic() - start_time) * 1000
            return BackendHealth(
                is_healthy=False,
                latency_ms=latency_ms,
                error_message="Connection timeout",
                error_kind=ERROR_KIND_TIMEOUT,
            )
        except Exception as e:
            latency_ms = (time.monotonic() - start_time) * 1000
            return BackendHealth(
                is_healthy=False,
                latency_ms=latency_ms,
                error_message=error_text(e),
                error_kind=classify_transport_error(e),
            )

    async def discover_capabilities(self) -> BackendCapabilities:
        """
        Discover backend capabilities.

        Returns:
            BackendCapabilities with models, version, and features
        """
        caps = BackendCapabilities()

        try:
            client = await self._get_client()

            # Get version
            version = await self._get_version(client)
            caps.engine_version = version

            # Get models
            models = await self._get_models(client)
            caps.models = models

            # Get loaded models
            loaded = await self._get_loaded_models(client)
            caps.loaded_models = loaded

            # Mark which models are loaded
            for model in caps.models:
                model.is_loaded = model.name in loaded

            caps.is_healthy = True

        except ServerRefused:
            raise  # nothing was learned, so nothing may be remembered
        except Exception as e:
            logger.warning("ollama_capability_discovery_failed", error=error_text(e))
            caps.is_healthy = False
            caps.error_message = error_text(e)

        return caps

    async def get_telemetry(self, backend_id: int) -> TelemetrySnapshot:
        """
        Get current telemetry from the backend.

        Args:
            backend_id: Backend ID for the snapshot

        Returns:
            TelemetrySnapshot with current metrics
        """
        snapshot = TelemetrySnapshot(backend_id=backend_id)

        try:
            client = await self._get_client()

            # Get loaded models
            loaded = await self._get_loaded_models(client)
            snapshot.loaded_models = loaded

            # Try to get GPU info if available
            # Ollama doesn't expose this directly, but some setups have a sidecar
            gpu_info = await self._try_get_gpu_info(client)
            if gpu_info:
                snapshot.gpu_utilization = gpu_info.utilization
                snapshot.gpu_memory_used_gb = gpu_info.memory_used_gb
                snapshot.gpu_memory_total_gb = gpu_info.memory_total_gb
                snapshot.gpu_temperature = gpu_info.temperature

            snapshot.is_healthy = True

        except Exception as e:
            logger.debug("ollama_telemetry_failed", error=error_text(e))
            snapshot.is_healthy = False

        return snapshot

    async def _get_version(self, client: httpx.AsyncClient) -> Optional[str]:
        """Get Ollama version."""
        try:
            response = await self._get(client, "/api/version")
            if response.status_code == 200:
                return text(response.json_object().get("version"), 50)
        except Exception:
            pass

        # Try parsing from headers
        try:
            response = await self._get(client, "/api/tags")
            return text(response.headers.get("x-ollama-version"), 50)
        except Exception:
            pass

        return None

    async def _get_models(self, client: httpx.AsyncClient) -> list[ModelInfo]:
        """Get list of available models, enriched with /api/show data."""
        models = []

        try:
            response = await self._get(client, "/api/tags")
            if response.status_code in REFUSED:
                raise ServerRefused(f"HTTP {response.status_code}")
            if response.status_code != 200:
                return models

            entries, skipped = model_entries(response.json_object(), "models", "name")
            if skipped:
                logger.warning(
                    "ollama_models_skipped", url=self.base_url, skipped=skipped, kept=len(entries)
                )
            for name, model_data in entries:
                # Parse model details from /api/tags
                details = self._as_dict(model_data.get("details"))

                # Estimate parameter count from name or details
                param_count = text(details.get("parameter_size"), 50)
                if not param_count:
                    for size in ["70b", "34b", "13b", "7b", "3b", "1b"]:
                        if size in name.lower():
                            param_count = size.upper()
                            break

                # Newer Ollama also lists each model's *maximum* context here.
                # It is not the size to load the model at: that comes from
                # /api/show below. If that call fails, context_length stays
                # None and the saved value is kept. A model with nothing saved
                # yet gets the capped maximum until /api/show works: without
                # num_ctx, and with none in the Modelfile, Ollama picks its own
                # default (up to 256k on large GPUs).
                listed_max = self._as_int(details.get("context_length"))

                models.append(
                    ModelInfo(
                        name=name,
                        family=text(details.get("family"), 100),
                        parameter_count=param_count,
                        quantization=text(details.get("quantization_level"), 50),
                        fallback_context_length=min(
                            listed_max or _MAX_DEFAULT_CTX, _MAX_DEFAULT_CTX
                        ),
                        supports_multimodal=False,  # Will be set from capabilities below
                        supports_structured_output=True,
                    )
                )

            # Enrich models with /api/show data
            if models:
                show_results = await self._get_all_model_details(client, models)

                for model in models:
                    show_data = show_results.get(model.name)
                    if not show_data:
                        # Fall back to name-based multimodal heuristic
                        name_lower = model.name.lower()
                        if any(x in name_lower for x in ["llava", "vision", "-vl-", "-vl:"]):
                            model.supports_multimodal = True
                        continue

                    # Capabilities from /api/show
                    caps = show_data["capabilities"]
                    if caps:
                        model.capabilities = caps
                        model.supports_multimodal = "vision" in caps
                        model.supports_thinking = "thinking" in caps
                        model.supports_tools = "tools" in caps

                    # Format and parent model from details
                    model.model_format = show_data["format"]
                    model.parent_model = show_data["parent_model"]

                    # Keep the family from /api/tags if set, otherwise use first from /api/show
                    if not model.family:
                        model.family = show_data["family"]

                    # num_ctx from the Modelfile parameters
                    num_ctx = show_data["num_ctx"]

                    # Architecture fields from model_info
                    arch_fields = show_data["arch_fields"]
                    if arch_fields is not None:
                        # Set model_max_context to the architectural maximum
                        if arch_fields.get("context_length") is not None:
                            model.model_max_context = arch_fields["context_length"]
                        # Effective context_length: use num_ctx if configured,
                        # else model's architectural max, capped
                        if num_ctx is not None:
                            model.context_length = num_ctx
                        elif model.model_max_context is not None:
                            model.context_length = min(model.model_max_context, _MAX_DEFAULT_CTX)
                        else:
                            model.context_length = 4096
                        model.embedding_length = arch_fields.get("embedding_length")
                        model.head_count = arch_fields.get("head_count")
                        model.layer_count = arch_fields.get("layer_count")
                        model.feed_forward_length = arch_fields.get("feed_forward_length")

        except ServerRefused:
            raise  # not the same as a server without models
        except Exception as e:
            logger.warning("ollama_get_models_failed", url=self.base_url, error=error_text(e))

        return models

    async def _get_all_model_details(
        self, client: httpx.AsyncClient, models: list[ModelInfo]
    ) -> dict[str, dict]:
        """The details of the models by name; those that failed are missing.

        Few at a time and with a time limit for all of them: the server says how
        many models it has, and one that lists many and answers slowly would
        otherwise keep discovery busy.
        """
        found: dict[str, dict] = {}
        slots = asyncio.Semaphore(_SHOW_CONCURRENCY)

        async def one(name: str) -> None:
            async with slots:
                details = await self._get_model_details(client, name)
            if details:
                found[name] = details

        try:
            async with asyncio.timeout(_SHOW_ALL_SECONDS):
                await asyncio.gather(*(one(m.name) for m in models))
        except TimeoutError:
            logger.warning(
                "ollama_show_timeout", url=self.base_url, models=len(models), answered=len(found)
            )
        return found

    async def _get_model_details(self, client: httpx.AsyncClient, model_name: str) -> dict:
        """Fetch rich model details from /api/show.

        Args:
            client: HTTP client
            model_name: Model name to query

        Returns:
            What MindRouter uses of the answer, checked, or empty dict on failure
        """
        try:
            response = await fetch(
                client, "POST", "/api/show", json={"name": model_name},
                timeout=_SHOW_SECONDS, max_bytes=_SHOW_MAX_BYTES,
            )
            if response.status_code == 200:
                data = response.json_object()
                return self._read_model_details(data) if data else {}
        except Exception as e:
            logger.debug("ollama_show_failed", model=model_name, error=error_text(e))
        return {}

    @classmethod
    def _read_model_details(cls, data: dict) -> dict:
        """The parts of an /api/show answer that MindRouter uses."""
        details = cls._as_dict(data.get("details"))
        families = details.get("families")
        caps = data.get("capabilities")
        model_info = cls._as_dict(data.get("model_info"))
        return {
            "capabilities": [
                c for c in (text(c, 50) for c in caps[:50]) if c
            ] if isinstance(caps, list) else [],
            "format": text(details.get("format"), 50),
            "parent_model": text(details.get("parent_model"), 200),
            "family": text(families[0], 100) if isinstance(families, list) and families else None,
            "num_ctx": cls._parse_num_ctx(data.get("parameters")),
            "arch_fields": cls._extract_arch_fields(model_info) if model_info else None,
        }

    @staticmethod
    def _as_dict(value: Any) -> dict:
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _parse_num_ctx(parameters: Any) -> Optional[int]:
        """Parse num_ctx from Ollama Modelfile parameters string.

        The parameters string is newline-delimited key-value pairs, e.g.:
            stop           "<|eot_id|>"
            num_ctx        8192
            temperature    0.7
        """
        if not isinstance(parameters, str):
            return None
        for line in parameters[:65536].splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "num_ctx":
                try:
                    return whole_number(int(parts[1]), 0, MAX_COLUMN_INT)
                except (ValueError, IndexError):
                    pass
        return None

    @staticmethod
    def _as_int(value: object) -> Optional[int]:
        """Reduce a GGUF architecture value to a single int, or None.

        Ollama reports some fields (``attention.head_count``,
        ``feed_forward_length``) as one value per layer for architectures
        whose layers differ. The models table stores a single integer, so a
        list is reduced to its largest entry; layers without the feature
        report 0 and must not win. Anything non-numeric, or too large for the
        column, becomes None.
        """
        if isinstance(value, list):
            numbers = [n for n in map(OllamaAdapter._as_int, value[:1000]) if n is not None]
            return max(numbers, default=None)
        return whole_number(value, 0, MAX_COLUMN_INT) if isinstance(value, int) else None

    @staticmethod
    def _extract_arch_fields(model_info: dict) -> dict:
        """Extract architecture fields from model_info dict.

        model_info keys are prefixed with the architecture name,
        e.g. "qwen3.context_length", "qwen3.embedding_length". Every value
        is an int or None, even when Ollama reports a per-layer list.
        """
        arch = text(model_info.get("general.architecture"), 100) or ""
        fields = {
            "context_length": "context_length",
            "embedding_length": "embedding_length",
            "head_count": "attention.head_count",
            "layer_count": "block_count",
            "feed_forward_length": "feed_forward_length",
        }
        return {
            name: OllamaAdapter._as_int(model_info.get(f"{arch}.{key}"))
            for name, key in fields.items()
        }

    async def _get_loaded_models(self, client: httpx.AsyncClient) -> list[str]:
        """Get list of currently loaded models."""
        loaded = []

        try:
            # Ollama 0.1.24+ supports /api/ps
            response = await fetch(client, "POST", "/api/ps", json={}, timeout=self.timeout)
            if response.status_code == 200:
                entries, _ = model_entries(response.json_object(), "models", "name")
                loaded = [name for name, _ in entries]
        except Exception:
            # Older Ollama versions don't have /api/ps
            pass

        return loaded

    async def _try_get_gpu_info(self, client: httpx.AsyncClient) -> Optional[GPUInfo]:
        """
        Try to get GPU info from a sidecar or custom endpoint.

        Some Ollama deployments have a GPU metrics sidecar at /gpu-info.
        """
        try:
            response = await self._get(client, "/gpu-info")
            if response.status_code == 200:
                data = response.json_object()
                return GPUInfo(
                    utilization=number(data.get("utilization"), 0, 100),
                    memory_used_gb=number(data.get("memory_used_gb"), 0, 100_000),
                    memory_total_gb=number(data.get("memory_total_gb"), 0, 100_000),
                    temperature=number(data.get("temperature"), -100, 300),
                    name=text(data.get("name"), 200),
                )
        except Exception:
            pass

        return None
