############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# vllm.py: vLLM backend adapter for telemetry collection
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""vLLM backend adapter for capability discovery and telemetry."""

import time
from typing import Optional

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


class VLLMAdapter:
    """
    Adapter for vLLM backend telemetry and capability discovery.

    vLLM API endpoints used:
    - GET /health - Health check
    - GET /v1/models - List models (OpenAI-compatible)
    - GET /metrics - Prometheus metrics (optional)
    """

    def __init__(self, base_url: str, timeout: float = 10.0, has_own_key: bool = False):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._has_own_key = has_own_key  # its list of models can need a key MindRouter sends only with requests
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
        Perform a health check on the vLLM backend.

        Returns:
            BackendHealth result
        """
        start_time = time.monotonic()
        try:
            client = await self._get_client()

            # vLLM has /health endpoint
            response = await self._get(client, "/health")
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

            # Try /v1/models as fallback health check
            try:
                client = await self._get_client()
                response = await self._get(client, "/v1/models")
                if response.status_code == 200:
                    return BackendHealth(
                        is_healthy=True,
                        status_code=response.status_code,
                        latency_ms=latency_ms,
                    )
            except Exception:
                pass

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

            # Get version from headers or /version endpoint
            version = await self._get_version(client)
            caps.engine_version = version

            # Get models
            models = await self._get_models(client)
            caps.models = models

            # vLLM models are always loaded (one model per instance typically)
            caps.loaded_models = [m.name for m in models]
            for model in caps.models:
                model.is_loaded = True

            caps.is_healthy = True

        except ServerRefused:
            raise  # nothing was learned, so nothing may be remembered
        except Exception as e:
            logger.warning("vllm_capability_discovery_failed", error=error_text(e))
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

            # Get models (to know what's loaded)
            models = await self._get_models(client)
            snapshot.loaded_models = [m.name for m in models]

            # Try to get metrics from Prometheus endpoint
            metrics = await self._get_prometheus_metrics(client)
            if metrics:
                snapshot.gpu_utilization = metrics.get("gpu_utilization")
                snapshot.gpu_memory_used_gb = metrics.get("gpu_memory_used_gb")
                snapshot.gpu_memory_total_gb = metrics.get("gpu_memory_total_gb")
                snapshot.active_requests = metrics.get("active_requests", 0)
                snapshot.queued_requests = metrics.get("queued_requests", 0)
                snapshot.requests_per_second = metrics.get("requests_per_second")

            snapshot.is_healthy = True

        except Exception as e:
            logger.debug("vllm_telemetry_failed", error=error_text(e))
            snapshot.is_healthy = False

        return snapshot

    async def _get_version(self, client: httpx.AsyncClient) -> Optional[str]:
        """Get vLLM version."""
        try:
            # Try /version endpoint first
            response = await self._get(client, "/version")
            if response.status_code == 200:
                return text(response.json_object().get("version"), 50)
        except Exception:
            pass

        try:
            # Check server header
            response = await self._get(client, "/v1/models")
            server = response.headers.get("server", "")
            if "vllm" in server.lower():
                # Try to extract version
                parts = server.split("/")
                if len(parts) > 1:
                    return text(parts[1], 50)
        except Exception:
            pass

        return None

    async def _get_models(self, client: httpx.AsyncClient) -> list[ModelInfo]:
        """Get list of available models."""
        models = []

        try:
            response = await self._get(client, "/v1/models")
            if response.status_code in REFUSED and not (
                self._has_own_key and (await self.health_check()).is_healthy
            ):
                raise ServerRefused(f"HTTP {response.status_code}")
            if response.status_code != 200:
                return models

            entries, skipped = model_entries(response.json_object(), "data", "id")
            if skipped:
                logger.warning(
                    "vllm_models_skipped", url=self.base_url, skipped=skipped, kept=len(entries)
                )
            for model_id, model_data in entries:
                # Determine capabilities from model name
                model_lower = model_id.lower()
                supports_multimodal = any(
                    x in model_lower
                    for x in ["llava", "vision", "vl", "multimodal",
                              "qwen3.5", "qwen3.6", "qwen4", "gemma3", "gemma-3", "gemma4", "gemma-4",
                              "dots",      # dots.OCR / dots.mocr are vision/OCR models
                              "kimi-k3"]   # Kimi K3 is text + image
                )

                # Auto-detect thinking support for known model families
                supports_thinking = any(
                    x in model_lower
                    for x in ["qwen3", "qwen4", "gpt-oss", "deepseek-r1", "kimi-k3"]
                )

                # Auto-detect tool calling support
                # vLLM tool support depends on --enable-auto-tool-choice flag
                # (can't detect from API), so use model family heuristics
                supports_tools = any(
                    x in model_lower
                    for x in ["qwen3", "qwen4", "qwen2.5", "gpt-oss", "llama3", "llama4", "gemma", "kimi-k3"]
                )

                # Try to extract parameter count
                param_count = None
                for size in ["70b", "34b", "13b", "7b", "3b", "1b"]:
                    if size in model_id.lower():
                        param_count = size.upper()
                        break

                # max_model_len is a vLLM extension to the OpenAI /v1/models response
                context_length = whole_number(
                    model_data.get("max_model_len"), 1, MAX_COLUMN_INT
                )

                models.append(
                    ModelInfo(
                        name=model_id,
                        parameter_count=param_count,
                        context_length=context_length,
                        supports_multimodal=supports_multimodal,
                        supports_thinking=supports_thinking,
                        supports_tools=supports_tools,
                        supports_structured_output=True,
                        is_loaded=True,  # vLLM models are always loaded
                    )
                )

        except ServerRefused:
            raise  # not the same as a server without models
        except Exception as e:
            logger.warning("vllm_get_models_failed", url=self.base_url, error=error_text(e))

        return models

    async def _get_prometheus_metrics(self, client: httpx.AsyncClient) -> Optional[dict]:
        """
        Parse Prometheus metrics from /metrics endpoint.

        Returns parsed metrics dict or None if unavailable.
        """
        try:
            response = await self._get(client, "/metrics")
            if response.status_code != 200:
                return None

            metrics = {}

            # Parse key metrics from Prometheus format
            for line in response.text().split("\n"):
                line = line.strip()
                if line.startswith("#") or not line:
                    continue

                # Parse metric line: metric_name{labels} value
                try:
                    if " " in line:
                        metric_part, value = line.rsplit(" ", 1)
                        metric_name = metric_part.split("{")[0]

                        # Extract relevant metrics
                        if metric_name == "vllm:num_requests_running":
                            metrics["active_requests"] = whole_number(float(value), 0, MAX_COLUMN_INT) or 0
                        elif metric_name == "vllm:num_requests_waiting":
                            metrics["queued_requests"] = whole_number(float(value), 0, MAX_COLUMN_INT) or 0
                        elif metric_name == "vllm:gpu_cache_usage_perc":
                            metrics["gpu_utilization"] = number(float(value) * 100, 0, 100)
                        # Add more metrics as needed

                except (ValueError, IndexError):
                    continue

            return metrics if metrics else None

        except Exception:
            return None
