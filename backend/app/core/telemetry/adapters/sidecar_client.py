############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# sidecar_client.py: Client for GPU sidecar agent
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Client for the GPU sidecar agent running on inference nodes."""

import asyncio
from typing import Any, Optional

import httpx

from backend.app.core.server_answers import (
    MAX_LOGGED_CHARS,
    BadAnswer,
    error_text,
    fetch,
    number,
    server_client,
    text,
    whole_number,
)
from backend.app.core.telemetry.models import (
    GPUDeviceSnapshot,
    ServerPowerSnapshot,
    SidecarResponse,
)
from backend.app.logging_config import get_logger

logger = get_logger(__name__)

MAX_ANSWER_BYTES = 1024 * 1024  # of body; a server with 8 GPUs sends about 6 KB
MAX_GPUS = 64  # per node; also the highest index + 1, so it bounds the rows


class SidecarClient:
    """
    HTTP client for the GPU metrics sidecar agent.

    Each inference node can optionally run a sidecar agent that
    exposes per-GPU hardware metrics via GET /gpu-info. This client
    fetches, checks and parses those metrics for storage in MindRouter.
    """

    def __init__(self, sidecar_url: str, timeout: float = 5.0, sidecar_key: Optional[str] = None):
        self.base_url = sidecar_url.rstrip("/")
        self.timeout = timeout
        self.sidecar_key = sidecar_key
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = server_client(
                {"X-Sidecar-Key": self.sidecar_key} if self.sidecar_key else None,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def get_gpu_info(self, attempts: int = 2) -> Optional[SidecarResponse]:
        """
        Fetch GPU info from the sidecar agent.

        Retries transport failures once by default. A single dropped packet or
        momentary DNS hiccup was enough to count against a node, and this poll
        runs every 30s, so one retry costs at most `timeout` seconds on the
        slowest path and removes the cheapest class of false failure.

        `timeout` covers the whole answer. httpx's own timeout starts again
        with every byte, so a sidecar that sends one now and then would never
        reach it.

        An answer that cannot be used (a non-200, too large, not the expected
        JSON) is NOT retried: the sidecar answered, so the problem is the
        sidecar's, and asking again just doubles the load on a struggling
        agent.

        Returns:
            SidecarResponse with per-GPU details, or None if unavailable
        """
        for attempt in range(max(1, attempts)):
            if attempt:
                await asyncio.sleep(0.5 * attempt)
            try:
                client = await self._get_client()
                answer = await fetch(
                    client, "GET", "/gpu-info", timeout=self.timeout, max_bytes=MAX_ANSWER_BYTES
                )

                if answer.status_code != 200:
                    logger.warning(
                        "sidecar_bad_status",
                        url=self.base_url,
                        status=answer.status_code,
                        body=text(answer.text()[: 4 * MAX_LOGGED_CHARS], MAX_LOGGED_CHARS),
                    )
                    return None

                return self._parse_response(answer.json_object())

            except BadAnswer as e:
                logger.warning(
                    "sidecar_bad_answer", url=self.base_url, error=str(e)
                )
                return None
            except (httpx.TimeoutException, TimeoutError):
                logger.warning(
                    "sidecar_timeout", url=self.base_url, attempt=attempt + 1
                )
            except Exception as e:
                logger.warning(
                    "sidecar_error",
                    url=self.base_url,
                    error=error_text(e),
                    attempt=attempt + 1,
                )
        return None

    def _parse_response(self, data: dict) -> SidecarResponse:
        """Check a raw sidecar answer and turn it into a SidecarResponse.

        A single wrong value becomes None, as if the GPU did not report it.
        Raises BadAnswer when the answer as a whole has the wrong form.
        """
        raw_gpus = data.get("gpus") or []
        if not isinstance(raw_gpus, list):
            raise BadAnswer("gpus is not a list")

        gpus: dict[int, GPUDeviceSnapshot] = {}
        skipped = 0
        for raw in raw_gpus:
            index = _index(raw)
            if index is None or index in gpus:
                skipped += 1
                continue
            gpus[index] = _gpu(index, raw)
        if skipped:
            logger.warning(
                "sidecar_gpus_skipped",
                url=self.base_url,
                skipped=skipped,
                kept=len(gpus),
                detail=f"each GPU needs its own index from 0 to {MAX_GPUS - 1}",
            )

        return SidecarResponse(
            hostname=text(data.get("hostname"), 255),
            driver_version=text(data.get("driver_version"), 50),
            cuda_version=text(data.get("cuda_version"), 20),
            gpu_count=whole_number(data.get("gpu_count"), 0, MAX_GPUS) or 0,
            gpus=list(gpus.values()),
            sidecar_version=text(data.get("sidecar_version"), 50),
            server_power=_server_power(data.get("server_power")),
        )


def _index(raw: Any) -> Optional[int]:
    """The index of a GPU entry. An agent that leaves it out has one GPU."""
    index = raw.get("index", 0) if isinstance(raw, dict) else None
    if isinstance(index, bool) or not isinstance(index, int):
        return None
    return index if 0 <= index < MAX_GPUS else None


def _gpu(index: int, raw: dict) -> GPUDeviceSnapshot:
    """One checked GPU entry. The limits are far above real hardware; they only
    keep out what cannot be a measurement."""
    return GPUDeviceSnapshot(
        index=index,
        name=text(raw.get("name"), 200),
        uuid=text(raw.get("uuid"), 100),
        pci_bus_id=text(raw.get("pci_bus_id"), 50),
        compute_capability=text(raw.get("compute_capability"), 10),
        memory_total_gb=number(raw.get("memory_total_gb"), 0, 100_000),
        memory_used_gb=number(raw.get("memory_used_gb"), 0, 100_000),
        memory_free_gb=number(raw.get("memory_free_gb"), 0, 100_000),
        utilization_gpu=number(raw.get("utilization_gpu"), 0, 100),
        utilization_memory=number(raw.get("utilization_memory"), 0, 100),
        temperature_gpu=number(raw.get("temperature_gpu"), -100, 300),
        temperature_memory=number(raw.get("temperature_memory"), -100, 300),
        power_draw_watts=number(raw.get("power_draw_watts"), 0, 100_000),
        power_limit_watts=number(raw.get("power_limit_watts"), 0, 100_000),
        # NVIDIA documents that this one can exceed 100 %.
        fan_speed_percent=number(raw.get("fan_speed_percent"), 0, 1_000),
        clock_sm_mhz=whole_number(raw.get("clock_sm_mhz"), 0, 100_000),
        clock_memory_mhz=whole_number(raw.get("clock_memory_mhz"), 0, 100_000),
    )


def _server_power(raw: Any) -> Optional[ServerPowerSnapshot]:
    """The server's own power reading (IPMI DCMI), if the sidecar sent one."""
    if not isinstance(raw, dict) or not raw:
        return None
    if raw.get("error"):
        return ServerPowerSnapshot(error=text(str(raw["error"]), MAX_LOGGED_CHARS))
    return ServerPowerSnapshot(
        instantaneous_watts=whole_number(raw.get("instantaneous_watts"), 0, 1_000_000),
        minimum_watts=whole_number(raw.get("minimum_watts"), 0, 1_000_000),
        maximum_watts=whole_number(raw.get("maximum_watts"), 0, 1_000_000),
        average_watts=whole_number(raw.get("average_watts"), 0, 1_000_000),
    )
