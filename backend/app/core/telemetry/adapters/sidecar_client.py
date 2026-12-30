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
import json
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any, Optional

import httpx

from backend.app.core.telemetry.models import (
    GPUDeviceSnapshot,
    ServerPowerSnapshot,
    SidecarResponse,
)
from backend.app.logging_config import get_logger

logger = get_logger(__name__)

# A sidecar runs on another machine, so its answer is untrusted input: one
# broken or taken-over node must not fill the gateway's memory, hold up the
# poll of the others without end, or put impossible values into the database.
MAX_ANSWER_BYTES = 1024 * 1024  # of body; a server with 8 GPUs sends about 6 KB
MAX_GPUS = 64  # per node; also the highest index + 1, so it bounds the rows
MAX_LOGGED_CHARS = 200


class BadSidecarAnswer(Exception):
    """The sidecar answered, but not with something MindRouter can use."""


def _text(value: Any, max_length: int) -> Optional[str]:
    """A string without control and invisible characters, cut to the length of
    its column. It can still contain HTML: pages must escape it."""
    if not isinstance(value, str):
        return None
    cleaned = "".join(c for c in value if c.isprintable()).strip()
    return cleaned[:max_length] or None


def _number(value: Any, low: float, high: float) -> Optional[float]:
    """A number between low and high, or None: a missing value is shown as
    missing, a wrong one would count in averages and in routing."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if low <= value <= high else None  # also refuses NaN


def _whole_number(value: Any, low: int, high: int) -> Optional[int]:
    number = _number(value, low, high)
    return None if number is None else round(number)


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
            # Not compressed, so the size limit counts what is really read.
            headers = {"Accept-Encoding": "identity"}
            if self.sidecar_key:
                headers["X-Sidecar-Key"] = self.sidecar_key
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
                headers=headers,
                # Takes no cookies: they would pile up as long as the client lives.
                cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def _fetch(self, path: str) -> tuple[int, bytes]:
        """GET a path: the status and at most MAX_ANSWER_BYTES of body."""
        client = await self._get_client()
        async with client.stream("GET", path) as response:
            encoding = response.headers.get("Content-Encoding", "identity")
            if encoding.lower() != "identity":
                raise BadSidecarAnswer("compressed, although not asked for")
            body = bytearray()
            async for chunk in response.aiter_raw():
                body += chunk
                if len(body) > MAX_ANSWER_BYTES:
                    raise BadSidecarAnswer(f"larger than {MAX_ANSWER_BYTES} bytes")
            return response.status_code, bytes(body)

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
                async with asyncio.timeout(self.timeout):
                    status, body = await self._fetch("/gpu-info")

                if status != 200:
                    logger.warning(
                        "sidecar_bad_status",
                        url=self.base_url,
                        status=status,
                        body=_text(
                            body[: 4 * MAX_LOGGED_CHARS].decode("utf-8", "replace"),
                            MAX_LOGGED_CHARS,
                        ),
                    )
                    return None

                try:
                    data = json.loads(body)
                except (ValueError, RecursionError) as e:
                    raise BadSidecarAnswer("not JSON") from e
                return self._parse_response(data)

            except BadSidecarAnswer as e:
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
                    # A protocol error can quote what the server sent.
                    error=_text(str(e), MAX_LOGGED_CHARS),
                    attempt=attempt + 1,
                )
        return None

    def _parse_response(self, data: Any) -> SidecarResponse:
        """Check a raw sidecar answer and turn it into a SidecarResponse.

        A single wrong value becomes None, as if the GPU did not report it.
        Raises BadSidecarAnswer when the answer as a whole has the wrong form.
        """
        if not isinstance(data, dict):
            raise BadSidecarAnswer("not a JSON object")
        raw_gpus = data.get("gpus") or []
        if not isinstance(raw_gpus, list):
            raise BadSidecarAnswer("gpus is not a list")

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
            hostname=_text(data.get("hostname"), 255),
            driver_version=_text(data.get("driver_version"), 50),
            cuda_version=_text(data.get("cuda_version"), 20),
            gpu_count=_whole_number(data.get("gpu_count"), 0, MAX_GPUS) or 0,
            gpus=list(gpus.values()),
            sidecar_version=_text(data.get("sidecar_version"), 50),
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
        name=_text(raw.get("name"), 200),
        uuid=_text(raw.get("uuid"), 100),
        pci_bus_id=_text(raw.get("pci_bus_id"), 50),
        compute_capability=_text(raw.get("compute_capability"), 10),
        memory_total_gb=_number(raw.get("memory_total_gb"), 0, 100_000),
        memory_used_gb=_number(raw.get("memory_used_gb"), 0, 100_000),
        memory_free_gb=_number(raw.get("memory_free_gb"), 0, 100_000),
        utilization_gpu=_number(raw.get("utilization_gpu"), 0, 100),
        utilization_memory=_number(raw.get("utilization_memory"), 0, 100),
        temperature_gpu=_number(raw.get("temperature_gpu"), -100, 300),
        temperature_memory=_number(raw.get("temperature_memory"), -100, 300),
        power_draw_watts=_number(raw.get("power_draw_watts"), 0, 100_000),
        power_limit_watts=_number(raw.get("power_limit_watts"), 0, 100_000),
        # NVIDIA documents that this one can exceed 100 %.
        fan_speed_percent=_number(raw.get("fan_speed_percent"), 0, 1_000),
        clock_sm_mhz=_whole_number(raw.get("clock_sm_mhz"), 0, 100_000),
        clock_memory_mhz=_whole_number(raw.get("clock_memory_mhz"), 0, 100_000),
    )


def _server_power(raw: Any) -> Optional[ServerPowerSnapshot]:
    """The server's own power reading (IPMI DCMI), if the sidecar sent one."""
    if not isinstance(raw, dict) or not raw:
        return None
    if raw.get("error"):
        return ServerPowerSnapshot(error=_text(str(raw["error"]), MAX_LOGGED_CHARS))
    return ServerPowerSnapshot(
        instantaneous_watts=_whole_number(raw.get("instantaneous_watts"), 0, 1_000_000),
        minimum_watts=_whole_number(raw.get("minimum_watts"), 0, 1_000_000),
        maximum_watts=_whole_number(raw.get("maximum_watts"), 0, 1_000_000),
        average_watts=_whole_number(raw.get("average_watts"), 0, 1_000_000),
    )
