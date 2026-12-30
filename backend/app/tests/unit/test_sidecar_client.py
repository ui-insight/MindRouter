############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_sidecar_client.py: Unit tests for GPU sidecar client
#
############################################################

"""Unit tests for SidecarClient.

A sidecar runs on another machine, so most of these check what the client does
with an answer that is wrong, huge or endless.
"""

import asyncio
import gzip
import json
import time
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from backend.app.core.telemetry.adapters import sidecar_client as sidecar_client_mod
from backend.app.db.models import GPUDevice, Node

SidecarClient = sidecar_client_mod.SidecarClient
SidecarResponse = sidecar_client_mod.SidecarResponse
GPUDeviceSnapshot = sidecar_client_mod.GPUDeviceSnapshot


# ---- Sample sidecar response data ----
SAMPLE_GPU_RESPONSE = {
    "hostname": "gpu-node-01",
    "timestamp": "2026-02-09T20:30:00Z",
    "driver_version": "550.54.15",
    "cuda_version": "12.4",
    "gpu_count": 2,
    "gpus": [
        {
            "index": 0,
            "name": "NVIDIA A100-SXM4-80GB",
            "uuid": "GPU-abc123",
            "pci_bus_id": "00000000:3B:00.0",
            "compute_capability": "8.0",
            "memory_total_gb": 80.0,
            "memory_used_gb": 45.2,
            "memory_free_gb": 34.8,
            "utilization_gpu": 73.0,
            "utilization_memory": 56.5,
            "temperature_gpu": 62,
            "temperature_memory": 58,
            "power_draw_watts": 285.0,
            "power_limit_watts": 400.0,
            "fan_speed_percent": 45,
            "clock_sm_mhz": 1410,
            "clock_memory_mhz": 1593,
        },
        {
            "index": 1,
            "name": "NVIDIA A100-SXM4-80GB",
            "uuid": "GPU-def456",
            "pci_bus_id": "00000000:86:00.0",
            "compute_capability": "8.0",
            "memory_total_gb": 80.0,
            "memory_used_gb": 12.0,
            "memory_free_gb": 68.0,
            "utilization_gpu": 15.0,
            "utilization_memory": 10.0,
            "temperature_gpu": 48,
            "temperature_memory": 44,
            "power_draw_watts": 120.0,
            "power_limit_watts": 400.0,
            "fan_speed_percent": 30,
            "clock_sm_mhz": 1200,
            "clock_memory_mhz": 1593,
        },
    ],
}


class TestSidecarClientInit:
    """Test SidecarClient initialization."""

    def test_strips_trailing_slash(self):
        client = SidecarClient("http://gpu-node:8007/")
        assert client.base_url == "http://gpu-node:8007"

    def test_sets_timeout(self):
        client = SidecarClient("http://gpu-node:8007", timeout=10.0)
        assert client.timeout == 10.0

    def test_default_timeout(self):
        client = SidecarClient("http://gpu-node:8007")
        assert client.timeout == 5.0

    def test_stores_sidecar_key(self):
        client = SidecarClient("http://gpu-node:8007", sidecar_key="secret123")
        assert client.sidecar_key == "secret123"

    def test_default_sidecar_key_is_none(self):
        client = SidecarClient("http://gpu-node:8007")
        assert client.sidecar_key is None


class TestParseResponse:
    """Test _parse_response method."""

    def test_parses_full_response(self):
        client = SidecarClient("http://gpu-node:8007")
        result = client._parse_response(SAMPLE_GPU_RESPONSE)

        assert isinstance(result, SidecarResponse)
        assert result.hostname == "gpu-node-01"
        assert result.driver_version == "550.54.15"
        assert result.cuda_version == "12.4"
        assert result.gpu_count == 2
        assert len(result.gpus) == 2

    def test_parses_gpu_details(self):
        client = SidecarClient("http://gpu-node:8007")
        result = client._parse_response(SAMPLE_GPU_RESPONSE)

        gpu0 = result.gpus[0]
        assert isinstance(gpu0, GPUDeviceSnapshot)
        assert gpu0.index == 0
        assert gpu0.name == "NVIDIA A100-SXM4-80GB"
        assert gpu0.uuid == "GPU-abc123"
        assert gpu0.compute_capability == "8.0"
        assert gpu0.memory_total_gb == 80.0
        assert gpu0.memory_used_gb == 45.2
        assert gpu0.utilization_gpu == 73.0
        assert gpu0.temperature_gpu == 62
        assert gpu0.power_draw_watts == 285.0
        assert gpu0.clock_sm_mhz == 1410

    def test_parses_second_gpu(self):
        client = SidecarClient("http://gpu-node:8007")
        result = client._parse_response(SAMPLE_GPU_RESPONSE)

        gpu1 = result.gpus[1]
        assert gpu1.index == 1
        assert gpu1.uuid == "GPU-def456"
        assert gpu1.utilization_gpu == 15.0
        assert gpu1.memory_used_gb == 12.0

    def test_handles_empty_gpus(self):
        client = SidecarClient("http://gpu-node:8007")
        result = client._parse_response({"hostname": "node", "gpu_count": 0, "gpus": []})

        assert result.gpu_count == 0
        assert result.gpus == []

    def test_handles_missing_fields(self):
        client = SidecarClient("http://gpu-node:8007")
        data = {
            "hostname": "node",
            "gpus": [{"index": 0, "name": "Test GPU"}],
        }
        result = client._parse_response(data)

        assert result.gpu_count == 0
        assert result.driver_version is None
        assert result.cuda_version is None
        assert len(result.gpus) == 1
        assert result.gpus[0].uuid is None
        assert result.gpus[0].memory_total_gb is None


class TestSidecarKeyHeader:
    """Test that X-Sidecar-Key header is sent when a key is configured."""

    @pytest.mark.asyncio
    async def test_get_client_includes_key_header(self):
        client = SidecarClient("http://gpu-node:8007", sidecar_key="my-secret")
        http_client = await client._get_client()
        assert http_client.headers.get("X-Sidecar-Key") == "my-secret"  # type: ignore[union-attr]
        await client.close()

    @pytest.mark.asyncio
    async def test_get_client_no_key_header_when_none(self):
        client = SidecarClient("http://gpu-node:8007")
        http_client = await client._get_client()
        assert "X-Sidecar-Key" not in http_client.headers  # type: ignore[union-attr]
        await client.close()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    """The local server is reached directly, also where a proxy is set."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")


async def _ask(raw: bytes, *, pause=None, timeout=5.0, key=None, attempts=1):
    """Ask a real local server that sends `raw`, byte for byte.

    With `pause`, the last 1000 bytes come one by one, `pause` seconds apart.
    Returns the result, the requests the server saw and the bytes it sent.
    """
    seen, sent = [], 0

    async def handle(reader, writer):
        nonlocal sent
        try:
            seen.append(await reader.readuntil(b"\r\n\r\n"))
            head, slow = (raw[:-1000], raw[-1000:]) if pause else (raw, b"")
            for i in range(0, len(head), 65536):
                writer.write(head[i : i + 65536])
                await writer.drain()
                sent += len(head[i : i + 65536])
            for i in range(len(slow)):
                writer.write(slow[i : i + 1])
                await writer.drain()
                await asyncio.sleep(pause)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = SidecarClient(f"http://127.0.0.1:{port}", timeout=timeout, sidecar_key=key)
    try:
        return await client.get_gpu_info(attempts=attempts), seen, sent
    finally:
        await client.close()
        server.close()


def _http(body: bytes, status="200 OK", headers=()):
    lines = [f"HTTP/1.1 {status}", f"Content-Length: {len(body)}", *headers]
    return "\r\n".join(lines).encode() + b"\r\n\r\n" + body


def _one_gpu(**fields):
    return SidecarClient("http://gpu-node:8007")._parse_response(
        {"gpu_count": 1, "gpus": [{"index": 0, **fields}]}
    ).gpus[0]


async def test_cookies_are_not_kept():
    """The client can live for months; a node could fill the memory with them."""
    client = SidecarClient("http://gpu-node:8007")
    http_client = await client._get_client()
    http_client.cookies.extract_cookies(httpx.Response(
        200, headers=[("Set-Cookie", "a=1"), ("Set-Cookie", "b=2; Path=/other")],
        request=httpx.Request("GET", "http://gpu-node:8007/gpu-info"),
    ))
    assert list(http_client.cookies.jar) == []
    await client.close()


class TestGetGpuInfo:
    """get_gpu_info against a real HTTP server."""

    async def test_successful_fetch(self):
        result, seen, _ = await _ask(_http(json.dumps(SAMPLE_GPU_RESPONSE).encode()), key="my-secret")

        assert isinstance(result, SidecarResponse)
        assert result.gpu_count == 2
        assert [g.uuid for g in result.gpus] == ["GPU-abc123", "GPU-def456"]
        assert len(seen) == 1
        request = seen[0].lower()
        assert request.startswith(b"get /gpu-info ")
        assert b"x-sidecar-key: my-secret" in request
        assert b"accept-encoding: identity" in request

    @pytest.mark.parametrize("raw", [
        _http(b'{"error": "NVML not initialized"}', "503 Service Unavailable"),
        _http(b"", "302 Found", ["Location: http://127.0.0.1:1/elsewhere"]),
        _http(b"<html>not JSON</html>"),
        _http(b"[" * 200_000),  # nested deeper than the parser goes
        _http(b"[1, 2]"),
        _http(b'{"gpus": "all of them"}'),
        _http(gzip.compress(json.dumps(SAMPLE_GPU_RESPONSE).encode()), headers=["Content-Encoding: gzip"]),
    ], ids=["503", "redirect", "html", "nested", "list", "gpus-text", "compressed"])
    async def test_an_unusable_answer_is_not_asked_for_again(self, raw):
        result, seen, _ = await _ask(raw, attempts=2)
        assert result is None
        assert len(seen) == 1

    @pytest.mark.parametrize("status", ["200 OK", "500 Internal Server Error"])
    async def test_a_huge_answer_is_not_read_to_its_end(self, status):
        size = 64 * 1024 * 1024
        result, seen, sent = await _ask(_http(b" " * size, status), attempts=2)
        assert result is None
        assert len(seen) == 1
        # The limit, and what the sockets of both sides hold.
        assert sent < size / 4

    async def test_the_largest_allowed_answer_is_read(self):
        body = json.dumps(SAMPLE_GPU_RESPONSE).encode()
        limit = sidecar_client_mod.MAX_ANSWER_BYTES
        result, _, _ = await _ask(_http(body.ljust(limit)))
        assert result is not None
        result, _, _ = await _ask(_http(body.ljust(limit + 1)))
        assert result is None

    async def test_an_answer_that_trickles_in_ends_at_the_timeout(self):
        body = json.dumps(SAMPLE_GPU_RESPONSE).encode().ljust(2000)
        started = time.monotonic()
        result, seen, _ = await _ask(_http(body), pause=0.05, timeout=0.3)
        assert result is None
        assert len(seen) == 1
        assert time.monotonic() - started < 3  # all of it would take 50 s

    @pytest.mark.parametrize("error", [httpx.TimeoutException("timeout"), httpx.ConnectError("refused")])
    async def test_a_transport_failure_returns_none(self, error):
        def fail(request):
            raise error

        client = SidecarClient("http://gpu-node:8007")
        client._client = httpx.AsyncClient(
            base_url=client.base_url, transport=httpx.MockTransport(fail)
        )
        assert await client.get_gpu_info(attempts=1) is None
        await client.close()

    async def test_the_log_gets_a_short_text_without_control_characters(self, monkeypatch):
        logger = MagicMock()
        monkeypatch.setattr(sidecar_client_mod, "logger", logger)
        body = b"\x1b[2Jcleared\r\nnext line " + b"x" * 5000
        await _ask(_http(body, "500 Internal Server Error"))
        logged = logger.warning.call_args.kwargs["body"]
        assert logged.startswith("[2Jcleared next line xxx")
        assert len(logged) == 200


class TestUntrustedValues:
    """A wrong value becomes None and leaves the rest of the answer alone."""

    @pytest.mark.parametrize("value", [
        float("nan"), float("inf"), -1, 101, 10**400, True, "73", [73], {"a": 1}, None,
    ], ids=str)
    def test_utilization_that_is_no_percentage(self, value):
        gpu = _one_gpu(utilization_gpu=value, temperature_gpu=62)
        assert gpu.utilization_gpu is None
        assert gpu.temperature_gpu == 62

    @pytest.mark.parametrize("fields, good, bad", [
        (("utilization_gpu", "utilization_memory"), (0, 100), (-0.1, 100.1)),
        (("memory_total_gb", "memory_used_gb", "memory_free_gb"), (0, 1536.5), (-1, 1e12)),
        (("temperature_gpu", "temperature_memory"), (-20, 110), (-1000, 5000)),
        (("power_draw_watts", "power_limit_watts"), (0, 2000.5), (-5, 1e9)),
        (("fan_speed_percent",), (0, 105), (-1, 1e6)),
        (("clock_sm_mhz", "clock_memory_mhz"), (0, 3000), (-1, 2**31)),
    ])
    def test_ranges(self, fields, good, bad):
        for field in fields:
            for value in good:
                assert getattr(_one_gpu(**{field: value}), field) == value
            for value in bad:
                assert getattr(_one_gpu(**{field: value}), field) is None, field

    def test_text_fits_its_column_and_has_no_hidden_characters(self):
        gpu = _one_gpu(name="A\x00B\x1b[31m\u202eC\ud800" + "x" * 1000, uuid=17, compute_capability="9" * 99)
        assert gpu.name == "AB[31mC" + "x" * 193
        assert gpu.uuid is None
        assert gpu.compute_capability == "9" * 10
        gpu.name.encode()  # can be stored

        result = SidecarClient("http://gpu-node:8007")._parse_response({
            "driver_version": "d" * 999, "cuda_version": "c" * 999, "sidecar_version": "s" * 999,
            "gpus": [{"name": "n" * 999, "uuid": "u" * 999, "pci_bus_id": "p" * 999, "compute_capability": "c" * 999}],
        })
        for table, source, columns in (
            (Node, result, ("driver_version", "cuda_version", "sidecar_version")),
            (GPUDevice, result.gpus[0], ("name", "uuid", "pci_bus_id", "compute_capability")),
        ):
            for column in columns:
                assert len(getattr(source, column)) == table.__table__.c[column].type.length, column

    def test_each_gpu_needs_its_own_index_in_range(self):
        entries = [{"index": i} for i in range(3000)]
        entries += [{"index": 0}, {"index": -1}, {"index": 1.0}, {"index": "2"}, {"index": True}, "GPU 3", None]
        result = SidecarClient("http://gpu-node:8007")._parse_response({"gpu_count": 3000, "gpus": entries})
        assert [g.index for g in result.gpus] == list(range(64))
        assert result.gpu_count == 0  # unknown; the pages then count the GPUs

    def test_server_power(self):
        def power(value):
            return SidecarClient("http://gpu-node:8007")._parse_response(
                {"gpus": [], "server_power": value}
            ).server_power

        assert power({"instantaneous_watts": 850, "average_watts": -3}).instantaneous_watts == 850
        assert power({"instantaneous_watts": 850, "average_watts": -3}).average_watts is None
        assert power({"error": "ipmitool\nfailed" * 100}).error == ("ipmitool failed" * 100)[:200]
        assert power(None) is power({}) is power("850 W") is power([850]) is None


class TestClose:
    """Test client cleanup."""

    @pytest.mark.asyncio
    async def test_close_client(self):
        client = SidecarClient("http://gpu-node:8007")

        mock_http_client = AsyncMock()
        mock_http_client.is_closed = False
        client._client = mock_http_client

        await client.close()
        mock_http_client.aclose.assert_called_once()

    @pytest.mark.asyncio
    async def test_close_when_already_closed(self):
        client = SidecarClient("http://gpu-node:8007")

        mock_http_client = AsyncMock()
        mock_http_client.is_closed = True
        client._client = mock_http_client

        await client.close()
        mock_http_client.aclose.assert_not_called()

    @pytest.mark.asyncio
    async def test_close_when_no_client(self):
        client = SidecarClient("http://gpu-node:8007")
        await client.close()  # Should not raise
