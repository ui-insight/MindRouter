"""Ollama architecture fields must reach the registry as plain ints.

Some architectures report a value per layer (``attention.head_count`` as a
list). Passed through as is, the list failed the INSERT into ``models``
(MariaDB error 1241) and rolled back discovery for the whole backend.
"""

import json

import httpx
import pytest

from backend.app.core.telemetry.adapters.ollama import OllamaAdapter


@pytest.mark.parametrize(
    "value, expected",
    [
        (32, 32),
        ([24, 24, 24], 24),
        ([0, 16, 0, 32], 32),  # layers without attention report 0
        ([], None),
        ([None, "x"], None),
        (None, None),
        ("32", None),
        (True, None),
    ],
)
def test_as_int(value, expected):
    assert OllamaAdapter._as_int(value) == expected


def test_every_arch_field_accepts_a_per_layer_list():
    fields = OllamaAdapter._extract_arch_fields(
        {
            "general.architecture": "a",
            "a.context_length": [4096, 8192],
            "a.embedding_length": [2304, 2304],
            "a.attention.head_count": [24, 24],
            "a.block_count": 24,
            "a.feed_forward_length": [1152, 0],
        }
    )
    assert fields == {
        "context_length": 8192,
        "embedding_length": 2304,
        "head_count": 24,
        "layer_count": 24,
        "feed_forward_length": 1152,
    }


async def test_discovery_with_a_per_layer_model_and_a_plain_one():
    head_counts = {"per-layer:26b": [24] * 24, "plain:8b": 32}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": n, "details": {}} for n in head_counts]}
            )
        if request.url.path == "/api/show":
            name = json.loads(request.content)["name"]
            return httpx.Response(
                200,
                json={
                    "capabilities": ["completion"],
                    "details": {"format": "gguf"},
                    "model_info": {
                        "general.architecture": "a",
                        "a.context_length": 1048576,
                        "a.attention.head_count": head_counts[name],
                    },
                },
            )
        return httpx.Response(404)

    adapter = OllamaAdapter("http://ollama.test")
    async with httpx.AsyncClient(
        base_url="http://ollama.test", transport=httpx.MockTransport(handler)
    ) as client:
        models = {m.name: m for m in await adapter._get_models(client)}

    assert models["per-layer:26b"].head_count == 24
    assert models["per-layer:26b"].model_max_context == 1048576
    assert models["plain:8b"].head_count == 32
