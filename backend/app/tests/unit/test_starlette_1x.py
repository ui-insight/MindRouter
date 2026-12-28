"""What the move to Starlette 1.x (2.9.132) depends on."""

import ast
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, Form

APP = Path(__file__).resolve().parents[2]


def test_every_template_response_passes_the_request_first():
    """Starlette 1.0 removed TemplateResponse(name, context): called that way,
    every dashboard page is a 500."""
    calls, wrong = 0, []
    for path in sorted(APP.rglob("*.py")):
        if "tests" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "TemplateResponse":
                calls += 1
                first = node.args[0] if node.args else None
                if not (isinstance(first, ast.Name) and first.id == "request"):
                    wrong.append(f"{path.relative_to(APP)}:{node.lineno}")
    assert calls > 50, "the scan no longer finds the app's TemplateResponse calls"
    assert not wrong, f"TemplateResponse needs the request as its first argument: {wrong}"


@pytest.mark.parametrize(
    "body, status",
    [
        (b"username=" + b"a" * 900_000, 200),  # far above our longest blog post
        (b"username=a" + b"".join(b"&f%d=v" % i for i in range(1500)), 400),
    ],
    ids=["large field accepted", "too many fields refused"],
)
async def test_urlencoded_forms_are_bounded(body, status):
    """CVE-2026-54283: before 1.3.1 the form limits did not apply to
    url-encoded forms."""
    app = FastAPI()

    @app.post("/login")
    async def login(username: str = Form(...)):
        return {"n": len(username)}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        reply = await client.post(
            "/login", content=body, headers={"content-type": "application/x-www-form-urlencoded"}
        )
    assert reply.status_code == status
