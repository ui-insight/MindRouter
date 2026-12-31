############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_dlp_gate_coverage.py: every address that takes a prompt
#     blocks and redacts it, before anything is sent
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Requests over HTTP to the real addresses, with the real gate and the real
pattern scanner. Only the database rows, the quota and the model server are
faked: ``world.sent`` is what would have gone to a model server."""

import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sqlalchemy import BigInteger, Integer, MetaData, Text, select
from sqlalchemy.dialects.mysql import MEDIUMTEXT

pytest.importorskip("aiosqlite")

SSN = "123-45-6789"
SAY = f"My number is {SSN}, thanks."
CATEGORY = "social security number"
CHAT = {"messages": [{"role": "user", "content": SAY}]}
EARLIER = {"messages": [{"role": "user", "content": SAY}, {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "and now?"}]}
PARTS = {"messages": [{"role": "user", "content": [{"type": "text", "text": SAY}]}]}

ADDRESSES = [
    ("/v1/chat/completions", CHAT), ("/v1/chat/completions", EARLIER), ("/v1/chat/completions", PARTS),
    ("/v1/completions", {"prompt": SAY}),
    ("/v1/responses", {"input": SAY}),
    ("/v1/messages", {"max_tokens": 9, **CHAT}), ("/anthropic/v1/messages", {"max_tokens": 9, **PARTS}),
    ("/v1/messages", {"max_tokens": 9, "system": SAY, "messages": [{"role": "user", "content": "hi"}]}),
    ("/api/chat", CHAT), ("/api/generate", {"prompt": SAY}),
    ("/api/generate", {"prompt": "hi", "system": SAY}),
]
EMBEDDINGS = [
    ("/v1/embeddings", {"input": SAY}), ("/v1/embeddings", {"input": ["fine", SAY]}),
    ("/api/embeddings", {"prompt": SAY}), ("/api/embeddings", {"input": ["fine", SAY]}),
    ("/api/embed", {"input": SAY}), ("/api/embed", {"input": ["fine", SAY]}),
]
ALL = [(path, body, stream) for path, body in ADDRESSES for stream in (False, True)]
ALL += [(path, body, None) for path, body in EMBEDDINGS]


@pytest.fixture
async def world(monkeypatch, tmp_path):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from backend.app.api import anthropic_api, ollama_api, responses_api, v1_openai
    from backend.app.api.auth import authenticate_request
    from backend.app.dashboard import chat
    from backend.app.db import chat_crud, crud
    from backend.app.db.models import Base, ChatConversation
    from backend.app.db.session import get_async_db
    from backend.app.services import dlp_enforcement, dlp_worker, inference
    from backend.app.settings import get_settings

    monkeypatch.setattr(get_settings(), "secret_key", "k3" * 24)  # importing main starts the app
    from backend.app.main import app

    # SQLite numbers only INTEGER keys by itself, and has no MEDIUMTEXT.
    tables = MetaData()
    for name in ("groups", "users", "chat_conversations", "chat_messages", "chat_attachments"):
        for column in Base.metadata.tables[name].to_metadata(tables).columns:
            if column.primary_key and isinstance(column.type, BigInteger):
                column.type = Integer()
            elif isinstance(column.type, MEDIUMTEXT):
                column.type = Text()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(tables.create_all)
    db = async_sessionmaker(engine, expire_on_commit=False)()
    db.add(ChatConversation(id=1, user_id=1, title="New Chat"))
    await db.commit()

    config = {"dlp.enabled": True, "dlp.severity_rules": {CATEGORY: "major"}}
    w = NS(config=config, sent=[], stored=[], failed=[], alerts=[], searches=[], db=db, answer="hello",
           files=tmp_path)

    async def get_config_json(_db, key, default=None):
        return config.get(key, default)

    async def create_request(**kw):
        w.stored.append(kw)
        return NS(id=len(w.stored), request_uuid=f"req-{len(w.stored)}", user_id=1, api_key_id=1)

    async def update_request_failed(_db, request_id, error_message, **_kw):
        w.failed.append((request_id, error_message))

    monkeypatch.setattr(crud, "get_config_json", get_config_json)
    monkeypatch.setattr(crud, "create_request", create_request)
    monkeypatch.setattr(crud, "update_request_failed", update_request_failed)
    monkeypatch.setattr(dlp_worker, "enqueue_for_dlp", AsyncMock(side_effect=lambda i: w.alerts.append((i, None))))
    monkeypatch.setattr(dlp_worker, "enqueue_text_for_dlp", AsyncMock(side_effect=lambda i, t: w.alerts.append((i, t))))

    registry = MagicMock()
    registry.resolve_alias.side_effect = lambda m: (m, None)
    registry.get_healthy_backends = AsyncMock(return_value=[])
    monkeypatch.setattr(inference, "get_registry", lambda: registry)
    monkeypatch.setattr(inference, "get_scheduler", MagicMock())

    async def proxy(self, request, job, user, proxy_fn, **_kw):
        w.sent.append(request.model_dump_json())
        if proxy_fn == "_proxy_embedding_request":
            return {"data": []}, NS(id=1)
        message = {"role": "assistant", "content": w.answer}
        if proxy_fn == "_proxy_ollama_chat":
            return {"message": message, "done": True}, NS(id=1)
        return {"id": "x", "model": "m", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}, NS(id=1)

    async def proxy_stream(self, request, job, user, proxy_fn):
        w.sent.append(request.model_dump_json())
        if proxy_fn == "_proxy_ollama_stream":
            yield {"message": {"content": w.answer}, "done": True}, NS(id=1)
        else:
            yield {"choices": [{"index": 0, "delta": {"content": w.answer}, "finish_reason": "stop"}]}, NS(id=1)

    service = inference.InferenceService
    monkeypatch.setattr(service, "_check_quota", AsyncMock())
    monkeypatch.setattr(service, "_proxy_with_retry", proxy)
    monkeypatch.setattr(service, "_proxy_stream_with_retry", proxy_stream)
    monkeypatch.setattr(service, "_complete_streaming_request", AsyncMock())
    monkeypatch.setattr(service, "_fail_request", AsyncMock())

    async def complete(self, db_request, backend_id, response, job, **_kw):
        plan = await self._response_inline_plan(response)
        if plan and plan.block:
            raise plan.block

    monkeypatch.setattr(service, "_complete_request", complete)

    user, key = NS(id=1, group=NS(is_admin=False)), NS(id=1, rpm_limit=None)
    monkeypatch.setattr(chat, "_get_chat_user", AsyncMock(return_value=(user, key)))
    monkeypatch.setattr(chat, "get_registry", lambda: registry)
    monkeypatch.setattr(chat, "_save_assistant_message", AsyncMock())
    monkeypatch.setattr(chat, "brave_web_search", AsyncMock(
        side_effect=lambda q, **_kw: w.searches.append(q) or [{"title": "T", "url": "u", "description": "found it"}]))
    paths = NS(chat_files_path=str(tmp_path))
    monkeypatch.setattr(chat_crud, "get_settings", lambda: paths)

    for module in (v1_openai, anthropic_api, ollama_api, responses_api):
        monkeypatch.setattr(module, "get_registry", lambda: registry)
        monkeypatch.setattr(module, "model_availability", AsyncMock(return_value=module.AVAILABLE))
    monkeypatch.setitem(app.dependency_overrides, authenticate_request, lambda: (user, key))
    monkeypatch.setitem(app.dependency_overrides, get_async_db, lambda: db)

    def policy(action, scope="prompt"):
        config.update({f"dlp.action.major.{action}": True, "dlp.block.scope": scope})
        dlp_enforcement.invalidate_gate_cache()

    async def post(path, body):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            return await client.post(path, json={"model": "m", **body})

    w.policy, w.post = policy, post
    dlp_enforcement.invalidate_gate_cache()
    yield w
    dlp_enforcement.invalidate_gate_cache()
    await db.close()
    await engine.dispose()


def _body(body, stream):
    return body if stream is None else {**body, "stream": stream}


@pytest.mark.parametrize("path,body,stream", ALL)
async def test_a_blocked_prompt_gets_a_422_and_is_not_sent(world, path, body, stream):
    world.policy("block")
    r = await world.post(path, _body(body, stream))
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert (error["code"], error["severity"], error["categories"]) == ("dlp_blocked", "major", [CATEGORY])
    assert "your prompt appears to contain" in error["message"] and SSN not in r.text
    assert world.sent == []
    assert world.stored[0]["modality"].value == ("embedding" if stream is None else "chat")
    assert len(world.stored) == 1 and world.failed == [(1, f"Blocked by DLP policy (major): {CATEGORY}")]
    # The alert worker gets the text itself where it is not stored.
    (_, text), = world.alerts
    assert (SSN in json.dumps(world.stored[0]["messages"] or "")) != (SSN in (text or ""))


@pytest.mark.parametrize("path,body,stream", ALL)
async def test_a_redacted_prompt_is_sent_without_the_value(world, path, body, stream):
    world.policy("redact")
    r = await world.post(path, _body(body, stream))
    assert r.status_code == 200, r.text
    sent, = world.sent
    assert SSN not in sent and f"[REDACTED: {CATEGORY}]" in sent
    if stream is None:
        assert [SSN in (text or "") for _, text in world.alerts] == [True]
    else:
        assert SSN in json.dumps(world.stored[0]["messages"])  # the record keeps the original


@pytest.mark.parametrize("path,body,stream", ALL)
async def test_alert_only_changes_nothing(world, path, body, stream):
    world.policy("alert")
    r = await world.post(path, _body(body, stream))
    assert r.status_code == 200 and SSN in world.sent[0] and world.alerts == []


@pytest.mark.parametrize("path", ["/v1/messages", "/anthropic/v1/messages"])
@pytest.mark.parametrize("scope", ["prompt", "response"])
async def test_anthropic_clients_get_anthropics_error_shape(world, path, scope):
    world.policy("block", scope)
    world.answer = SAY
    r = await world.post(path, {"max_tokens": 9, **CHAT})
    assert r.status_code == 422
    assert (r.json()["type"], r.json()["error"]["type"]) == ("error", "invalid_request_error")


async def test_every_text_in_a_list_is_redacted(world):
    world.policy("redact")
    await world.post("/v1/embeddings", {"input": [SAY, "fine", SAY]})
    masked = SAY.replace(SSN, f"[REDACTED: {CATEGORY}]")
    assert json.loads(world.sent[0])["input"] == [masked, "fine", masked]


async def test_a_pattern_does_not_match_across_separate_texts(world):
    """The cells of a table are not one phone number."""
    world.config["dlp.severity_rules"] = {"phone number": "major"}
    world.policy("block")
    assert (await world.post("/v1/embeddings", {"input": ["208", "885", "1234"]})).status_code == 200
    assert (await world.post("/v1/embeddings", {"input": ["208-885-1234"]})).status_code == 422


# -- the chat page ------------------------------------------------------------


async def _say(world, content=SAY, **body):
    return await world.post("/chat/api/completions", {"conversation_id": 1, "content": content, **body})


async def _messages(world):
    from backend.app.db.models import ChatConversation, ChatMessage

    texts = (await world.db.execute(select(ChatMessage.content).order_by(ChatMessage.id))).scalars().all()
    return (await world.db.get(ChatConversation, 1)).title, texts


@pytest.mark.parametrize("stream", [False, True])
async def test_a_blocked_chat_message_does_not_block_the_conversation(world, stream):
    world.policy("block")
    r = await _say(world, stream=stream, web_search=True)
    assert r.status_code == 422 and SSN not in r.text
    assert "removed from this conversation" in r.json()["error"]
    assert world.sent == [] and world.searches == []
    assert await _messages(world) == ("New Chat", [])
    assert (await _say(world, "What is a llama?", stream=stream)).status_code == 200
    title, texts = await _messages(world)
    assert title == "What is a llama?" and texts[0] == "What is a llama?"


async def _attach(world, text):
    from backend.app.db.models import ChatAttachment

    (world.files / "a.txt").write_text(text)
    world.db.add(ChatAttachment(id=7, user_id=1, filename="a.txt", content_type="text/plain", is_image=False,
                                storage_path="a.txt", extracted_text=text, file_size=9))
    await world.db.commit()

    async def left():
        return (await world.db.execute(select(ChatAttachment.id))).scalars().all(), (world.files / "a.txt").exists()

    return left


async def test_a_blocked_message_takes_its_attachments_along(world):
    left = await _attach(world, SAY)
    world.policy("block")
    r = await _say(world, "What does it say?", attachment_ids=[7])
    assert r.status_code == 422 and world.sent == []
    assert await left() == ([], False)


async def test_a_message_blocked_for_an_earlier_one_is_kept(world):
    """An answer is streamed, so never blocked, and a policy can be new."""
    from backend.app.db.models import ChatMessage

    world.db.add(ChatMessage(conversation_id=1, role="assistant", content=SAY))
    left = await _attach(world, "my notes")
    world.policy("block")
    r = await _say(world, "Summarise my notes", attachment_ids=[7])
    assert r.status_code == 422 and world.sent == []
    assert "in an earlier message or answer" in r.json()["error"] and "removed" not in r.json()["error"]
    assert await _messages(world) == ("Summarise my notes", [SAY, "Summarise my notes"])
    assert await left() == ([7], True)


@pytest.mark.parametrize("action", ["block", "redact"])
async def test_the_sites_own_system_prompt_is_not_checked(world, action):
    world.config["chat.system_prompt"] = f"For help quote {SSN}."
    world.policy(action)
    assert (await _say(world, "hi")).status_code == 200
    assert f"For help quote {SSN}." in world.sent[0]


@pytest.mark.parametrize("stream", [False, True])
async def test_the_chat_page_redacts_the_question_and_the_search(world, stream):
    world.policy("redact")
    r = await _say(world, stream=stream, web_search=True)
    assert r.status_code == 200
    assert SSN not in world.sent[0] and "found it" in world.sent[0]
    assert world.searches == [SAY.replace(SSN, f"[REDACTED: {CATEGORY}]")]
    assert (await _messages(world))[1][0] == SAY


async def test_a_blocked_answer_is_explained_on_the_chat_page(world):
    world.policy("block", "response")
    world.answer = SAY
    r = await _say(world, "hi", stream=False)
    assert r.status_code == 422 and "the response appears to contain" in r.json()["error"]
