"""HTTP API in `all` mode (API + queue worker in one process), driven by the real SDK."""

import asyncio
import dataclasses
import json
import socket

import httpx
import pytest
import pytest_asyncio
import uvicorn
from langgraph_sdk import get_client
from langgraph_sdk.schema import Command

from conftest import GRAPHS_DIR, PG_URI, REDIS_URI

G = "t"


def user(text):
    return {"messages": [{"role": "user", "content": text}]}


def last_ai(values):
    ai = [m for m in (values or {}).get("messages", []) if m.get("type") == "ai"]
    return ai[-1]["content"] if ai else None


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest_asyncio.fixture
async def url(db, redis, monkeypatch):
    monkeypatch.setenv("LANGGRAPH_CONFIG", str(GRAPHS_DIR / "langgraph.json"))
    monkeypatch.setenv("DATABASE_URI", PG_URI)
    monkeypatch.setenv("REDIS_URI", REDIS_URI)
    monkeypatch.setenv("AGENT_SERVER_MODE", "all")
    monkeypatch.setenv("RUN_HEARTBEAT_SECONDS", "1")
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_SECONDS", "5")
    monkeypatch.delenv("AGENT_SERVER_API_KEY", raising=False)
    from agent_server.api.app import app

    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=1)
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    await task


@pytest_asyncio.fixture
async def client(url):
    return get_client(url=url)


@pytest_asyncio.fixture
async def http(url):
    async with httpx.AsyncClient(base_url=url, timeout=30) as h:
        yield h


async def protocol_events(http, thread_id, channels, since=None, until=("completed", "failed", "interrupted")):
    """Read v2 events until a root lifecycle event in ``until``."""
    body = {"channels": channels, **({"since": since} if since is not None else {})}
    out = []
    async with http.stream("POST", f"/threads/{thread_id}/stream/events", json=body) as resp:
        assert resp.status_code == 200
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            out.append(event)
            data = event["params"]["data"]
            if event["method"] == "lifecycle" and not event["params"]["namespace"] and data.get("event") in until:
                return out
    return out


async def test_ok_checks_postgres_and_redis(http):
    assert (await http.get("/ok")).json() == {"ok": True}
    from agent_server.api.common import server
    from agent_server.storage.redis import create_redis

    real = server.redis
    server.redis = create_redis("redis://127.0.0.1:1/0", 2)
    try:
        resp = await http.get("/ok")
        assert resp.status_code == 503 and resp.json()["ok"] is False
    finally:
        await server.redis.aclose()
        server.redis = real


async def test_stream_state_and_thread(client):
    thread = await client.threads.create()
    events = [p.event async for p in client.runs.stream(
        thread["thread_id"], G, input=user("hi"), stream_mode=["values", "messages-tuple", "updates"]
    )]
    assert events[0] == "metadata" and {"values", "messages", "updates"} <= set(events)
    state = await client.threads.get_state(thread["thread_id"])
    assert "PONG" in last_ai(state["values"])
    assert (await client.threads.get(thread["thread_id"]))["status"] == "idle"


async def test_wait_join_and_stateless(client):
    thread = await client.threads.create()
    assert "PONG" in last_ai(await client.runs.wait(thread["thread_id"], G, input=user("hi")))
    assert "PONG" in last_ai(await client.runs.wait(None, G, input=user("hi")))
    run = await client.runs.create(thread["thread_id"], G, input=user("hi"))
    await client.runs.join(thread["thread_id"], run["run_id"])
    assert (await client.runs.get(thread["thread_id"], run["run_id"]))["status"] == "success"
    assert len(await client.threads.get_history(thread["thread_id"], limit=3)) == 3


async def test_join_stream_resumes_after_last_event_id(client):
    thread = await client.threads.create()
    run = await client.runs.create(thread["thread_id"], G, input=user("SLOW"), stream_mode=["values"])
    await client.runs.join(thread["thread_id"], run["run_id"])
    full = [p async for p in client.runs.join_stream(thread["thread_id"], run["run_id"])]
    assert len(full) >= 5 and full[0].event == "metadata"
    middle = full[2].id
    rest = [p async for p in client.runs.join_stream(thread["thread_id"], run["run_id"], last_event_id=middle)]
    assert [p.id for p in rest] == [p.id for p in full[3:]]


async def test_cancel_and_multitask(client, http):
    thread_id = (await client.threads.create())["thread_id"]
    slow = await client.runs.create(thread_id, G, input=user("SLOW"))
    await asyncio.sleep(0.5)
    resp = await http.post(f"/threads/{thread_id}/runs", json={"assistant_id": G, "input": user("hi"), "multitask_strategy": "reject"})
    assert resp.status_code == 409
    await client.runs.cancel(thread_id, slow["run_id"], wait=True)
    assert (await client.runs.get(thread_id, slow["run_id"]))["status"] == "interrupted"
    assert (await client.threads.get(thread_id))["status"] != "busy"

    slow = await client.runs.create(thread_id, G, input=user("SLOW"))
    await asyncio.sleep(0.5)
    new = await client.runs.create(thread_id, G, input=user("hi"), multitask_strategy="interrupt")
    await client.runs.join(thread_id, new["run_id"])
    assert (await client.runs.get(thread_id, slow["run_id"]))["status"] == "interrupted"
    assert (await client.runs.get(thread_id, new["run_id"]))["status"] == "success"

    first = await client.runs.create(thread_id, G, input=user("hi"))
    second = await client.runs.create(thread_id, G, input=user("hi"), multitask_strategy="enqueue")
    await client.runs.join(thread_id, second["run_id"])
    statuses = [(await client.runs.get(thread_id, r["run_id"]))["status"] for r in (first, second)]
    assert statuses == ["success", "success"]


async def test_cancel_pending_run(client):
    thread_id = (await client.threads.create())["thread_id"]
    await client.runs.create(thread_id, G, input=user("SLOW"))
    queued = await client.runs.create(thread_id, G, input=user("hi"))
    await client.runs.cancel(thread_id, queued["run_id"])
    assert (await client.runs.get(thread_id, queued["run_id"]))["status"] == "interrupted"


async def test_human_in_the_loop_legacy(client):
    thread_id = (await client.threads.create())["thread_id"]
    out = await client.runs.wait(thread_id, G, input=user("ASK"))
    assert "__interrupt__" in out and (await client.threads.get(thread_id))["status"] == "interrupted"
    out = await client.runs.wait(thread_id, G, command=Command(resume="yes"))
    assert last_ai(out) == "you answered yes"


async def test_protocol_v2_run_and_resume(client, http):
    thread_id = str((await client.threads.create())["thread_id"])
    started = (await http.post(f"/threads/{thread_id}/commands", json={
        "id": 1, "method": "run.start", "params": {"assistant_id": G, "input": user("ASK")},
    })).json()
    assert started["type"] == "success"
    events = await protocol_events(http, thread_id, ["input", "lifecycle"])
    interrupt_id = next(e["params"]["data"]["interrupt_id"] for e in events if e["method"] == "input.requested")
    assert events[-1]["params"]["data"]["event"] == "interrupted"

    responded = (await http.post(f"/threads/{thread_id}/commands", json={
        "id": 2, "method": "input.respond", "params": {"interrupt_id": interrupt_id, "response": "ok"},
    })).json()
    assert responded["type"] == "success"
    events = await protocol_events(http, thread_id, ["lifecycle", "messages"], since=responded["meta"]["applied_through_seq"])
    assert events[-1]["params"]["data"]["event"] == "completed"
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs) and all(s > responded["meta"]["applied_through_seq"] for s in seqs)
    assert last_ai((await client.threads.get_state(thread_id))["values"]) == "you answered ok"


async def test_protocol_v2_streams_messages(client, http):
    thread_id = str((await client.threads.create())["thread_id"])
    await http.post(f"/threads/{thread_id}/commands", json={
        "id": 1, "method": "run.start", "params": {"assistant_id": G, "input": user("hi")},
    })
    events = await protocol_events(http, thread_id, ["messages", "lifecycle", "values"])
    assert {"messages", "lifecycle"} <= {e["method"] for e in events}
    assert events[-1]["params"]["data"]["event"] == "completed"


async def test_delete_thread_clears_event_log(client, http, redis):
    thread_id = str((await client.threads.create())["thread_id"])
    await http.post(f"/threads/{thread_id}/commands", json={
        "id": 1, "method": "run.start", "params": {"assistant_id": G, "input": user("hi")},
    })
    await protocol_events(http, thread_id, ["lifecycle"])
    assert await redis.exists(f"agent:thread:{thread_id}:events")
    await client.threads.delete(thread_id)
    assert not await redis.exists(f"agent:thread:{thread_id}:events")


async def test_store_roundtrip(client):
    await client.store.put_item(["app", "u1"], "k", {"v": 1})
    assert (await client.store.get_item(["app", "u1"], "k"))["value"] == {"v": 1}
    assert (await client.store.search_items(["app"]))["items"]


async def test_queue_mode_serves_only_ok(http):
    from agent_server.api.common import server

    real = server.settings
    server.settings = dataclasses.replace(real, mode="queue")
    try:
        assert (await http.get("/ok")).status_code == 200
        assert (await http.post("/threads/search", json={})).status_code == 404
    finally:
        server.settings = real


@pytest.mark.parametrize("path", ["/threads/{t}/runs/stream"])
async def test_streaming_returns_503_without_redis(client, http, path):
    from agent_server.api.common import server
    from agent_server.storage.redis import create_redis

    thread_id = (await client.threads.create())["thread_id"]
    real = server.redis
    server.redis = create_redis("redis://127.0.0.1:1/0", 2)
    try:
        resp = await http.post(path.format(t=thread_id), json={"assistant_id": G, "input": user("hi")})
        assert resp.status_code == 503
    finally:
        await server.redis.aclose()
        server.redis = real


async def test_list_and_get_runs(client):
    thread_id = (await client.threads.create())["thread_id"]
    run = await client.runs.create(thread_id, G, input=user("hi"))
    await client.runs.join(thread_id, run["run_id"])
    listed = await client.runs.list(thread_id)
    assert [r["run_id"] for r in listed] == [run["run_id"]] and listed[0]["status"] == "success"
    assert (await client.runs.get(thread_id, run["run_id"]))["status"] == "success"
