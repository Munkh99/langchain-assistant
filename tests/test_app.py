"""HTTP API in `all` mode (API + queue worker in one process), driven by the real SDK."""

import asyncio
import dataclasses
import json
import socket
from uuid import UUID, uuid4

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
    monkeypatch.setenv("CRON_SCHEDULER_SLEEP_TIME", "3600")  # tests tick the scheduler themselves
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


async def test_ok_checks_postgres_and_redis_only_when_asked(http):
    # As in langgraph-api: /ok is liveness; ?check_db=1 probes the data services.
    assert (await http.get("/ok")).json() == {"ok": True, "services": {"postgres": "skipped", "redis": "skipped"}}
    assert (await http.get("/ok?check_db=1")).json() == {"ok": True, "services": {"postgres": "healthy", "redis": "healthy"}}
    from agent_server.api.common import server
    from agent_server.storage.redis import create_redis

    real = server.redis
    server.redis = create_redis("redis://127.0.0.1:1/0", 2)
    try:
        assert (await http.get("/ok")).status_code == 200  # a Redis blip doesn't fail liveness
        resp = await http.get("/ok?check_db=1")
        assert resp.status_code == 500
        assert resp.json() == {"ok": False, "services": {"postgres": "healthy", "redis": "unhealthy"}}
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


# -- response format, matched to `langgraph dev` (langgraph-api 0.16.0) --------------
# Expected values come from running both servers on the same requests.


async def test_run_responses_point_at_the_run(http):
    tid = (await http.post("/threads", json={})).json()["thread_id"]
    body = {"assistant_id": G, "input": user("hi")}
    created = await http.post(f"/threads/{tid}/runs", json=body)
    rid = created.json()["run_id"]
    assert created.headers["content-location"] == f"/threads/{tid}/runs/{rid}"
    joined = await http.get(f"/threads/{tid}/runs/{rid}/join")
    assert joined.headers["content-location"] == f"/threads/{tid}/runs/{rid}"
    assert joined.headers["location"] == f"/threads/{tid}/runs/{rid}/join"
    waited = await http.post(f"/threads/{tid}/runs/wait", json=body)
    assert waited.headers["content-location"].startswith(f"/threads/{tid}/runs/")
    assert waited.headers["location"] == waited.headers["content-location"] + "/join"
    background = await http.post("/runs", json=body)
    assert background.headers["content-location"] == f"/runs/{background.json()['run_id']}"
    stateless = await http.post("/runs/wait", json=body)
    assert stateless.headers["location"] == stateless.headers["content-location"] + "/join"


async def test_search_sets_pagination_headers(http):
    for _ in range(3):
        await http.post("/threads", json={})
    first = await http.post("/threads/search", json={"limit": 2})
    assert (first.headers["x-pagination-total"], first.headers["x-pagination-next"]) == ("3", "2")
    last = await http.post("/threads/search", json={"limit": 2, "offset": 2})
    assert last.headers["x-pagination-total"] == "3" and "x-pagination-next" not in last.headers
    assistants = await http.post("/assistants/search", json={})
    assert assistants.headers["x-pagination-total"] == "1" and "x-pagination-next" not in assistants.headers


async def test_search_select_returns_only_those_fields(http):
    await http.post("/threads", json={"metadata": {"a": 1}})
    rows = (await http.post("/threads/search", json={"select": ["thread_id", "updated_at", "metadata"]})).json()
    assert set(rows[0]) == {"thread_id", "updated_at", "metadata"} and rows[0]["metadata"] == {"a": 1}
    rows = (await http.post("/assistants/search", json={"select": ["assistant_id", "name"]})).json()
    assert rows == [{"assistant_id": rows[0]["assistant_id"], "name": G}]


async def test_threads_have_state_updated_at(client):
    thread = await client.threads.create()
    assert thread["state_updated_at"] == thread["created_at"]
    await client.runs.wait(thread["thread_id"], G, input=user("hi"))
    assert (await client.threads.get(thread["thread_id"]))["state_updated_at"] > thread["state_updated_at"]


async def test_run_objects_match_langgraph_dev(client):
    thread = await client.threads.create(metadata={"a": 1})
    run = await client.runs.create(thread["thread_id"], G, input=user("hi"), metadata={"m": 2})
    assistant_id = run["assistant_id"]
    assert run["langsmith_session_name"] is None
    assert run["metadata"] == {"created_by": "system", "a": 1, "m": 2, "graph_id": G, "assistant_id": assistant_id}
    kwargs = run["kwargs"]
    assert set(kwargs) == {
        "input", "command", "config", "context", "stream_mode", "interrupt_before", "interrupt_after", "webhook",
        "feedback_keys", "temporary", "subgraphs", "resumable", "checkpoint_during", "durability",
    }
    assert kwargs["config"]["metadata"] == run["metadata"]
    configurable = kwargs["config"]["configurable"]
    assert {k: configurable[k] for k in ("run_id", "thread_id", "graph_id", "assistant_id")} == {
        "run_id": run["run_id"], "thread_id": thread["thread_id"], "graph_id": G, "assistant_id": assistant_id,
    }
    assert (configurable["langgraph_auth_user_id"], configurable["user_id"]) == ("", "")
    await client.runs.join(thread["thread_id"], run["run_id"])


async def test_checkpoints_carry_run_and_thread_metadata(client):
    thread = await client.threads.create(metadata={"a": 1})
    await client.runs.wait(thread["thread_id"], G, input=user("hi"))
    metadata = (await client.threads.get_state(thread["thread_id"]))["metadata"]
    # Not thread_id: langgraph dev's in-memory checkpointer adds it; AsyncPostgresSaver leaves it out.
    expected = {"a", "created_by", "graph_id", "assistant_id", "run_id", "user_id", "run_attempt",
                "langgraph_version", "langgraph_api_version", "langgraph_host", "langgraph_api_url",
                "langgraph_request_id", "langgraph_auth_user_id"}
    assert expected <= set(metadata), expected - set(metadata)
    assert (metadata["a"], metadata["run_attempt"], metadata["langgraph_host"]) == (1, 1, "self-hosted")


async def test_update_state_response(client):
    thread = await client.threads.create()
    await client.runs.wait(thread["thread_id"], G, input=user("hi"))
    out = await client.threads.update_state(thread["thread_id"], {"messages": []})
    assert out["configurable"] == out["checkpoint"] and out["checkpoint_id"] == out["checkpoint"]["checkpoint_id"]


async def test_info_reports_host(http):
    info = (await http.get("/info")).json()
    assert info["host"] == {"kind": "self-hosted", "project_id": None, "host_revision_id": None,
                            "revision_id": None, "tenant_id": None}
    assert {"langsmith_tracing_replicas", "langsmith_tracing_session_on_runs"} <= set(info["flags"])


# -- run options ------------------------------------------------------------------


async def test_after_seconds_delays_the_run(client):
    tid = (await client.threads.create())["thread_id"]
    run = await client.runs.create(tid, G, input=user("hi"), after_seconds=2)
    await asyncio.sleep(1)
    assert (await client.runs.get(tid, run["run_id"]))["status"] == "pending"
    await client.runs.join(tid, run["run_id"])
    assert (await client.runs.get(tid, run["run_id"]))["status"] == "success"


async def test_request_headers_stay_out_of_the_run_config_by_default(http):
    # As langgraph dev 0.16 behaves: without http.configurable_headers, only langsmith-trace passes.
    tid = (await http.post("/threads", json={})).json()["thread_id"]
    headers = {"x-request-source": "ui", "user-agent": "tests", "langsmith-trace": "20260101T000000000000Zabc"}
    run = (await http.post(f"/threads/{tid}/runs", json={"assistant_id": G, "input": user("hi")}, headers=headers)).json()
    configurable = run["kwargs"]["config"]["configurable"]
    assert configurable["langsmith-trace"] == "20260101T000000000000Zabc"
    assert not {"x-request-source", "user-agent"} & set(configurable)


def test_configurable_headers_follow_the_http_config():
    from agent_server.wire.headers import configurable_headers

    headers = {"x-request-source": "ui", "x-api-key": "secret", "x-secret-token": "s", "user-agent": "tests",
               "accept-language": "mn", "authorization": "Bearer t",
               "langsmith-trace": "t1", "baggage": "langsmith-metadata=%7B%22a%22%3A1%7D,langsmith-tags=x%2Cy,langsmith-project=p"}
    # Matched against langgraph dev 0.16 with this http.configurable_headers:
    out = configurable_headers(headers, {"includes": ["x-*", "accept-language"], "excludes": ["x-secret-*"]})
    assert out == {"x-request-source": "ui", "accept-language": "mn", "langsmith-trace": "t1",
                   "langsmith-metadata": {"a": 1}, "langsmith-tags": ["x", "y"], "langsmith-project": "p"}
    assert configurable_headers(headers, None) == {k: v for k, v in out.items() if k.startswith("langsmith")}


async def test_wait_cancels_the_run_on_disconnect_when_asked(url, client):
    tid = (await client.threads.create())["thread_id"]
    body = {"assistant_id": G, "input": user("SLOW"), "on_disconnect": "cancel"}
    async with httpx.AsyncClient(base_url=url, timeout=0.5) as impatient:
        with pytest.raises(httpx.ReadTimeout):
            await impatient.post(f"/threads/{tid}/runs/wait", json=body)
    run = (await client.runs.list(tid))[0]
    await client.runs.join(tid, run["run_id"])
    assert (await client.runs.get(tid, run["run_id"]))["status"] == "interrupted"


async def test_wait_keeps_the_connection_alive_while_the_run_executes(http, client, monkeypatch):
    from agent_server.api import common

    monkeypatch.setattr(common, "WAIT_HEARTBEAT_SECONDS", 0.2)
    tid = (await client.threads.create())["thread_id"]
    resp = await http.post(f"/threads/{tid}/runs/wait", json={"assistant_id": G, "input": user("SLOW")})
    assert resp.content.startswith(b"\n\n")  # a newline per heartbeat during the ~3 s run
    assert resp.json()["steps"] == list(range(1, 11))  # leading whitespace is valid JSON


async def test_history_get_reads_limit_and_before(http, client):
    tid = (await client.threads.create())["thread_id"]
    await client.runs.wait(tid, G, input=user("hi"))
    assert len((await http.get(f"/threads/{tid}/history")).json()) == 1  # langgraph-api's default
    everything = [s["checkpoint"]["checkpoint_id"] for s in (await http.get(f"/threads/{tid}/history?limit=10")).json()]
    older = (await http.get(f"/threads/{tid}/history", params={"limit": 10, "before": everything[0]})).json()
    assert [s["checkpoint"]["checkpoint_id"] for s in older] == everything[1:]


# -- webhooks -----------------------------------------------------------------------


@pytest_asyncio.fixture
async def receiver():
    """A local endpoint that records the webhooks it gets."""
    from starlette.applications import Starlette
    from starlette.responses import Response
    from starlette.routing import Route

    received = []

    async def hook(request):
        received.append({"headers": dict(request.headers), "body": await request.json()})
        return Response(status_code=204)

    port = free_port()
    hook_server = uvicorn.Server(
        uvicorn.Config(Starlette(routes=[Route("/hook", hook, methods=["POST"])]), host="127.0.0.1", port=port, log_level="warning")
    )
    task = asyncio.create_task(hook_server.serve())
    while not hook_server.started:
        await asyncio.sleep(0.05)
    yield f"http://127.0.0.1:{port}/hook", received
    hook_server.should_exit = True
    await task


async def test_webhook_is_called_when_the_run_ends(client, http, receiver):
    hook_url, received = receiver
    tid = (await client.threads.create())["thread_id"]
    run = await client.runs.create(tid, G, input=user("hi"), webhook=hook_url)
    await client.runs.join(tid, run["run_id"])
    for _ in range(50):
        if received:
            break
        await asyncio.sleep(0.1)
    (call,) = received
    body = call["body"]
    assert (body["run_id"], body["thread_id"], body["status"]) == (run["run_id"], tid, "success")
    assert body["values"]["messages"][-1]["content"] == "PONG from the fake model"
    assert {"run_started_at", "run_ended_at", "webhook_sent_at", "kwargs", "metadata"} <= set(body)
    assert call["headers"]["x-hook-secret"] == "s3cret"  # webhooks.headers in langgraph.json
    blocked = await http.post(f"/threads/{tid}/runs", json={"assistant_id": G, "webhook": "http://169.254.169.254/x"})
    assert blocked.status_code == 422


# -- MCP --------------------------------------------------------------------------

MCP_HEADERS = {"accept": "application/json, text/event-stream"}


def rpc(method, id_=1, **params):
    return {"jsonrpc": "2.0", "id": id_, "method": method, "params": params}


async def test_mcp_protocol(http):
    init = (await http.post("/mcp", json=rpc("initialize", protocolVersion="2025-06-18"), headers=MCP_HEADERS)).json()
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert init["result"]["capabilities"] == {"tools": {"listChanged": False}}
    notification = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    assert (await http.post("/mcp", json=notification, headers=MCP_HEADERS)).status_code == 202
    tools = (await http.post("/mcp", json=rpc("tools/list"), headers=MCP_HEADERS)).json()["result"]["tools"]
    assert [t["name"] for t in tools] == [G]
    assert tools[0]["inputSchema"]["properties"]["messages"]["type"] == "string"  # messages simplified for LLMs
    unknown = (await http.post("/mcp", json=rpc("tools/call", name="nope"), headers=MCP_HEADERS)).json()
    assert unknown["error"]["code"] == -32602
    assert (await http.post("/mcp", json=rpc("bogus"), headers=MCP_HEADERS)).json()["error"]["code"] == -32601
    assert (await http.get("/mcp")).status_code == 405 and (await http.delete("/mcp")).status_code == 404
    assert (await http.post("/mcp", json=rpc("ping"))).status_code == 400  # no Accept header


async def test_mcp_client_calls_the_agent_as_a_tool(url):
    from langchain_mcp_adapters.client import MultiServerMCPClient

    mcp = MultiServerMCPClient({"agent": {"url": f"{url}/mcp", "transport": "streamable_http"}})
    (tool,) = await mcp.get_tools()
    assert tool.name == G
    out = await tool.ainvoke({"messages": "hi"})
    assert "PONG from the fake model" in str(out)


# -- crons --------------------------------------------------------------------------

CRON_FIELDS = {"cron_id", "assistant_id", "thread_id", "user_id", "end_time", "schedule", "timezone", "payload",
               "next_run_date", "metadata", "on_run_completed", "enabled", "created_at", "updated_at"}


def utc(value: str):
    from datetime import datetime

    return datetime.fromisoformat(value)


async def test_cron_endpoints(client, http):
    from datetime import UTC, datetime, timedelta

    cron = await client.crons.create(G, schedule="*/5 * * * *", input=user("hi"), metadata={"k": 1})
    assert set(cron) == CRON_FIELDS
    assert (cron["thread_id"], cron["on_run_completed"], cron["enabled"], cron["metadata"]) == (None, "delete", True, {"k": 1})
    assert cron["payload"]["config"]["configurable"]["cron_id"] == cron["cron_id"]
    assert datetime.now(UTC) < utc(cron["next_run_date"]) <= datetime.now(UTC) + timedelta(minutes=5)

    tid = (await client.threads.create())["thread_id"]
    daily = await client.crons.create_for_thread(tid, G, schedule="0 9 * * *", timezone="Asia/Ulaanbaatar")
    assert (daily["thread_id"], daily["on_run_completed"]) == (tid, None)
    assert utc(daily["next_run_date"]).astimezone(UTC).hour == 1  # 09:00 in Ulaanbaatar

    assert len(await client.crons.search(assistant_id=cron["assistant_id"])) == 2
    assert [c["cron_id"] for c in await client.crons.search(thread_id=tid)] == [daily["cron_id"]]
    assert await client.crons.count() == 2
    page = await http.post("/runs/crons/search", json={"limit": 1, "select": ["cron_id", "schedule"]})
    assert page.headers["x-pagination-next"] == "1" and set(page.json()[0]) == {"cron_id", "schedule"}
    assert (await http.get(f"/runs/crons/{cron['cron_id']}")).json()["schedule"] == "*/5 * * * *"

    updated = await client.crons.update(cron["cron_id"], schedule="0 0 * * *", enabled=False, metadata={"m": 2})
    assert (updated["schedule"], updated["enabled"], updated["metadata"]) == ("0 0 * * *", False, {"k": 1, "m": 2})
    assert utc(updated["next_run_date"]).astimezone(UTC).hour == 0
    assert updated["payload"]["config"]["configurable"]["cron_id"] == cron["cron_id"]
    assert (await http.patch(f"/runs/crons/{cron['cron_id']}", json={})).status_code == 400

    await client.crons.delete(cron["cron_id"])
    assert (await http.get(f"/runs/crons/{cron['cron_id']}")).status_code == 404
    assert (await http.delete(f"/runs/crons/{cron['cron_id']}")).status_code == 404
    bad = {"assistant_id": G, "schedule": "every day"}
    assert (await http.post("/runs/crons", json=bad)).status_code == 422
    assert (await http.post("/runs/crons", json={**bad, "schedule": "* * * * *", "timezone": "Mars/Base"})).status_code == 422
    assert (await http.post(f"/threads/{uuid4()}/runs/crons", json={**bad, "schedule": "* * * * *"})).status_code == 404


async def test_due_crons_start_runs(client, db):
    from datetime import UTC, datetime

    from agent_server.api.common import server

    tid = (await client.threads.create())["thread_id"]
    on_thread = await client.crons.create_for_thread(tid, G, schedule="* * * * *", input=user("hi"), metadata={"src": "cron"})
    stateless = await client.crons.create(G, schedule="* * * * *", input=user("hi"))
    disabled = await client.crons.create(G, schedule="* * * * *", input=user("hi"), enabled=False)
    ended = await client.crons.create(G, schedule="* * * * *", input=user("hi"), end_time=datetime(2020, 1, 1, tzinfo=UTC))
    async with db.pool.connection() as conn:  # make them all due now
        await conn.execute("UPDATE crons SET next_run_date = now() - interval '1 second'")
    due = datetime.now(UTC)

    assert await server.crons.tick() == 2
    runs = await client.runs.list(tid)
    assert len(runs) == 1 and runs[0]["metadata"]["src"] == "cron"
    assert runs[0]["kwargs"]["config"]["configurable"]["cron_id"] == on_thread["cron_id"]
    await client.runs.join(tid, runs[0]["run_id"])
    assert (await client.runs.get(tid, runs[0]["run_id"]))["status"] == "success"
    async with db.pool.connection() as conn:
        cur = await conn.execute("SELECT cron_id, next_run_date > %s AS later FROM crons", (due,))  # moved on
        rows = {r["cron_id"]: r for r in await cur.fetchall()}
    assert rows[UUID(on_thread["cron_id"])]["later"] and rows[UUID(stateless["cron_id"])]["later"]
    assert not rows[UUID(disabled["cron_id"])]["later"] and not rows[UUID(ended["cron_id"])]["later"]
    assert await server.crons.tick() == 0  # nothing due any more


# -- endpoints langgraph dev has ----------------------------------------------------


async def test_copy_thread(client, http):
    thread = await client.threads.create(metadata={"a": 1})
    tid = thread["thread_id"]
    await client.runs.wait(tid, G, input=user("hi"))
    resp = await http.post(f"/threads/{tid}/copy")
    assert resp.status_code == 200
    copy = resp.json()
    assert copy["thread_id"] != tid and (copy["status"], copy["metadata"]["a"]) == ("idle", 1)
    assert (await client.threads.get_state(copy["thread_id"]))["values"] == (await client.threads.get_state(tid))["values"]
    assert len(await client.threads.get_history(copy["thread_id"])) == len(await client.threads.get_history(tid))
    await client.runs.wait(copy["thread_id"], G, input=user("again"))  # the copy goes its own way
    assert len((await client.threads.get_state(tid))["values"]["messages"]) == 2
    assert len((await client.threads.get_state(copy["thread_id"]))["values"]["messages"]) == 4
    assert (await http.post(f"/threads/{uuid4()}/copy")).status_code == 409


async def test_batch_of_stateless_runs(client):
    runs = await client.runs.create_batch([{"assistant_id": G, "input": user("hi")} for _ in range(2)])
    assert len(runs) == 2 and len({r["thread_id"] for r in runs}) == 2
    assert all(r["status"] == "pending" for r in runs)


async def test_cancel_many_runs(client, http):
    tid = (await client.threads.create())["thread_id"]
    running = await client.runs.create(tid, G, input=user("SLOW"))
    queued = await client.runs.create(tid, G, input=user("hi"))
    await asyncio.sleep(0.3)
    await client.runs.cancel_many(thread_id=tid, run_ids=[running["run_id"], queued["run_id"]])
    await client.runs.join(tid, running["run_id"])
    assert [(await client.runs.get(tid, r["run_id"]))["status"] for r in (running, queued)] == ["interrupted"] * 2

    other = (await client.threads.create())["thread_id"]
    await client.runs.create(other, G, input=user("SLOW"))
    waiting = await client.runs.create(other, G, input=user("hi"))
    await asyncio.sleep(0.3)
    await client.runs.cancel_many(status="pending")
    assert (await client.runs.get(other, waiting["run_id"]))["status"] == "interrupted"
    assert (await http.post("/runs/cancel", json={"status": "bogus"})).status_code == 422
    assert (await http.post("/runs/cancel", json={"status": "all", "thread_id": tid})).status_code == 422
    await client.runs.cancel_many(status="all")


async def test_assistant_versions(client, http):
    aid = (await client.assistants.create(G, name="v1", metadata={"k": 1}))["assistant_id"]
    assert (await client.assistants.update(aid, name="v2"))["version"] == 2
    versions = await client.assistants.get_versions(aid)
    assert [(v["version"], v["name"], v["metadata"]) for v in versions] == [(2, "v2", {"k": 1}), (1, "v1", {"k": 1})]
    assert "updated_at" not in versions[0]
    back = await client.assistants.set_latest(aid, 1)
    assert (back["version"], back["name"]) == (1, "v1")
    assert (await client.assistants.get(aid))["name"] == "v1"
    assert (await client.assistants.update(aid, name="v3"))["version"] == 3
    assert (await http.post(f"/assistants/{aid}/latest", json={"version": 9})).status_code == 404
    system = (await client.assistants.search(graph_id=G, metadata={"created_by": "system"}))[0]["assistant_id"]
    assert [v["version"] for v in await client.assistants.get_versions(system)] == [1]


async def test_schemas_subgraphs_and_graph_match_langgraph_dev(client):
    aid = (await client.assistants.search(graph_id=G))[0]["assistant_id"]
    schemas = await client.assistants.get_schemas(aid)
    assert schemas["config_schema"] == {}
    state = schemas["state_schema"]
    assert set(state["properties"]) == {"messages", "steps"} and "required" not in state
    assert all(p["default"] is None for p in state["properties"].values())
    assert await client.assistants.get_subgraphs(aid) == {}
    graph = await client.assistants.get_graph(aid)
    assert graph["nodes"] and all("id" not in (n.get("data") or {}) for n in graph["nodes"] if isinstance(n.get("data"), dict))


async def test_metrics_in_prometheus_format(http, client):
    await http.post("/threads/search", json={})
    thread = await client.threads.create()
    await client.runs.create(thread["thread_id"], G, input=user("SLOW"))  # keeps the worker busy
    await client.runs.create(thread["thread_id"], G, input=user("hi"))  # waits behind it
    await asyncio.sleep(0.5)
    resp = await http.get("/metrics")
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/plain")
    lines = resp.text.splitlines()

    def value(prefix):
        return float(next(line for line in lines if line.startswith(prefix)).rsplit(" ", 1)[1])

    assert value('lg_api_http_requests_total{deployment_type="",method="POST",path="/threads/search",') >= 1
    assert any(line.startswith("lg_api_http_requests_latency_bucket{") for line in lines)
    assert value("lg_api_workers_max{") == 10 and value("lg_api_workers_active{") == 1
    assert value("lg_api_num_running_runs{") == 1 and value("lg_api_num_pending_runs{") == 1
    assert value("lg_api_pending_runs_wait_time_max{") > 0
    assert value("lg_api_pending_unblocked_runs_wait_time_max{") == 0  # it waits for its thread, not a slot


async def ttl_minutes_left(db, table, where, *params):
    async with db.pool.connection() as conn:
        cur = await conn.execute(f"SELECT extract(epoch FROM expires_at - now()) / 60 AS left FROM {table} WHERE {where}", params)
        row = await cur.fetchone()
    return None if row is None or row["left"] is None else float(row["left"])


async def test_threads_get_the_configured_default_ttl(client, db):
    # tests/graphs/langgraph.json: checkpointer.ttl.default_ttl = 1440 minutes
    created = (await client.threads.create())["thread_id"]
    by_run = str(uuid4())
    await client.runs.wait(by_run, G, input=user("hi"), if_not_exists="create")
    for thread_id in (created, by_run):
        assert 1439 < await ttl_minutes_left(db, "threads", "thread_id = %s", thread_id) <= 1440


async def test_thread_ttl_from_the_request(client, http, db):
    thread_id = (await client.threads.create(ttl=30))["thread_id"]  # the SDK sends {"ttl": 30, "strategy": "delete"}
    assert 29 < await ttl_minutes_left(db, "threads", "thread_id = %s", thread_id) <= 30
    await client.threads.update(thread_id, metadata={}, ttl=60)
    assert 59 < await ttl_minutes_left(db, "threads", "thread_id = %s", thread_id) <= 60
    resp = await http.post("/threads", json={"ttl": {"strategy": "keep_latest", "ttl": 30}})
    assert resp.status_code == 422 and "keep_latest" in resp.text
    assert (await http.post("/threads", json={"ttl": {"ttl": -5}})).status_code == 422


async def test_store_items_expire(client, db):
    from agent_server.api.common import server

    await client.store.put_item(["ttl"], "short", {"v": 1}, ttl=0.01)  # 0.6 s
    await client.store.put_item(["ttl"], "default", {"v": 2})  # store.ttl.default_ttl = 1440
    await asyncio.sleep(1)
    await server.store.sweep_ttl()
    assert await client.store.get_item(["ttl"], "short") is None
    assert (await client.store.get_item(["ttl"], "default"))["value"] == {"v": 2}

    where = "prefix = 'ttl' AND key = 'default'"
    async with db.pool.connection() as conn:  # pretend a day has nearly passed
        await conn.execute(f"UPDATE store SET expires_at = now() + interval '5 minutes' WHERE {where}")
    await client.store.get_item(["ttl"], "default", refresh_ttl=False)
    assert await ttl_minutes_left(db, "store", where) <= 5
    await client.store.search_items(["ttl"])  # refresh_on_read: a read restarts the clock
    assert await ttl_minutes_left(db, "store", where) > 1439


async def test_store_roundtrip(client):
    await client.store.put_item(["app", "u1"], "k", {"v": 1})
    assert (await client.store.get_item(["app", "u1"], "k"))["value"] == {"v": 1}
    assert (await client.store.search_items(["app"]))["items"]


async def test_queue_mode_serves_only_ok_and_metrics(http):
    from agent_server.api.common import server

    real = server.settings
    server.settings = dataclasses.replace(real, mode="queue")
    try:
        assert (await http.get("/ok")).status_code == 200
        assert (await http.get("/metrics")).status_code == 200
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
