"""End-to-end tests against 2 api + 2 queue replicas behind nginx (tests/e2e/compose.yml).

Run with: uv run pytest -m e2e
"""

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

import httpx
import pytest
from langgraph_sdk import get_client
from langgraph_sdk.schema import Command

pytestmark = pytest.mark.e2e

COMPOSE = ["docker", "compose", "-f", str(Path(__file__).parent / "compose.yml")]
LB, API1, API2 = "http://localhost:8100", "http://localhost:8101", "http://localhost:8102"
AUTH = {"Authorization": "Bearer alice"}  # per-caller token, see tests/graphs/test_auth_handlers.py
G = "t"


def compose(*args: str, check: bool = True) -> str:
    return subprocess.run([*COMPOSE, *args], check=check, capture_output=True, text=True).stdout


def psql(sql: str) -> str:
    return compose("exec", "-T", "postgres", "psql", "-U", "e2e", "-tAc", sql).strip()


def wait_ok(url: str, timeout: float = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{url}/ok", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise AssertionError(f"{url} never became healthy")


@pytest.fixture(scope="module", autouse=True)
def stack():
    # Builds only when the image is missing; set E2E_BUILD=1 after changing server code.
    build = ["--build"] if os.getenv("E2E_BUILD") else []
    subprocess.run([*COMPOSE, "up", "-d", *build, "--wait"], check=True)
    wait_ok(LB)
    yield
    if not os.getenv("E2E_KEEP"):
        compose("down", "-v")


@pytest.fixture(autouse=True)
def all_workers_up():
    compose("up", "-d", "--wait", "queue1", "queue2", "redis")
    yield


def client(url: str = LB):
    return get_client(url=url, api_key=None, headers=AUTH)


def http(url: str = LB) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=url, timeout=120, headers=AUTH)


def user(text: str) -> dict:
    return {"messages": [{"role": "user", "content": text}]}


def last_ai(values) -> str | None:
    ai = [m for m in (values or {}).get("messages", []) if m.get("type") == "ai"]
    return ai[-1]["content"] if ai else None


async def wait_until(predicate, timeout: float = 60, interval: float = 0.3):
    deadline = time.time() + timeout
    while time.time() < deadline:
        result = await predicate()
        if result:
            return result
        await asyncio.sleep(interval)
    raise AssertionError("condition not met in time")


def run_row(run_id: str) -> dict:
    status, worker, attempt = psql(
        f"SELECT status, coalesce(worker_id, ''), attempt FROM runs WHERE run_id = '{run_id}'"
    ).split("|")
    return {"status": status, "worker_id": worker, "attempt": int(attempt)}


def service_of(worker_id: str) -> str:
    for service in ("queue1", "queue2"):
        container = compose("ps", "-q", service).strip()
        if container and worker_id.startswith(container[:12]):
            return service
    raise AssertionError(f"no queue container for worker {worker_id}")


async def running_holder(run_id: str) -> str:
    row = await wait_until(lambda: asyncio.to_thread(lambda: (r := run_row(run_id))["status"] == "running" and r))
    return service_of(row["worker_id"])


async def v2_events(h: httpx.AsyncClient, thread_id: str, channels, since=None, stop_after=None):
    """Collect protocol events until a terminal root lifecycle event (or ``stop_after`` events)."""
    body = {"channels": channels, **({"since": since} if since is not None else {})}
    out = []
    async with h.stream("POST", f"/threads/{thread_id}/stream/events", json=body) as resp:
        assert resp.status_code == 200, await resp.aread()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            out.append(event)
            data = event["params"]["data"]
            if stop_after and len(out) >= stop_after:
                return out
            if event["method"] == "lifecycle" and not event["params"]["namespace"] and data.get("event") in (
                "completed",
                "failed",
                "interrupted",
            ):
                return out
    return out


# -- the existing surface, through the load balancer ------------------------------


async def test_auth_required():
    async with httpx.AsyncClient(base_url=LB) as h:
        assert (await h.post("/threads/search", json={})).status_code == 401
        assert (await h.get("/ok")).status_code == 200


async def test_each_caller_sees_only_their_threads_across_replicas():
    alice = client(API1)
    bob = get_client(url=API2, api_key=None, headers={"Authorization": "Bearer bob"})
    thread_id = (await alice.threads.create())["thread_id"]
    # The caller is stored with the run, so the queue container's graph sees it too.
    assert last_ai(await alice.runs.wait(thread_id, G, input=user("WHO"))) == "you are alice (alice, team-alice, [])"
    assert thread_id not in [t["thread_id"] for t in await bob.threads.search(limit=100)]
    async with httpx.AsyncClient(base_url=API2, headers={"Authorization": "Bearer bob"}) as h:
        assert (await h.get(f"/threads/{thread_id}")).status_code == 404


async def test_sdk_surface_through_load_balancer():
    c = client()
    thread_id = (await c.threads.create())["thread_id"]
    events = [p.event async for p in c.runs.stream(thread_id, G, input=user("hi"), stream_mode=["values", "messages-tuple"])]
    assert {"metadata", "values", "messages"} <= set(events)
    assert "PONG" in last_ai((await c.threads.get_state(thread_id))["values"])
    assert "PONG" in last_ai(await c.runs.wait(thread_id, G, input=user("hi")))
    assert "PONG" in last_ai(await c.runs.wait(None, G, input=user("hi")))
    out = await c.runs.wait(thread_id, G, input=user("ASK"))
    assert "__interrupt__" in out
    assert last_ai(await c.runs.wait(thread_id, G, command=Command(resume="yes"))) == "you answered yes"
    async with http() as h:
        resp = await h.post(f"/threads/{thread_id}/runs", json={"assistant_id": G, "input": user("SLOW")})
        slow = resp.json()["run_id"]
        await wait_until(lambda: asyncio.to_thread(lambda: run_row(slow)["status"] == "running"))
        reject = await h.post(
            f"/threads/{thread_id}/runs", json={"assistant_id": G, "input": user("hi"), "multitask_strategy": "reject"}
        )
        assert reject.status_code == 409
    await c.runs.cancel(thread_id, slow, wait=True)
    assert (await c.runs.get(thread_id, slow))["status"] == "interrupted"
    await c.store.put_item(["e2e"], "k", {"v": 1})
    assert (await c.store.get_item(["e2e"], "k"))["value"] == {"v": 1}


# -- multi-replica behaviour -----------------------------------------------------------


async def test_run_stream_resumes_on_another_api_replica():
    c1, c2 = client(API1), client(API2)
    thread_id = (await c1.threads.create())["thread_id"]
    run = await c1.runs.create(thread_id, G, input=user("SLOW"), stream_mode=["values"])
    seen = []
    async for part in c1.runs.join_stream(thread_id, run["run_id"]):
        seen.append(part)
        if len(seen) == 4:
            break  # "disconnect" from api1 mid-run
    rest = [p async for p in c2.runs.join_stream(thread_id, run["run_id"], last_event_id=seen[-1].id)]
    full = [p async for p in c1.runs.join_stream(thread_id, run["run_id"])]
    assert [p.id for p in seen + rest] == [p.id for p in full]
    assert rest and rest[-1].data["steps"] == list(range(1, 11))


async def test_v2_events_resume_on_another_api_replica():
    async with http(API1) as h1, http(API2) as h2:
        thread_id = str((await client(API1).threads.create())["thread_id"])
        started = (await h1.post(f"/threads/{thread_id}/commands", json={
            "id": 1, "method": "run.start", "params": {"assistant_id": G, "input": user("SLOW")},
        })).json()
        assert started["type"] == "success"
        first = await v2_events(h1, thread_id, ["values", "lifecycle"], stop_after=4)
        rest = await v2_events(h2, thread_id, ["values", "lifecycle"], since=first[-1]["seq"])
        seqs = [e["seq"] for e in first + rest]
        assert seqs == sorted(set(seqs))  # no gaps in order, no duplicates
        assert rest[-1]["params"]["data"]["event"] == "completed"


async def test_killed_worker_run_is_resumed_by_the_other():
    c = client()
    thread_id = (await c.threads.create())["thread_id"]
    run = await c.runs.create(thread_id, G, input=user("SLOW"))
    holder = await running_holder(run["run_id"])
    await asyncio.sleep(2.5)  # a couple of checkpointed steps
    compose("kill", "-s", "SIGKILL", holder)
    await c.runs.join(thread_id, run["run_id"])
    row = run_row(run["run_id"])
    assert row["status"] == "success" and row["attempt"] == 2
    assert (await c.threads.get_state(thread_id))["values"]["steps"] == list(range(1, 11))


async def test_stopped_worker_hands_its_run_back():
    c = client()
    thread_id = (await c.threads.create())["thread_id"]
    run = await c.runs.create(thread_id, G, input=user("SLOW"))
    holder = await running_holder(run["run_id"])
    await asyncio.sleep(1.5)
    started = time.time()
    compose("stop", holder)  # SIGTERM: drain for ~1s, then hand the run back
    assert time.time() - started < 12
    row = await wait_until(lambda: asyncio.to_thread(lambda: (r := run_row(run["run_id"]))["attempt"] == 2 and r), timeout=10)
    assert row["status"] in ("running", "success")  # picked up without waiting for the lease
    assert "Handed 1 unfinished run(s) back" in compose("logs", holder)
    await c.runs.join(thread_id, run["run_id"])
    assert (await c.threads.get_state(thread_id))["values"]["steps"] == list(range(1, 11))


async def test_enqueued_runs_on_one_thread_stay_in_order():
    c = client()
    thread_id = (await c.threads.create())["thread_id"]
    runs = [await c.runs.create(thread_id, G, input=user(f"hi {i}")) for i in range(20)]
    await c.runs.join(thread_id, runs[-1]["run_id"])
    for r in runs:
        await c.runs.join(thread_id, r["run_id"])
    humans = [m["content"] for m in (await c.threads.get_state(thread_id))["values"]["messages"] if m["type"] == "human"]
    assert humans == [f"hi {i}" for i in range(20)]


async def test_many_threads_run_once_each():
    c = client()
    threads = [(await c.threads.create())["thread_id"] for _ in range(30)]
    runs = await asyncio.gather(*(c.runs.create(t, G, input=user("hi")) for t in threads))
    await asyncio.gather(*(c.runs.join(t, r["run_id"]) for t, r in zip(threads, runs)))
    rows = [run_row(r["run_id"]) for r in runs]
    assert {(r["status"], r["attempt"]) for r in rows} == {("success", 1)}


async def test_cancel_through_either_api_reaches_the_worker():
    for api in (API1, API2):
        c = client(api)
        thread_id = (await c.threads.create())["thread_id"]
        run = await client(API1).runs.create(thread_id, G, input=user("SLOW"))
        await running_holder(run["run_id"])
        started = time.time()
        await c.runs.cancel(thread_id, run["run_id"], wait=True)
        assert time.time() - started < 5
        assert run_row(run["run_id"])["status"] == "interrupted"


async def test_a2a_tasks_across_replicas():
    a2a = "/a2a/8c7677b4-3ef8-54b0-8846-c6ca0bd4124f"  # the default assistant of graph "t"

    async def rpc(url, method, **params):
        async with http(url) as h:
            body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
            return (await h.post(a2a, json=body, headers={"accept": "application/json"})).json()

    def message(text):
        return {"role": "ROLE_USER", "messageId": f"m-{time.time_ns()}", "parts": [{"text": text}]}

    task = (await rpc(API1, "SendMessage", message=message("hi")))["result"]["task"]
    assert task["artifacts"][0]["parts"] == [{"kind": "text", "text": "PONG from the fake model"}]
    got = (await rpc(API2, "GetTask", id=task["id"]))["result"]
    assert got["status"]["state"] == "TASK_STATE_COMPLETED" and len(got["history"]) == 2

    async with http(LB) as h:  # streamed from whichever worker runs it
        body = {"jsonrpc": "2.0", "id": 1, "method": "SendStreamingMessage", "params": {"message": message("hi")}}
        async with h.stream("POST", a2a, json=body, headers={"accept": "text/event-stream"}) as resp:
            events = [json.loads(line[6:])["result"] async for line in resp.aiter_lines() if line.startswith("data: ")]
    assert events[-1]["status"]["state"] == "TASK_STATE_COMPLETED" and events[-1]["final"] is True

    slow = asyncio.ensure_future(rpc(API1, "SendMessage", message=message("SLOW")))  # blocks until the run ends

    async def working():
        tasks = (await rpc(API2, "ListTasks", status="TASK_STATE_WORKING"))["result"]["tasks"]
        return tasks[0]["id"] if tasks else None

    slow_id = await wait_until(working)
    canceled = (await rpc(API2, "CancelTask", id=slow_id))["result"]
    assert canceled["status"]["state"] == "TASK_STATE_CANCELED"
    await slow
    assert (await rpc(LB, "GetTask", id=slow_id))["result"]["status"]["state"] == "TASK_STATE_CANCELED"


async def test_redis_restart_mid_run():
    c = client()
    thread_id = (await c.threads.create())["thread_id"]
    run = await c.runs.create(thread_id, G, input=user("SLOW"))
    await running_holder(run["run_id"])
    compose("restart", "redis")
    await c.runs.join(thread_id, run["run_id"])
    assert run_row(run["run_id"])["status"] == "success"
    assert (await c.threads.get_state(thread_id))["values"]["steps"] == list(range(1, 11))
    # Streaming works again on a fresh run.
    events = [p.event async for p in c.runs.stream(thread_id, G, input=user("hi"))]
    assert "values" in events
