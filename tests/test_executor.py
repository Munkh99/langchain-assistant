"""Executing a claimed run: status, thread sync, event streams, cancellation, fencing."""

import asyncio
import json
from uuid import uuid4

import pytest

from agent_server.queue.executor import Executor
from agent_server.wire.protocol import Filter


def no_cancel():
    return None


async def claim(stack, text="hi", **kwargs):
    run = await stack.new_run(text, **kwargs)
    claimed = await stack.db.claim_run("w1", 30)
    assert claimed["run_id"] == run["run_id"]
    return claimed


async def thread_methods(stack, thread_id, channels=("lifecycle", "messages", "values", "input")):
    log = stack.thread_events
    items = []
    async for item in log.subscribe(thread_id, Filter(frozenset(channels)), None, block_ms=50):
        if item is None:
            break
        items.append(item)
    return items


async def wait_for_steps(stack, thread_id, n):
    for _ in range(100):
        state = await stack.graphs.checkpointer.aget_tuple({"configurable": {"thread_id": str(thread_id)}})
        if state and len(state.checkpoint["channel_values"].get("steps") or []) >= n:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"never reached {n} steps")


async def test_success_updates_run_thread_and_stream(stack):
    run = await claim(stack, "hi", stream_mode=["values", "messages-tuple"])
    await stack.executor.execute(run, "w1", no_cancel)
    row = await stack.db.get_run_by_id(run["run_id"])
    thread = await stack.db.get_thread(run["thread_id"])
    assert row["status"] == "success" and row["worker_id"] is None
    assert thread["status"] == "idle" and "PONG" in thread["state_values"]["messages"][-1]["content"]
    events = [e for _, e, _ in await stack.run_events.entries(run["run_id"])]
    assert events[0] == "metadata" and "values" in events and "messages" in events
    metadata = json.loads((await stack.run_events.entries(run["run_id"]))[0][2])
    assert metadata == {"run_id": str(run["run_id"]), "attempt": 1}


async def test_v2_run_writes_protocol_events(stack):
    run = await claim(stack, "hi", protocol="v2")
    await stack.executor.execute(run, "w1", no_cancel)
    items = await thread_methods(stack, run["thread_id"])
    lifecycle = [json.loads(i.payload)["params"]["data"]["event"] for i in items if i.method == "lifecycle"]
    assert lifecycle[0] == "started" and lifecycle[-1] == "completed"
    assert any(i.method == "messages" for i in items)
    assert await stack.run_events.entries(run["run_id"]) == [
        e for e in await stack.run_events.entries(run["run_id"]) if e[1] == "metadata"
    ]


async def test_interrupt_sets_thread_interrupted_and_emits_input_requested(stack):
    run = await claim(stack, "ASK", protocol="v2")
    await stack.executor.execute(run, "w1", no_cancel)
    thread = await stack.db.get_thread(run["thread_id"])
    assert thread["status"] == "interrupted" and thread["interrupts"]
    items = await thread_methods(stack, run["thread_id"])
    requested = [json.loads(i.payload)["params"]["data"] for i in items if i.method == "input.requested"]
    assert requested and requested[0]["payload"] == {"question": "approve?"}
    assert json.loads(items[-1].payload)["params"]["data"]["event"] == "interrupted"


async def test_error_is_recorded_and_streamed(stack):
    thread_id = uuid4()
    await stack.db.create_thread(thread_id, {}, "do_nothing")
    await stack.db.create_run(uuid4(), thread_id, uuid4(), {}, {"input": None}, "enqueue", graph_id="t")
    run = await stack.db.claim_run("w1", 30)
    await stack.executor.execute(run, "w1", no_cancel)
    row = await stack.db.get_run_by_id(run["run_id"])
    assert row["status"] == "error" and row["error"]["error"] == "LookupError"
    assert "error" in [e for _, e, _ in await stack.run_events.entries(run["run_id"])]
    assert (await stack.db.get_thread(thread_id))["status"] == "error"


@pytest.mark.parametrize("action", ["interrupt", "rollback"])
async def test_user_cancel(stack, action):
    run = await claim(stack, "SLOW")
    task = asyncio.create_task(stack.executor.execute(run, "w1", lambda: action))
    await wait_for_steps(stack, run["thread_id"], 1)
    task.cancel()
    await task  # a user cancel is handled, not re-raised
    row = await stack.db.get_run_by_id(run["run_id"])
    if action == "interrupt":
        assert row["status"] == "interrupted"
    else:
        assert row is None
        state = await stack.graphs.checkpointer.aget_tuple({"configurable": {"thread_id": str(run["thread_id"])}})
        assert state is None or state.metadata.get("run_id") != str(run["run_id"])
    assert (await stack.db.get_thread(run["thread_id"]))["status"] != "busy"
    # the stream is closed with the end marker
    assert (await stack.redis.xrange(stack.run_events.key(run["run_id"])))[-1][1][b"event"] == b"__end__"


async def test_precancelled_run_does_not_execute(stack):
    run = await claim(stack, "SLOW")
    await stack.executor.execute(run, "w1", lambda: "interrupt", precancelled=True)
    assert (await stack.db.get_run_by_id(run["run_id"]))["status"] == "interrupted"
    state = await stack.graphs.checkpointer.aget_tuple({"configurable": {"thread_id": str(run["thread_id"])}})
    assert state is None


async def test_shutdown_cancel_leaves_run_for_another_worker_and_resumes(stack):
    run = await claim(stack, "SLOW")
    task = asyncio.create_task(stack.executor.execute(run, "w1", no_cancel))
    await wait_for_steps(stack, run["thread_id"], 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    row = await stack.db.get_run_by_id(run["run_id"])
    assert row["status"] == "running"  # untouched: the worker releases it
    raw = await stack.redis.xrange(stack.run_events.key(run["run_id"]))
    assert b"__end__" not in [f[b"event"] for _, f in raw]

    await stack.db.release_runs("w1", [run["run_id"]])
    again = await stack.db.claim_run("w2", 30)
    assert again["attempt"] == 2
    await stack.executor.execute(again, "w2", no_cancel)
    state = (await stack.db.get_thread(run["thread_id"]))["state_values"]
    assert state["steps"] == list(range(1, 11))  # resumed, not restarted
    assert (await stack.db.get_run_by_id(run["run_id"]))["status"] == "success"


@pytest.mark.parametrize(("attempt", "status"), [(4, "success"), (5, "error")])
async def test_run_fails_once_its_retries_are_used_up(stack, attempt, status):
    # BG_JOB_MAX_RETRIES defaults to 3: the first attempt plus 3 retries run, a 5th doesn't.
    run = {**await claim(stack, "hi"), "attempt": attempt}
    await stack.executor.execute(run, "w1", no_cancel)
    row = await stack.db.get_run_by_id(run["run_id"])
    assert row["status"] == status
    values = (await stack.db.get_thread(run["thread_id"]))["state_values"] or {}
    replies = [m for m in values.get("messages", []) if m["type"] == "ai"]
    if status == "error":
        assert row["error"]["error"] == "RetriesExceeded" and replies == []
    else:
        assert len(replies) == 1


async def test_run_past_its_timeout_ends_as_timeout(stack):
    executor = Executor(stack.db, stack.graphs, stack.run_events, stack.thread_events, run_timeout_seconds=0.5)
    run = await claim(stack, "SLOW")  # 10 steps of 0.3 s
    started = asyncio.get_running_loop().time()
    await executor.execute(run, "w1", no_cancel)
    assert asyncio.get_running_loop().time() - started < 2
    row = await stack.db.get_run_by_id(run["run_id"])
    assert row["status"] == "timeout" and row["error"]["error"] == "TimeoutError"
    assert (await stack.db.get_thread(run["thread_id"]))["status"] == "error"
    items = await thread_methods(stack, run["thread_id"], ("lifecycle",))
    assert json.loads(items[-1].payload)["params"]["data"]["event"] == "failed"


async def test_thread_is_current_once_the_run_is_finished(stack, monkeypatch):
    # /wait and /join return as soon as the run stops running; the thread must be up to date by then.
    run = await claim(stack, "hi")
    seen = {}
    finish = stack.db.finish_run

    async def finish_and_look(*args, **kwargs):
        owned = await finish(*args, **kwargs)
        thread = await stack.db.get_thread(run["thread_id"])
        seen.update(status=thread["status"], values=thread["state_values"])
        return owned

    monkeypatch.setattr(stack.db, "finish_run", finish_and_look)
    await stack.executor.execute(run, "w1", no_cancel)
    assert seen["status"] == "idle"
    assert [m["type"] for m in (seen["values"] or {}).get("messages", [])] == ["human", "ai"]


async def test_lost_lease_does_not_overwrite_new_owner(stack):
    run = await claim(stack, "hi")
    async with stack.db.pool.connection() as conn:
        await conn.execute("UPDATE runs SET worker_id = 'w2' WHERE run_id = %s", (run["run_id"],))
    await stack.executor.execute(run, "w1", no_cancel)
    row = await stack.db.get_run_by_id(run["run_id"])
    assert row["status"] == "running" and row["worker_id"] == "w2"
    raw = await stack.redis.xrange(stack.run_events.key(run["run_id"]))
    assert b"__end__" not in [f[b"event"] for _, f in raw]


async def test_temporary_run_deletes_thread(stack):
    run = await claim(stack, "hi", temporary=True)
    await stack.executor.execute(run, "w1", no_cancel)
    assert await stack.db.get_thread(run["thread_id"]) is None
    values = [json.loads(d) for _, e, d in await stack.run_events.entries(run["run_id"]) if e == "values"]
    assert "PONG" in values[-1]["messages"][-1]["content"]


async def test_rollback_prefers_checkpointer_delete_for_runs(stack, monkeypatch):
    deleted = []

    async def delete_for_runs(run_ids):
        deleted.extend(run_ids)

    monkeypatch.setattr(stack.checkpointer, "adelete_for_runs", delete_for_runs)
    run = await claim(stack, "SLOW")
    task = asyncio.create_task(stack.executor.execute(run, "w1", lambda: "rollback"))
    await wait_for_steps(stack, run["thread_id"], 1)
    task.cancel()
    await task
    assert deleted == [str(run["run_id"])]
    assert await stack.db.get_run_by_id(run["run_id"]) is None
