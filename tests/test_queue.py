"""Queue workers: claiming, per-thread ordering across workers, crash recovery, cancel, drain."""

import asyncio
import threading
from uuid import uuid4

import psycopg

from agent_server.queue.worker import QueueWorker
from conftest import PG_URI
from agent_server.storage.redis import CANCEL_CHANNEL, WAKE_KEY, cancel_key


def worker(stack, **overrides) -> QueueWorker:
    options = {"concurrency": 5, "lease_seconds": 30, "heartbeat_seconds": 0.2, "poll_seconds": 0.5}
    return QueueWorker(stack.db, stack.redis, stack.executor, **{**options, **overrides})


async def wait_status(stack, run_id, statuses, timeout=15.0):
    statuses = {statuses} if isinstance(statuses, str) else set(statuses)
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        row = await stack.db.get_run_by_id(run_id)
        if row is not None and row["status"] in statuses:
            return row
        await asyncio.sleep(0.05)
    raise AssertionError(f"run {run_id} never reached {statuses}: {await stack.db.get_run_by_id(run_id)}")


async def wait_steps(stack, thread_id, n, timeout=15.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        state = await stack.checkpointer.aget_tuple({"configurable": {"thread_id": str(thread_id)}})
        if state and len(state.checkpoint["channel_values"].get("steps") or []) >= n:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"never reached {n} steps")


async def test_executes_runs_created_before_and_after_start(stack):
    before = [await stack.new_run() for _ in range(3)]
    w = worker(stack)
    await w.start()
    try:
        after = await stack.new_run()
        await stack.redis.lpush(WAKE_KEY, 1)
        for run in [*before, after]:
            row = await wait_status(stack, run["run_id"], "success")
            assert row["attempt"] == 1
    finally:
        await w.stop(0)


async def test_two_workers_keep_thread_order(stack):
    thread_id = uuid4()
    runs = [await stack.new_run(f"hi {i}", thread_id=thread_id) for i in range(10)]
    workers = [worker(stack), worker(stack)]
    for w in workers:
        await w.start()
    try:
        await wait_status(stack, runs[-1]["run_id"], "success", timeout=30)
        rows = [await stack.db.get_run_by_id(r["run_id"]) for r in runs]
        assert all(r["status"] == "success" for r in rows)
        values = (await stack.db.get_thread(thread_id))["state_values"]
        humans = [m["content"] for m in values["messages"] if m["type"] == "human"]
        assert humans == [f"hi {i}" for i in range(10)]
        finished = [r["updated_at"] for r in rows]
        assert finished == sorted(finished)
    finally:
        for w in workers:
            await w.stop(0)


async def test_many_threads_spread_across_workers_without_duplicates(stack):
    runs = [await stack.new_run() for _ in range(20)]
    workers = [worker(stack, concurrency=3), worker(stack, concurrency=3)]
    for w in workers:
        await w.start()
    try:
        rows = [await wait_status(stack, r["run_id"], "success", timeout=30) for r in runs]
        assert {r["attempt"] for r in rows} == {1}
    finally:
        for w in workers:
            await w.stop(0)


async def test_crashed_worker_run_is_resumed_by_another(stack):
    run = await stack.new_run("SLOW")
    first = worker(stack)
    await first.start()
    await wait_steps(stack, run["thread_id"], 2)
    await first.stop(0, release=False)  # like SIGKILL: the run stays 'running' under first's lease
    assert (await stack.db.get_run_by_id(run["run_id"]))["status"] == "running"
    async with stack.db.pool.connection() as conn:
        await conn.execute("UPDATE runs SET lease_until = now() - interval '1 second' WHERE run_id = %s", (run["run_id"],))

    second = worker(stack)
    await second.start()
    try:
        row = await wait_status(stack, run["run_id"], "success", timeout=30)
        assert row["attempt"] == 2
        steps = (await stack.db.get_thread(run["thread_id"]))["state_values"]["steps"]
        assert steps == list(range(1, 11))
    finally:
        await second.stop(0)


async def test_live_worker_keeps_its_lease(stack):
    run = await stack.new_run("SLOW")
    w = worker(stack, lease_seconds=1, heartbeat_seconds=0.2)
    await w.start()
    try:
        row = await wait_status(stack, run["run_id"], "success", timeout=30)
        assert row["attempt"] == 1  # never reaped while heartbeating
    finally:
        await w.stop(0)


async def test_lease_holds_while_the_graph_blocks_the_event_loop(stack):
    run = await stack.new_run("BLOCK")  # 2.5 s of sync code: no coroutine on the loop runs
    w = worker(stack, lease_seconds=1, heartbeat_seconds=0.2)
    lapsed, done = [], threading.Event()

    def watch():  # its own thread and connection: the test's loop is blocked too
        with psycopg.connect(PG_URI, autocommit=True) as conn:
            while not done.wait(0.1):
                status, expired = conn.execute(
                    "SELECT status, lease_until < now() FROM runs WHERE run_id = %s", (run["run_id"],)
                ).fetchone()
                if status == "running" and expired:
                    lapsed.append(True)

    watcher = threading.Thread(target=watch)
    watcher.start()
    await w.start()
    try:
        row = await wait_status(stack, run["run_id"], "success", timeout=30)
    finally:
        done.set()
        watcher.join()
        await w.stop(0)
    assert lapsed == [] and row["attempt"] == 1


async def test_cancel_over_pubsub(stack):
    run = await stack.new_run("SLOW")
    w = worker(stack)
    await w.start()
    try:
        await wait_steps(stack, run["thread_id"], 1)
        await stack.redis.set(cancel_key(run["run_id"]), "interrupt", ex=60)
        await stack.redis.publish(CANCEL_CHANNEL, str(run["run_id"]))
        row = await wait_status(stack, run["run_id"], "interrupted", timeout=5)
        assert row["worker_id"] is None
    finally:
        await w.stop(0)


async def test_cancel_key_set_before_claim(stack):
    run = await stack.new_run("SLOW")
    await stack.redis.set(cancel_key(run["run_id"]), "interrupt", ex=60)
    w = worker(stack)
    await w.start()
    try:
        await wait_status(stack, run["run_id"], "interrupted", timeout=5)
        state = await stack.checkpointer.aget_tuple({"configurable": {"thread_id": str(run["thread_id"])}})
        assert state is None  # never executed
    finally:
        await w.stop(0)


async def test_cancel_found_by_heartbeat_when_pubsub_missed(stack):
    run = await stack.new_run("SLOW")
    w = worker(stack)
    await w.start()
    try:
        await wait_steps(stack, run["thread_id"], 1)
        await stack.redis.set(cancel_key(run["run_id"]), "interrupt", ex=60)  # no PUBLISH
        await wait_status(stack, run["run_id"], "interrupted", timeout=5)
    finally:
        await w.stop(0)


async def test_stop_releases_unfinished_runs(stack):
    run = await stack.new_run("SLOW")
    w = worker(stack)
    await w.start()
    await wait_steps(stack, run["thread_id"], 1)
    await stack.redis.delete(WAKE_KEY)
    await w.stop(0)
    row = await stack.db.get_run_by_id(run["run_id"])
    assert row["status"] == "pending" and row["worker_id"] is None
    assert await stack.redis.llen(WAKE_KEY) >= 1


async def test_stop_waits_for_runs_within_grace(stack):
    run = await stack.new_run("hi")
    w = worker(stack)
    await w.start()
    await wait_status(stack, run["run_id"], ("running", "success"))
    await w.stop(10)
    assert (await stack.db.get_run_by_id(run["run_id"]))["status"] == "success"


async def test_fail_expired_when_resume_disabled(stack):
    run = await stack.new_run("SLOW")
    await stack.db.claim_run("dead-worker", 30)
    async with stack.db.pool.connection() as conn:
        await conn.execute("UPDATE runs SET lease_until = now() - interval '1 second' WHERE run_id = %s", (run["run_id"],))
    w = worker(stack, resume_interrupted=False)
    await w.start()
    try:
        row = await wait_status(stack, run["run_id"], "error", timeout=5)
        assert row["error"]["error"] == "ServerRestart"
        assert (await stack.db.get_thread(run["thread_id"]))["status"] == "error"
    finally:
        await w.stop(0)
