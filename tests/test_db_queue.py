"""Postgres run-queue semantics: claims, per-thread exclusion, leases, fencing."""

import asyncio
from uuid import uuid4

from conftest import ASSISTANT_ID


async def make_run(db, thread_id=None, status_after=None):
    thread_id = thread_id or uuid4()
    await db.create_thread(thread_id, {}, "do_nothing")
    run = await db.create_run(uuid4(), thread_id, ASSISTANT_ID, {}, {"input": None}, "enqueue", graph_id="t")
    return run


async def set_lease(db, run_id, sql_expr):
    async with db.pool.connection() as conn:
        await conn.execute(f"UPDATE runs SET lease_until = {sql_expr} WHERE run_id = %s", (run_id,))


async def test_create_run_marks_thread_busy(db):
    run = await make_run(db)
    thread = await db.get_thread(run["thread_id"])
    assert run["status"] == "pending" and run["attempt"] == 0
    assert thread["status"] == "busy" and thread["metadata"]["graph_id"] == "t"
    assert thread["metadata"]["assistant_id"] == str(ASSISTANT_ID)


async def test_claim_is_fifo_and_sets_lease(db):
    first = await make_run(db)
    await make_run(db)
    claimed = await db.claim_run("w1", 30)
    assert claimed["run_id"] == first["run_id"]
    assert claimed["status"] == "running" and claimed["worker_id"] == "w1" and claimed["attempt"] == 1
    assert claimed["lease_until"] is not None


async def test_one_running_run_per_thread(db):
    a = await make_run(db)
    b = await make_run(db, thread_id=a["thread_id"])
    other = await make_run(db)
    assert (await db.claim_run("w1", 30))["run_id"] == a["run_id"]
    # b is blocked behind a on the same thread; the other thread's run is next.
    assert (await db.claim_run("w2", 30))["run_id"] == other["run_id"]
    assert await db.claim_run("w3", 30) is None
    assert await db.finish_run(a["run_id"], "w1", "success", None)
    assert (await db.claim_run("w3", 30))["run_id"] == b["run_id"]


async def test_concurrent_claims_on_one_thread_yield_one_run(db):
    first = await make_run(db)
    for _ in range(4):
        await make_run(db, thread_id=first["thread_id"])
    claims = await asyncio.gather(*(db.claim_run(f"w{i}", 30) for i in range(5)))
    claimed = [c for c in claims if c is not None]
    assert [c["run_id"] for c in claimed] == [first["run_id"]]


async def test_concurrent_claims_across_threads_never_duplicate(db):
    runs = [await make_run(db) for _ in range(20)]
    claims = await asyncio.gather(*(db.claim_run(f"w{i}", 30) for i in range(30)))
    claimed = [c["run_id"] for c in claims if c is not None]
    assert sorted(claimed) == sorted(r["run_id"] for r in runs)


async def test_heartbeat_extends_only_own_runs(db):
    a, b = await make_run(db), await make_run(db)
    await db.claim_run("w1", 30)
    await db.claim_run("w2", 30)
    await set_lease(db, a["run_id"], "now() - interval '1 second'")
    await set_lease(db, b["run_id"], "now() - interval '1 second'")
    await db.heartbeat("w1", 30, [a["run_id"], b["run_id"]])  # b is not w1's
    reaped = await db.reap_expired()
    assert [r["run_id"] for r in reaped] == [b["run_id"]]


async def test_reap_expired_requeues_and_treats_null_lease_as_expired(db):
    a, b = await make_run(db), await make_run(db)
    await db.claim_run("w1", 30)
    await db.claim_run("w1", 30)
    await set_lease(db, a["run_id"], "now() - interval '1 second'")
    await set_lease(db, b["run_id"], "NULL")  # a 'running' row written before leases existed
    reaped = {r["run_id"] for r in await db.reap_expired()}
    assert reaped == {a["run_id"], b["run_id"]}
    for run_id in reaped:
        row = await db.get_run_by_id(run_id)
        assert row["status"] == "pending" and row["worker_id"] is None
    reclaimed = await db.claim_run("w2", 30)
    assert reclaimed["attempt"] == 2


async def test_fail_expired_marks_error(db):
    a = await make_run(db)
    await db.claim_run("w1", 30)
    await set_lease(db, a["run_id"], "now() - interval '1 second'")
    failed = await db.fail_expired({"error": "ServerRestart", "message": "x"})
    assert [r["run_id"] for r in failed] == [a["run_id"]]
    row = await db.get_run_by_id(a["run_id"])
    assert row["status"] == "error" and row["error"]["error"] == "ServerRestart"


async def test_finish_run_is_fenced_by_worker(db):
    a = await make_run(db)
    await db.claim_run("w1", 30)
    await set_lease(db, a["run_id"], "now() - interval '1 second'")
    await db.reap_expired()
    await db.claim_run("w2", 30)
    assert not await db.finish_run(a["run_id"], "w1", "success", None)  # w1 lost the lease
    assert (await db.get_run_by_id(a["run_id"]))["status"] == "running"
    assert await db.finish_run(a["run_id"], "w2", "success", None)
    row = await db.get_run_by_id(a["run_id"])
    assert row["status"] == "success" and row["worker_id"] is None and row["lease_until"] is None


async def test_release_runs_returns_them_to_pending(db):
    a = await make_run(db)
    await db.claim_run("w1", 30)
    await db.release_runs("w2", [a["run_id"]])  # not the owner: no effect
    assert (await db.get_run_by_id(a["run_id"]))["status"] == "running"
    await db.release_runs("w1", [a["run_id"]])
    row = await db.get_run_by_id(a["run_id"])
    assert row["status"] == "pending" and row["worker_id"] is None


async def test_cancel_and_delete_pending_only_touch_pending(db):
    a, b = await make_run(db), await make_run(db)
    await db.claim_run("w1", 30)  # claims a
    assert await db.cancel_pending(a["run_id"]) is None
    assert (await db.cancel_pending(b["run_id"]))["status"] == "interrupted"
    c = await make_run(db)
    assert (await db.delete_pending(c["run_id"]))["run_id"] == c["run_id"]
    assert await db.get_run_by_id(c["run_id"]) is None
    assert await db.delete_pending(a["run_id"]) is None


async def test_migrate_is_idempotent_and_safe_concurrently(db):
    from agent_server.storage.db import Database
    from conftest import PG_URI

    others = [Database(PG_URI, 2) for _ in range(3)]
    for other in others:
        await other.open()

    async def migrate(database):
        async with database.setup_lock():
            await database.migrate()

    await asyncio.gather(*(migrate(o) for o in others))
    for other in others:
        await other.close()
