"""Thread and store TTLs (langgraph.json `checkpointer.ttl` / `store.ttl`, or per request)."""

import asyncio
from uuid import uuid4

from agent_server.queue.ttl import ThreadSweeper


async def finished_run(stack, thread_id):
    await stack.new_run("hi", thread_id=thread_id)
    claimed = await stack.db.claim_run("w1", 30)
    await stack.executor.execute(claimed, "w1", lambda: None)


async def test_sweep_deletes_expired_threads_with_their_checkpoints(stack):
    expired, kept, busy = uuid4(), uuid4(), uuid4()
    await stack.db.create_thread(expired, {}, "raise", ttl_minutes=0.001)
    await stack.db.create_thread(kept, {}, "raise")  # no TTL configured: never expires
    await stack.db.create_thread(busy, {}, "raise", ttl_minutes=0.001)
    for thread_id in (expired, kept):
        await finished_run(stack, thread_id)
    await stack.new_run("hi", thread_id=busy)  # still pending: not swept from under its run
    await asyncio.sleep(0.2)

    sweeper = ThreadSweeper(stack.db, stack.checkpointer, stack.thread_events, interval_minutes=5, limit=100)
    assert await sweeper.sweep_once() == 1

    def checkpoint(thread_id):
        return stack.checkpointer.aget_tuple({"configurable": {"thread_id": str(thread_id)}})

    assert await stack.db.get_thread(expired) is None and await checkpoint(expired) is None
    assert not await stack.redis.exists(f"agent:thread:{expired}:events")
    assert await stack.db.get_thread(kept) is not None and await checkpoint(kept) is not None
    assert await stack.db.get_thread(busy) is not None
