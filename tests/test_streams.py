"""Redis-backed event logs: per-run (legacy SSE) and per-thread (protocol v2)."""

import asyncio
import json
from uuid import uuid4

import pytest

from agent_server.wire.protocol import Filter
from agent_server.storage.streams import RunEvents, ThreadEvents


async def collect(agen, limit=None, timeout=5.0):
    out = []

    async def run():
        async for item in agen:
            out.append(item)
            if limit is not None and len(out) >= limit:
                return

    await asyncio.wait_for(run(), timeout)
    return out


async def never_done():
    return False


# -- run events -------------------------------------------------------------------


async def test_run_events_replay_and_end(redis):
    events, run_id = RunEvents(redis, 60), uuid4()
    await events.publish(run_id, "metadata", {"run_id": str(run_id)})
    await events.publish(run_id, "values", {"x": 1})
    await events.close(run_id)
    items = await collect(events.subscribe(run_id, None, never_done))
    assert [(e, json.loads(d)) for _, e, d in items] == [("metadata", {"run_id": str(run_id)}), ("values", {"x": 1})]
    assert await redis.ttl(events.key(run_id)) > 0


async def test_run_events_resume_after_id(redis):
    events, run_id = RunEvents(redis, 60), uuid4()
    for i in range(3):
        await events.publish(run_id, "values", {"i": i})
    await events.close(run_id)
    first = await collect(events.subscribe(run_id, None, never_done))
    resumed = await collect(events.subscribe(run_id, first[0][0], never_done))
    assert [json.loads(d)["i"] for _, _, d in resumed] == [1, 2]
    # "-" and unknown ids replay everything
    assert len(await collect(events.subscribe(run_id, "-", never_done))) == 3
    assert len(await collect(events.subscribe(run_id, "17", never_done))) == 3


async def test_run_events_live_follow(redis):
    events, run_id = RunEvents(redis, 60), uuid4()

    async def produce():
        await asyncio.sleep(0.2)
        await events.publish(run_id, "values", {"late": True})
        await events.close(run_id)

    producer = asyncio.create_task(produce())
    items = await collect(events.subscribe(run_id, None, never_done, block_ms=100))
    await producer
    data = [json.loads(i[2]) for i in items if i is not None]
    assert data == [{"late": True}]
    assert None in items  # heartbeats while waiting


async def test_run_events_orphan_subscriber_ends_when_done(redis):
    events, run_id = RunEvents(redis, 60), uuid4()

    async def done():
        return True

    items = await collect(events.subscribe(run_id, None, done, block_ms=100))
    assert [i for i in items if i is not None] == []


async def test_run_events_entries(redis):
    events, run_id = RunEvents(redis, 60), uuid4()
    await events.publish(run_id, "values", {"a": 1})
    await events.close(run_id)
    assert [(e, json.loads(d)) for _, e, d in await events.entries(run_id)] == [("values", {"a": 1})]


# -- thread events ------------------------------------------------------------------


def parse(item):
    return json.loads(item.payload)


async def test_thread_events_seq_matches_envelope(redis):
    log, thread_id, run_id = ThreadEvents(redis, 60), uuid4(), str(uuid4())
    seqs = [await log.append(thread_id, run_id, "values", [], {"i": i}) for i in range(3)]
    assert seqs == sorted(seqs) and len(set(seqs)) == 3 and seqs[0] > 1_000_000_000_000_000
    items = await collect(log.subscribe(thread_id, Filter(frozenset({"values"})), None), limit=3)
    envelopes = [parse(i) for i in items]
    assert [e["seq"] for e in envelopes] == seqs
    assert envelopes[0] == {
        "type": "event",
        "event_id": f"{run_id}:{seqs[0]}",
        "seq": seqs[0],
        "method": "values",
        "params": envelopes[0]["params"],
    }
    assert envelopes[1]["params"]["data"] == {"i": 1} and envelopes[1]["params"]["namespace"] == []
    assert await log.last_seq(thread_id) == seqs[-1]


async def test_thread_events_since_and_filters(redis):
    log, thread_id, run_id = ThreadEvents(redis, 60), uuid4(), "r"
    s1 = await log.append(thread_id, run_id, "values", [], {"i": 1})
    await log.append(thread_id, run_id, "messages", ["tools:1"], {"event": "message-start"}, node="model")
    await log.append(thread_id, run_id, "input.requested", [], {"interrupt_id": "x"})
    items = await collect(log.subscribe(thread_id, Filter(frozenset({"messages", "input"})), s1), limit=2)
    assert [i.method for i in items] == ["messages", "input.requested"]
    assert parse(items[0])["params"]["node"] == "model"
    only_root = Filter(frozenset({"messages", "values"}), namespaces=((),), depth=0)
    items = await collect(log.subscribe(thread_id, only_root, None), limit=1)
    assert [i.method for i in items] == ["values"]


async def test_thread_events_live_and_heartbeat(redis):
    log, thread_id = ThreadEvents(redis, 60), uuid4()

    async def produce():
        await asyncio.sleep(0.25)
        await log.append(thread_id, "r", "lifecycle", [], {"event": "completed"})

    producer = asyncio.create_task(produce())
    items = []
    async for item in log.subscribe(thread_id, Filter(frozenset({"lifecycle"})), None, block_ms=100):
        items.append(item)
        if item is not None:
            break
    await producer
    assert items[0] is None and items[-1].method == "lifecycle"  # heartbeats, then the live event


async def test_thread_events_drop_run_and_delete(redis):
    log, thread_id = ThreadEvents(redis, 60), uuid4()
    await log.append(thread_id, "keep", "values", [], {})
    await log.append(thread_id, "drop", "values", [], {})
    await log.drop_run(thread_id, "drop")
    items = await collect(log.subscribe(thread_id, Filter(frozenset({"values"})), None), limit=1)
    assert [parse(i)["event_id"].split(":")[0] for i in items] == ["keep"]
    assert await redis.xlen(log.key(thread_id)) == 1
    await log.delete(thread_id)
    assert await redis.exists(log.key(thread_id), log.seq_key(thread_id)) == 0


async def test_thread_events_seq_survives_flush(redis):
    log, thread_id = ThreadEvents(redis, 60), uuid4()
    before = await log.append(thread_id, "r", "values", [], {})
    await redis.flushdb()
    after = await log.append(thread_id, "r", "values", [], {})
    assert after > before


@pytest.mark.parametrize("since", [None, 0])
async def test_thread_events_empty_last_seq(redis, since):
    assert await ThreadEvents(redis, 60).last_seq(uuid4()) == 0
