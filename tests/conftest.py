"""Shared fixtures. Integration tests need the services in tests/compose.yml:

    docker compose -f tests/compose.yml up -d --wait
"""

import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

from agent_server.storage.db import Database
from agent_server.storage.redis import create_redis

PG_URI = os.getenv("TEST_DATABASE_URI", "postgresql://test:test@localhost:55432/test")
REDIS_URI = os.getenv("TEST_REDIS_URI", "redis://localhost:56379/0")
GRAPHS_DIR = Path(__file__).parent / "graphs"
TEST_GRAPHS = {"t": "./test_graph.py:graph"}

os.environ.setdefault("SLOW_STEP_SECONDS", "0.3")


@pytest_asyncio.fixture
async def db():
    database = Database(PG_URI, 10)
    await database.open()
    async with database.setup_lock():
        await database.migrate()
    async with database.pool.connection() as conn:
        await conn.execute("TRUNCATE runs, threads, assistants CASCADE")
        for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
            await conn.execute(
                f"DO $$ BEGIN IF to_regclass('{table}') IS NOT NULL THEN EXECUTE 'TRUNCATE {table}'; END IF; END $$"
            )
    yield database
    await database.close()


@pytest_asyncio.fixture
async def redis():
    client = create_redis(REDIS_URI, 50)
    await client.flushdb()
    yield client
    await client.aclose()


class Stack:
    """Everything a queue worker needs, wired to the test graph."""

    def __init__(self, db, redis, checkpointer, store, graphs, run_events, thread_events, executor):
        self.db, self.redis = db, redis
        self.checkpointer, self.store, self.graphs = checkpointer, store, graphs
        self.run_events, self.thread_events, self.executor = run_events, thread_events, executor

    async def new_run(self, text: str = "hi", *, thread_id: UUID | None = None, **kwargs) -> dict:
        thread_id = thread_id or uuid4()
        await self.db.create_thread(thread_id, {}, "do_nothing")
        run_kwargs = {
            "input": {"messages": [{"role": "user", "content": text}]},
            "command": None,
            "config": {},
            "context": {},
            "stream_mode": ["values"],
            "protocol": "v1",
            **kwargs,
        }
        return await self.db.create_run(uuid4(), thread_id, ASSISTANT_ID, {}, run_kwargs, "enqueue", graph_id="t")


ASSISTANT_ID = UUID("00000000-0000-0000-0000-00000000000a")


@pytest_asyncio.fixture
async def stack(db, redis):
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from langgraph.store.postgres.aio import AsyncPostgresStore

    from agent_server.queue.executor import Executor
    from agent_server.graphs import GraphRegistry
    from agent_server.storage.streams import RunEvents, ThreadEvents

    checkpointer = AsyncPostgresSaver(db.pool)
    store = AsyncPostgresStore(db.pool)
    async with db.setup_lock():
        await checkpointer.setup()
        await store.setup()
    graphs = GraphRegistry(TEST_GRAPHS, GRAPHS_DIR, checkpointer, store)
    graphs.load_all()
    await db.upsert_system_assistant(ASSISTANT_ID, "t")
    run_events, thread_events = RunEvents(redis, 60), ThreadEvents(redis, 60)
    executor = Executor(db, graphs, run_events, thread_events)
    return Stack(db, redis, checkpointer, store, graphs, run_events, thread_events, executor)


@pytest.fixture
def anyio_backend():
    return "asyncio"
