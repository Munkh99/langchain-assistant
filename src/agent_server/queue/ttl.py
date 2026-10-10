"""Thread TTL sweeper (langgraph.json ``checkpointer.ttl``, strategy ``delete``).

Runs on queue workers. Every sweep deletes up to ``limit`` expired threads that
have no run in flight, with their runs, checkpoints and event log. Several
workers can sweep at once: each expired thread is claimed by exactly one.
Store items expire through the store's own sweeper (``store.ttl``).
"""

import asyncio
import logging

from langgraph.checkpoint.base import BaseCheckpointSaver
from redis.exceptions import RedisError

from ..storage.db import Database
from ..storage.streams import ThreadEvents

logger = logging.getLogger("agent_server.ttl")


class ThreadSweeper:
    def __init__(
        self,
        db: Database,
        checkpointer: BaseCheckpointSaver,
        thread_events: ThreadEvents,
        *,
        interval_minutes: float,
        limit: int,
    ):
        self.db = db
        self.checkpointer = checkpointer
        self.thread_events = thread_events
        self.interval_minutes = interval_minutes
        self.limit = limit
        self._task: asyncio.Task | None = None

    async def sweep_once(self) -> int:
        thread_ids = await self.db.delete_expired_threads(self.limit)
        for thread_id in thread_ids:
            await self.checkpointer.adelete_thread(str(thread_id))
            try:
                await self.thread_events.delete(thread_id)
            except RedisError as exc:  # expires on its own
                logger.warning("Could not delete the event log of thread %s: %s", thread_id, exc)
        if thread_ids:
            logger.info("Deleted %d expired thread(s)", len(thread_ids))
        return len(thread_ids)

    async def _sweep_forever(self) -> None:
        while True:
            try:
                await self.sweep_once()
            except Exception:  # noqa: BLE001 - next sweep retries
                logger.exception("Thread TTL sweep failed")
            await asyncio.sleep(self.interval_minutes * 60)

    def start(self) -> None:
        self._task = asyncio.create_task(self._sweep_forever(), name="thread-ttl-sweeper")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
