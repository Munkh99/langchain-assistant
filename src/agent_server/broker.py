"""In-process event broker so any number of clients can follow (or rejoin) a run."""

import asyncio
import time
from collections.abc import AsyncIterator
from uuid import UUID

from . import serde

Event = tuple[int, str, bytes]  # (sequence id, event name, JSON payload)


class RunStream:
    def __init__(self) -> None:
        self.events: list[Event] = []
        self.done = False
        self.finished_at: float | None = None
        self._changed = asyncio.Condition()

    async def publish(self, event: str, data: object) -> None:
        async with self._changed:
            self.events.append((len(self.events), event, serde.dumpb(data)))
            self._changed.notify_all()

    async def close(self) -> None:
        async with self._changed:
            self.done = True
            self.finished_at = time.monotonic()
            self._changed.notify_all()

    async def subscribe(self, after: int = -1, heartbeat: float = 5.0) -> AsyncIterator[Event | None]:
        """Yield events with a sequence id greater than ``after``, until the run ends.

        Yields ``None`` every ``heartbeat`` seconds of silence so callers can keep
        the HTTP connection alive.
        """
        index = after + 1
        while True:
            async with self._changed:
                if index >= len(self.events) and not self.done:
                    try:
                        await asyncio.wait_for(self._changed.wait(), heartbeat)
                    except TimeoutError:
                        pass
                pending = self.events[index:]
                finished = self.done
            if not pending and not finished:
                yield None
                continue
            for item in pending:
                yield item
            index += len(pending)
            if finished and index >= len(self.events):
                return


class Broker:
    def __init__(self, retention_seconds: int):
        self._streams: dict[UUID, RunStream] = {}
        self._retention = retention_seconds

    def open(self, run_id: UUID) -> RunStream:
        self._gc()
        stream = self._streams[run_id] = RunStream()
        return stream

    def get(self, run_id: UUID) -> RunStream | None:
        return self._streams.get(run_id)

    def _gc(self) -> None:
        now = time.monotonic()
        expired = [
            run_id
            for run_id, stream in self._streams.items()
            if stream.finished_at is not None and now - stream.finished_at > self._retention
        ]
        for run_id in expired:
            del self._streams[run_id]
