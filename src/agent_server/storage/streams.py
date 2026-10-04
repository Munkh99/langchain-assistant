"""Replayable event logs in Redis Streams, shared by every API server and worker.

- ``RunEvents``: one stream per run, for the legacy ``/runs/stream`` API. Entry
  ids double as SSE ids, so ``Last-Event-ID`` resumes on any API replica.
- ``ThreadEvents``: one stream per thread, for the event streaming protocol
  (v2). Entries carry a thread-wide integer ``seq`` so clients resume with
  ``since``.

Both are ephemeral (length-capped, with TTLs). Durable state is in Postgres.
"""

import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from redis.asyncio import Redis

from ..wire import serde
from ..wire.protocol import Filter

END = "__end__"  # internal marker: the run finished; never sent to clients
MAX_EVENTS_PER_RUN = 50_000
MAX_EVENTS_PER_THREAD = 20_000
# Unfinished runs keep their stream this long, in case a worker dies without closing it.
OPEN_RUN_TTL_SECONDS = 24 * 3600
_STREAM_ID = re.compile(r"\d+-\d+")

RunEvent = tuple[str, str, bytes]  # (entry id, event name, JSON payload)


class RunEvents:
    def __init__(self, redis: Redis, retention_seconds: int):
        self.redis = redis
        self.retention = retention_seconds

    @staticmethod
    def key(run_id: UUID | str) -> str:
        return f"agent:run:{run_id}"

    async def publish(self, run_id: UUID, event: str, data: Any) -> None:
        key = self.key(run_id)
        async with self.redis.pipeline(transaction=False) as pipe:
            pipe.xadd(key, {"event": event, "data": serde.dumpb(data)}, maxlen=MAX_EVENTS_PER_RUN, approximate=True)
            pipe.expire(key, OPEN_RUN_TTL_SECONDS)
            await pipe.execute()

    async def close(self, run_id: UUID) -> None:
        key = self.key(run_id)
        async with self.redis.pipeline(transaction=False) as pipe:
            pipe.xadd(key, {"event": END}, maxlen=MAX_EVENTS_PER_RUN, approximate=True)
            pipe.expire(key, self.retention)
            await pipe.execute()

    async def delete(self, run_id: UUID) -> None:
        await self.redis.delete(self.key(run_id))

    async def entries(self, run_id: UUID) -> list[RunEvent]:
        return [e for e in _run_entries(await self.redis.xrange(self.key(run_id))) if e[1] != END]

    async def subscribe(
        self,
        run_id: UUID,
        after: str | None,
        done: Callable[[], Awaitable[bool]],
        block_ms: int = 5000,
    ) -> AsyncIterator[RunEvent | None]:
        """Yield events after ``after`` until the run's end marker.

        Yields ``None`` after each ``block_ms`` of silence (a heartbeat). If the
        stream is silent and ``done()`` says the run is over (its stream may
        have expired), drain what is left and stop.
        """
        key = self.key(run_id)
        cursor = after if after and _STREAM_ID.fullmatch(after) else "0-0"
        while True:
            response = await self.redis.xread({key: cursor}, count=500, block=block_ms)
            if not response:
                if await done():
                    response = await self.redis.xread({key: cursor}, count=MAX_EVENTS_PER_RUN)
                    for item in _run_entries(response[0][1] if response else []):
                        if item[1] == END:
                            return
                        yield item
                    return
                yield None
                continue
            for item in _run_entries(response[0][1]):
                cursor = item[0]
                if item[1] == END:
                    return
                yield item


def _run_entries(raw: list) -> list[RunEvent]:
    return [(entry_id.decode(), fields[b"event"].decode(), fields.get(b"data", b"null")) for entry_id, fields in raw]


@dataclass(frozen=True)
class ThreadEvent:
    seq: int
    method: str
    namespace: tuple[str, ...]
    run_id: str
    payload: bytes  # the full serialized protocol envelope


# Assigns the next thread-wide seq and appends the envelope in one atomic step.
# The seq counter starts from wall-clock microseconds so it keeps increasing even
# if Redis loses its data; clients resuming with an old `since` then see new events.
_APPEND = """
redis.call('SET', KEYS[1], ARGV[1], 'NX')
redis.call('INCR', KEYS[1])
local seq = redis.call('GET', KEYS[1])
local payload = ARGV[2] .. seq .. ARGV[3] .. seq .. ARGV[4]
redis.call('XADD', KEYS[2], 'MAXLEN', '~', ARGV[8], seq .. '-0',
           'method', ARGV[5], 'ns', ARGV[6], 'run', ARGV[7], 'payload', payload)
redis.call('EXPIRE', KEYS[1], ARGV[9])
redis.call('EXPIRE', KEYS[2], ARGV[9])
return seq
"""


class ThreadEvents:
    def __init__(self, redis: Redis, retention_seconds: int):
        self.redis = redis
        # Idle threads keep their buffer this long; after that, clients hydrate
        # from checkpoints via GET /threads/{id}/state.
        self.ttl = max(retention_seconds, 60) * 12
        self._append = redis.register_script(_APPEND)

    @staticmethod
    def key(thread_id: UUID | str) -> str:
        return f"agent:thread:{thread_id}:events"

    @staticmethod
    def seq_key(thread_id: UUID | str) -> str:
        return f"agent:thread:{thread_id}:seq"

    async def append(
        self,
        thread_id: UUID,
        run_id: str,
        method: str,
        namespace: list[str] | tuple[str, ...],
        data: Any,
        node: str | None = None,
    ) -> int:
        params: dict[str, Any] = {"namespace": list(namespace), "timestamp": int(time.time() * 1000), "data": data}
        if node:
            params["node"] = node
        # {"type":"event","event_id":"<run_id>:<seq>","seq":<seq>,"method":...,"params":...}
        prefix = b'{"type":"event","event_id":' + serde.dumpb(f"{run_id}:")[:-1]
        middle = b'","seq":'
        suffix = b',"method":' + serde.dumpb(method) + b',"params":' + serde.dumpb(params) + b"}"
        seq = await self._append(
            keys=[self.seq_key(thread_id), self.key(thread_id)],
            args=[
                time.time_ns() // 1_000,
                prefix,
                middle,
                suffix,
                method,
                serde.dumpb(list(namespace)),
                run_id,
                MAX_EVENTS_PER_THREAD,
                self.ttl,
            ],
        )
        return int(seq)

    async def last_seq(self, thread_id: UUID) -> int:
        value = await self.redis.get(self.seq_key(thread_id))
        return int(value) if value else 0

    async def drop_run(self, thread_id: UUID, run_id: str) -> None:
        key = self.key(thread_id)
        ids = [entry_id for entry_id, fields in await self.redis.xrange(key) if fields[b"run"].decode() == run_id]
        if ids:
            await self.redis.xdel(key, *ids)

    async def delete(self, thread_id: UUID) -> None:
        await self.redis.delete(self.key(thread_id), self.seq_key(thread_id))

    async def subscribe(
        self, thread_id: UUID, flt: Filter, since: int | None, block_ms: int = 5000
    ) -> AsyncIterator[ThreadEvent | None]:
        """Replay buffered events with seq > ``since``, then follow live ones.

        Yields ``None`` after each ``block_ms`` of silence (a heartbeat).
        """
        key = self.key(thread_id)
        cursor = f"{since}-0" if since else "0-0"
        while True:
            response = await self.redis.xread({key: cursor}, count=500, block=block_ms)
            if not response:
                yield None
                continue
            for entry_id, fields in response[0][1]:
                cursor = entry_id
                method = fields[b"method"].decode()
                namespace = tuple(serde.loads(fields[b"ns"]))
                if flt.matches(method, namespace):
                    yield ThreadEvent(
                        int(entry_id.split(b"-")[0]), method, namespace, fields[b"run"].decode(), fields[b"payload"]
                    )
