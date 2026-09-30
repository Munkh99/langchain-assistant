"""Event streaming protocol (a.k.a. protocol v2), used by `useStream` in
`@langchain/react` >= 1.0 and `@langchain/langgraph-sdk` >= 1.9.

Wire format: https://github.com/langchain-ai/agent-protocol (also shipped as
the MIT-licensed `langchain-protocol` / `@langchain/protocol` packages).

- Every event carries a thread-wide monotonic ``seq`` and a unique ``event_id``.
- Clients subscribe per thread with ``POST /threads/{id}/stream/events``
  (channel / namespace filters, ``since`` for resume) and drive runs with
  ``POST /threads/{id}/commands``.
- LangGraph's own ``astream_events(version="v3")`` produces the content
  (content-block messages, values, subgraph lifecycle); this module adds
  root lifecycle, interrupts (``input.requested``) and checkpoint envelopes.
"""

import asyncio
import bisect
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.messages import BaseMessage
from langgraph.stream import ProtocolEvent, StreamTransformer

from . import serde

CHANNELS = {"values", "updates", "messages", "tools", "lifecycle", "input", "checkpoints", "tasks", "custom"}
MAX_EVENTS_PER_THREAD = 20_000


def channel_of(method: str) -> str:
    if method == "input.requested":
        return "input"
    return method


def is_supported_channel(channel: Any) -> bool:
    return isinstance(channel, str) and (channel in CHANNELS or channel.startswith("custom:"))


@dataclass(frozen=True)
class Filter:
    channels: frozenset[str]
    namespaces: tuple[tuple[str, ...], ...] | None = None
    depth: int | None = None

    def matches(self, method: str, namespace: tuple[str, ...]) -> bool:
        channel = channel_of(method)
        if channel not in self.channels and not (channel.startswith("custom:") and "custom" in self.channels):
            return False
        if self.namespaces is None:
            return True
        for prefix in self.namespaces:
            if namespace[: len(prefix)] == prefix and (
                self.depth is None or len(namespace) - len(prefix) <= self.depth
            ):
                return True
        return False


@dataclass(frozen=True)
class StoredEvent:
    seq: int
    method: str
    namespace: tuple[str, ...]
    run_id: str
    payload: bytes  # the full serialized envelope


class ThreadEventLog:
    """Replayable, thread-scoped event buffer with live fan-out."""

    def __init__(self) -> None:
        # Start from wall-clock microseconds so seq keeps increasing across
        # server restarts (clients resume with `since`).
        self._seq = time.time_ns() // 1_000
        self.events: list[StoredEvent] = []
        self._changed = asyncio.Condition()
        self.last_activity = time.monotonic()

    @property
    def last_seq(self) -> int:
        return self._seq

    async def append(
        self, run_id: str, method: str, namespace: list[str] | tuple[str, ...], data: Any, node: str | None = None
    ) -> None:
        async with self._changed:
            self._seq += 1
            params: dict[str, Any] = {
                "namespace": list(namespace),
                "timestamp": int(time.time() * 1000),
                "data": data,
            }
            if node:
                params["node"] = node
            envelope = {
                "type": "event",
                "event_id": f"{run_id}:{self._seq}",
                "seq": self._seq,
                "method": method,
                "params": params,
            }
            self.events.append(StoredEvent(self._seq, method, tuple(namespace), run_id, serde.dumpb(envelope)))
            if len(self.events) > MAX_EVENTS_PER_THREAD:
                del self.events[: len(self.events) - MAX_EVENTS_PER_THREAD]
            self.last_activity = time.monotonic()
            self._changed.notify_all()

    def _after(self, seq: int) -> list[StoredEvent]:
        return self.events[bisect.bisect_right(self.events, seq, key=lambda e: e.seq) :]

    def drop_run(self, run_id: str) -> None:
        self.events = [e for e in self.events if e.run_id != run_id]

    async def subscribe(self, flt: Filter, since: int | None, heartbeat: float = 5.0) -> AsyncIterator[StoredEvent | None]:
        """Replay buffered events, then follow live ones; yields None as heartbeat."""
        cursor = since if since is not None else 0
        while True:
            async with self._changed:
                pending = self._after(cursor)
                if not pending:
                    try:
                        await asyncio.wait_for(self._changed.wait(), heartbeat)
                    except TimeoutError:
                        pass
                    pending = self._after(cursor)
            if not pending:
                yield None
                continue
            cursor = pending[-1].seq
            for event in pending:
                if flt.matches(event.method, event.namespace):
                    yield event


class EventHub:
    def __init__(self, retention_seconds: int):
        self._logs: dict[UUID, ThreadEventLog] = {}
        self._retention = retention_seconds

    def log(self, thread_id: UUID) -> ThreadEventLog:
        self._gc()
        log = self._logs.get(thread_id)
        if log is None:
            log = self._logs[thread_id] = ThreadEventLog()
        return log

    def drop(self, thread_id: UUID) -> None:
        self._logs.pop(thread_id, None)

    def _gc(self) -> None:
        # Idle threads keep their buffer for the retention window only; hydration
        # after that comes from checkpoints via GET /threads/{id}/state.
        cutoff = time.monotonic() - max(self._retention, 60) * 12
        for thread_id in [t for t, log in self._logs.items() if log.last_activity < cutoff]:
            del self._logs[thread_id]


# -- normalization -------------------------------------------------------------


class ExtraModes(StreamTransformer):
    """Ask the graph for the extra Pregel modes the protocol channels need."""

    required_stream_modes = ("updates", "custom", "checkpoints", "tools")

    def init(self) -> dict:
        return {}

    def process(self, event: ProtocolEvent) -> bool:
        return True


_ROLES = {"ai": "ai", "AIMessageChunk": "ai", "human": "human", "tool": "tool", "system": "system"}


def _message_events(message: BaseMessage) -> list[dict]:
    """A complete (non-streamed) message as a content-block event sequence."""
    start: dict[str, Any] = {"event": "message-start", "role": _ROLES.get(message.type, message.type), "id": message.id}
    if getattr(message, "tool_call_id", None):
        start["tool_call_id"] = message.tool_call_id
    events = [start]
    blocks = message.content_blocks if hasattr(message, "content_blocks") else [{"type": "text", "text": str(message.content)}]
    for index, block in enumerate(blocks):
        events.append({"event": "content-block-start", "index": index, "content": block})
        events.append({"event": "content-block-finish", "index": index, "content": block})
    events.append({"event": "message-finish"})
    return events


def _checkpoint_envelope(data: dict) -> dict | None:
    config = data.get("config") or {}
    checkpoint_id = (config.get("configurable") or {}).get("checkpoint_id")
    if not checkpoint_id:
        return None
    parent = ((data.get("parent_config") or {}).get("configurable") or {}).get("checkpoint_id")
    metadata = data.get("metadata") or {}
    envelope = {"id": checkpoint_id, "step": metadata.get("step"), "source": metadata.get("source")}
    if parent:
        envelope["parent_id"] = parent
    return envelope


def normalize(event: ProtocolEvent) -> list[tuple[str, list[str], Any, str | None]]:
    """Map a LangGraph v3 event to wire events: (method, namespace, data, node)."""
    method = event["method"]
    params = event["params"]
    namespace = list(params.get("namespace") or [])
    data = params.get("data")

    if method == "messages":
        chunk, meta = (data if isinstance(data, (list, tuple)) and len(data) == 2 else (data, {}))
        node = (meta or {}).get("langgraph_node")
        if isinstance(chunk, BaseMessage):
            return [("messages", namespace, e, node) for e in _message_events(chunk)]
        if isinstance(chunk, dict):
            chunk = {**chunk}
            if meta and meta.get("run_id") and "run_id" not in chunk:
                chunk["run_id"] = str(meta["run_id"])
            return [("messages", namespace, chunk, node)]
        return []
    if method == "checkpoints":
        envelope = _checkpoint_envelope(data or {})
        return [("checkpoints", namespace, envelope, None)] if envelope else []
    if method in ("values", "updates", "tools", "lifecycle", "tasks", "custom") or method.startswith("custom:"):
        if method == "updates" and isinstance(data, dict) and "__interrupt__" in data:
            return []  # surfaced as `input.requested` from the checkpoint instead
        return [(method, namespace, data, None)]
    return []
