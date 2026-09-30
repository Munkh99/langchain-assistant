"""Event streaming protocol (a.k.a. protocol v2), used by `useStream` in
`@langchain/react` >= 1.0 and `@langchain/langgraph-sdk` >= 1.9.

Wire format: https://github.com/langchain-ai/agent-protocol (also shipped as
the MIT-licensed `langchain-protocol` / `@langchain/protocol` packages).

- Every event carries a thread-wide monotonic ``seq`` and a unique ``event_id``.
- Clients subscribe per thread with ``POST /threads/{id}/stream/events``
  (channel / namespace filters, ``since`` for resume) and drive runs with
  ``POST /threads/{id}/commands``.
- Events are stored in ``streams.ThreadEvents``; this module only defines
  channels, filters and how LangGraph events map onto the wire format.
- LangGraph's own ``astream_events(version="v3")`` produces the content
  (content-block messages, values, subgraph lifecycle); this module adds
  root lifecycle, interrupts (``input.requested``) and checkpoint envelopes.
"""

from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage
from langgraph.stream import ProtocolEvent, StreamTransformer

CHANNELS = {"values", "updates", "messages", "tools", "lifecycle", "input", "checkpoints", "tasks", "custom"}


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
