"""Execute one claimed run: stream the graph, record the outcome, sync the thread.

Runs on queue workers. Output goes to the Redis event streams in
``streams.py``, from which any API server relays it to clients.
"""

import asyncio
import logging
import warnings
from collections.abc import Callable
from typing import Any
from uuid import UUID

from langchain_core._api import LangChainBetaWarning
from langchain_core.messages import (
    BaseMessage,
    BaseMessageChunk,
    convert_to_messages,
    message_chunk_to_message,
)
from langgraph.types import Command, Send
from redis.exceptions import RedisError

from ..auth import AuthUser
from ..graphs import GraphRegistry
from ..storage.db import Database
from ..storage.streams import RunEvents, ThreadEvents
from ..wire import serde
from ..wire.protocol import ExtraModes, normalize
from ..wire.state import thread_interrupts

logger = logging.getLogger("agent_server.executor")


def _command(payload: dict | None) -> Command | None:
    if not payload:
        return None
    goto = payload.get("goto")
    if goto is not None:
        items = goto if isinstance(goto, list) else [goto]
        goto = [Send(g["node"], g.get("input")) if isinstance(g, dict) else g for g in items]
    return Command(resume=payload.get("resume"), update=payload.get("update"), goto=goto or ())


def build_config(assistant: dict, thread_id: UUID, run_id: UUID, payload: dict) -> tuple[dict, dict | None]:
    """Merge assistant defaults with the run request, the way Agent Server does."""
    base = assistant.get("config") or {}
    request = payload.get("config") or {}
    config: dict[str, Any] = {**base, **request}
    configurable = {**(base.get("configurable") or {}), **(request.get("configurable") or {})}
    context = {**(assistant.get("context") or {}), **(payload.get("context") or {})}
    configurable.update(context)

    checkpoint = payload.get("checkpoint") or {}
    if payload.get("checkpoint_id"):
        checkpoint = {**checkpoint, "checkpoint_id": payload["checkpoint_id"]}
    configurable.update({k: v for k, v in checkpoint.items() if k != "thread_id"})

    configurable.update(
        thread_id=str(thread_id),
        run_id=str(run_id),
        assistant_id=str(assistant["assistant_id"]),
        graph_id=assistant["graph_id"],
    )
    if payload.get("auth_user"):  # set by the API from custom auth, as on the hosted server
        user = AuthUser(payload["auth_user"])
        configurable.update(
            langgraph_auth_user=user,
            langgraph_auth_user_id=user.identity,
            langgraph_auth_permissions=user.permissions,
        )
    config["configurable"] = configurable
    config["metadata"] = {
        **(base.get("metadata") or {}),
        **(request.get("metadata") or {}),
        **(payload.get("metadata") or {}),
        "run_id": str(run_id),
        "thread_id": str(thread_id),
        "assistant_id": str(assistant["assistant_id"]),
        "graph_id": assistant["graph_id"],
    }
    config["run_id"] = run_id  # LangSmith traces share the run id
    return config, (context or None)


async def sync_thread(db: Database, thread_id: UUID, graph, error: dict | None):
    """Cache the latest state on the thread row and derive its status."""
    if graph is None:
        if not await db.active_runs(thread_id):
            await db.update_thread(thread_id, status="error" if error else "idle", error=error)
        return None
    state = await graph.aget_state({"configurable": {"thread_id": str(thread_id)}})
    if await db.active_runs(thread_id):
        return state  # another queued run will update the thread when it finishes
    interrupts = thread_interrupts(state)
    if error:
        status = "error"
    elif interrupts or state.next:
        status = "interrupted"
    else:
        status = "idle"
    await db.update_thread(
        thread_id,
        status=status,
        state_values=serde.to_jsonable(state.values),
        interrupts=serde.to_jsonable(interrupts),
        error=error,
    )
    return state


class Executor:
    def __init__(self, db: Database, graphs: GraphRegistry, run_events: RunEvents, thread_events: ThreadEvents):
        self.db = db
        self.graphs = graphs
        self.run_events = run_events
        self.thread_events = thread_events

    async def execute(
        self,
        run: dict,
        worker_id: str,
        take_cancel_action: Callable[[], str | None],
        *,
        precancelled: bool = False,
    ) -> None:
        """Run a claimed run to completion.

        When the task is cancelled, ``take_cancel_action()`` says why: an action
        (``interrupt`` / ``rollback``) means a user cancel, handled here; ``None``
        means the worker is shutting down, so the run is left ``running`` for the
        worker to release and ``CancelledError`` propagates.
        """
        run_id, thread_id = run["run_id"], run["thread_id"]
        kwargs = run["kwargs"]
        protocol_v2 = kwargs.get("protocol") == "v2"
        status, error = "success", None
        graph = None
        try:
            if precancelled:
                raise asyncio.CancelledError
            assistant = await self.db.get_assistant(run["assistant_id"])
            if assistant is None:
                raise LookupError(f"Assistant {run['assistant_id']} not found")
            await self._publish(run_id, "metadata", {"run_id": str(run_id), "attempt": run["attempt"]})
            await self._append(thread_id, run_id, "lifecycle", [], {"event": "started", "graph_name": assistant["graph_id"]})

            config, context = build_config(assistant, thread_id, run_id, kwargs)
            graph = await self.graphs.get(assistant["graph_id"], config)
            graph_input = await self._resolve_input(graph, run)
            if protocol_v2:
                async for method, namespace, data, node in self._stream_protocol(graph, graph_input, config, context, kwargs):
                    await self._append(thread_id, run_id, method, namespace, data, node)
            else:
                async for event, data in self._stream(graph, graph_input, config, context, kwargs):
                    await self._publish(run_id, event, data)
        except asyncio.CancelledError:
            action = take_cancel_action()
            if action is None:
                raise  # shutdown: the worker hands the run back to the queue
            status = "interrupted"
            if action == "rollback":
                await self._delete_run_checkpoints(thread_id, run_id)
                status = None
        except Exception as exc:  # noqa: BLE001 - surfaced to the client
            logger.exception("Run %s failed", run_id)
            status, error = "error", {"error": type(exc).__name__, "message": str(exc)}
            await self._publish(run_id, "error", error)

        if status is None:
            owned = await self._delete_owned(run_id, worker_id)
        else:
            owned = await self.db.finish_run(run_id, worker_id, status, error)
        if not owned:
            # Our lease expired and another worker took the run over; it owns
            # the outcome and the stream now.
            logger.warning("Run %s: lease lost, discarding this worker's result", run_id)
            return
        try:
            if kwargs.get("temporary"):
                await self.graphs.checkpointer.adelete_thread(str(thread_id))
                await self.db.delete_thread(thread_id)
                await self._safe(self.thread_events.delete(thread_id))
            else:
                if graph is None:
                    graph = await self._graph_for_thread(thread_id)
                state = await sync_thread(self.db, thread_id, graph, error)
                if status is None:  # rolled back: forget its events too
                    await self._safe(self.thread_events.drop_run(thread_id, str(run_id)))
                await self._publish_outcome(thread_id, str(run_id), status, error, state, emit_values=not protocol_v2)
        except Exception:
            logger.exception("Failed to finalize run %s", run_id)
        finally:
            await self._safe(self.run_events.close(run_id))

    async def resync_thread(self, thread_id: UUID, error: dict | None = None) -> None:
        """Refresh a thread's status after a run ended outside ``execute``."""
        await sync_thread(self.db, thread_id, await self._graph_for_thread(thread_id), error)

    async def _graph_for_thread(self, thread_id: UUID):
        thread = await self.db.get_thread(thread_id)
        graph_id = ((thread or {}).get("metadata") or {}).get("graph_id")
        if graph_id not in self.graphs.graph_ids:
            return None
        return await self.graphs.get(graph_id, {"configurable": {"thread_id": str(thread_id)}})

    async def _delete_run_checkpoints(self, thread_id: UUID, run_id: UUID) -> None:
        """Remove what a rolled-back run wrote, preferring the checkpointer's own API."""
        try:
            await self.graphs.checkpointer.adelete_for_runs([str(run_id)])
        except NotImplementedError:
            # langgraph-checkpoint-postgres 3.1 doesn't implement it yet; delete by run_id metadata.
            await self.db.delete_run_checkpoints(thread_id, run_id)

    async def _delete_owned(self, run_id: UUID, worker_id: str) -> bool:
        run = await self.db.get_run_by_id(run_id)
        if run is None or run["worker_id"] != worker_id:
            return False
        return await self.db.delete_run(run["thread_id"], run_id)

    # -- event output (best effort: a Redis outage must not fail the run) -----

    @staticmethod
    async def _safe(awaitable) -> None:
        try:
            await awaitable
        except RedisError as exc:
            logger.warning("Event stream write failed: %s", exc)

    async def _publish(self, run_id: UUID, event: str, data: Any) -> None:
        await self._safe(self.run_events.publish(run_id, event, data))

    async def _append(self, thread_id: UUID, run_id: UUID | str, method: str, namespace, data: Any, node=None) -> None:
        await self._safe(self.thread_events.append(thread_id, str(run_id), method, namespace, data, node))

    async def _publish_outcome(self, thread_id: UUID, run_id: str, status: str | None, error: dict | None, state, *, emit_values: bool):
        """Final protocol events: state, pending interrupts, then root lifecycle."""
        interrupts = thread_interrupts(state) if state is not None else {}
        if state is not None and emit_values:
            await self._append(thread_id, run_id, "values", [], state.values)
        for items in interrupts.values():
            for interrupt in items:
                await self._append(
                    thread_id, run_id, "input.requested", [], {"interrupt_id": interrupt["id"], "payload": interrupt["value"]}
                )
        if status == "error":
            lifecycle = {"event": "failed", "error": (error or {}).get("message", "Run failed")}
        elif status in ("interrupted", None):
            lifecycle = {"event": "failed", "error": "Run was cancelled"}
        elif interrupts:
            lifecycle = {"event": "interrupted"}
        else:
            lifecycle = {"event": "completed"}
        await self._append(thread_id, run_id, "lifecycle", [], lifecycle)

    # -- graph streaming --------------------------------------------------------

    async def _resolve_input(self, graph, run: dict) -> Any:
        kwargs = run["kwargs"]
        if run["attempt"] > 1:
            # Picked up again after a crash or shutdown: continue from the last checkpoint this run wrote.
            state = await graph.aget_state({"configurable": {"thread_id": str(run["thread_id"])}})
            if state.metadata and state.metadata.get("run_id") == str(run["run_id"]) and state.next:
                return None
        command = _command(kwargs.get("command"))
        return command if command is not None else kwargs.get("input")

    async def _stream_protocol(self, graph, graph_input, config: dict, context: dict | None, kwargs: dict):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", LangChainBetaWarning)
            run_stream = await graph.astream_events(
                graph_input,
                config,
                version="v3",
                transformers=[ExtraModes],
                context=context,
                interrupt_before=kwargs.get("interrupt_before"),
                interrupt_after=kwargs.get("interrupt_after"),
                durability=kwargs.get("durability") or "async",
            )
        try:
            async for event in run_stream:
                for item in normalize(event):
                    yield item
        finally:
            aclose = getattr(run_stream, "aclose", None)
            if aclose is not None:
                await aclose()

    async def _stream(self, graph, graph_input, config: dict, context: dict | None, kwargs: dict):
        requested: list[str] = list(kwargs.get("stream_mode") or ["values"])
        subgraphs = bool(kwargs.get("subgraphs"))
        options = {
            "context": context,
            "interrupt_before": kwargs.get("interrupt_before"),
            "interrupt_after": kwargs.get("interrupt_after"),
            "durability": kwargs.get("durability") or "async",
        }

        if "events" in requested:
            async for event in graph.astream_events(graph_input, config, version="v2", **options):
                yield "events", event
            return

        modes = {m for m in requested if m not in ("messages-tuple", "messages")}
        if "messages-tuple" in requested or "messages" in requested:
            modes.add("messages")
        modes.add("updates")  # needed to surface interrupts as `values` events
        legacy_messages = "messages" in requested and "messages-tuple" not in requested
        accumulated: dict[str, BaseMessage] = {}

        async for item in graph.astream(graph_input, config, stream_mode=list(modes), subgraphs=subgraphs, **options):
            ns, mode, chunk = item if subgraphs else ((), *item)
            suffix = f"|{'|'.join(ns)}" if ns else ""

            if mode == "messages":
                if not legacy_messages:
                    yield f"messages{suffix}", chunk
                    continue
                for name, data in self._legacy_messages(chunk, accumulated):
                    yield name, data
            elif mode in requested:
                yield f"{mode}{suffix}", chunk
            elif mode == "updates" and isinstance(chunk, dict) and chunk.get("__interrupt__"):
                yield f"values{suffix}", chunk

    @staticmethod
    def _legacy_messages(chunk, accumulated: dict[str, BaseMessage]):
        """Pre-`messages-tuple` format: messages/metadata + messages/partial|complete."""
        msg, meta = chunk
        if isinstance(msg, dict):
            msg = convert_to_messages([msg])[0]
        if msg.id in accumulated:
            accumulated[msg.id] += msg
        else:
            accumulated[msg.id] = msg
            yield "messages/metadata", {msg.id: {"metadata": meta}}
        current = accumulated[msg.id]
        if isinstance(msg, BaseMessageChunk):
            yield "messages/partial", [current]
        else:
            yield "messages/complete", [message_chunk_to_message(current)]
