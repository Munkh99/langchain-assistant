"""Run execution: a durable Postgres-backed queue drained by in-process workers.

Semantics follow the LangGraph Agent Server "single host" mode:
- at most one run executes per thread at a time (FIFO per thread),
- up to N_JOBS_PER_WORKER runs execute concurrently across threads,
- run/thread status and checkpoints are persisted in Postgres, so threads
  survive restarts and runs interrupted by a restart are resumed.
"""

import asyncio
import logging
import warnings
from collections import defaultdict
from typing import Any
from uuid import UUID, uuid4

from langchain_core.messages import (
    BaseMessage,
    BaseMessageChunk,
    convert_to_messages,
    message_chunk_to_message,
)
from langchain_core._api import LangChainBetaWarning
from langgraph.types import Command, Send

from . import serde
from .broker import Broker
from .db import Database
from .graphs import GraphRegistry
from .protocol import EventHub, ExtraModes, normalize
from .state import snapshot_to_thread_state, thread_interrupts

logger = logging.getLogger("agent_server.runs")

# Keys the server injects into `configurable`; clients can't override them.
RESERVED_CONFIGURABLE = ("thread_id", "run_id", "assistant_id", "graph_id")


class RunConflict(Exception):
    pass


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


class RunManager:
    def __init__(self, db: Database, graphs: GraphRegistry, broker: Broker, hub: EventHub, max_concurrency: int):
        self.db = db
        self.graphs = graphs
        self.broker = broker
        self.hub = hub
        self._slots = asyncio.Semaphore(max_concurrency)
        self._thread_locks: dict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._tasks: dict[UUID, asyncio.Task] = {}
        self._cancel_actions: dict[UUID, str] = {}
        self._shutting_down = False

    # -- lifecycle ----------------------------------------------------------

    async def recover(self, resume_running: bool) -> None:
        """Re-queue runs left pending/running by a previous process."""
        for run in await self.db.all_active_runs():
            if run["status"] == "running" and not resume_running:
                error = {"error": "ServerRestart", "message": "Server restarted during the run"}
                await self.db.set_run_status(run["run_id"], "error", error)
                await self.db.update_thread(run["thread_id"], status="error", error=error)
                continue
            logger.info("Recovering run %s (%s)", run["run_id"], run["status"])
            self._start(run)

    async def shutdown(self) -> None:
        # Leave statuses untouched: recover() picks these runs up on next start.
        self._shutting_down = True
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # -- API ----------------------------------------------------------------

    async def create(self, thread_id: UUID, assistant: dict, payload: dict, *, temporary: bool = False) -> dict:
        strategy = payload.get("multitask_strategy") or "enqueue"
        if temporary and (payload.get("command") or {}).get("resume") is not None:
            raise ValueError("You must provide a thread_id when resuming.")

        inflight = await self.db.active_runs(thread_id)
        if inflight and strategy == "reject":
            raise RunConflict("Thread is already running a task. Wait for it to finish or choose a different multitask strategy.")

        run_id = UUID(payload["run_id"]) if payload.get("run_id") else uuid4()
        stream_mode = payload.get("stream_mode") or ["values"]
        if isinstance(stream_mode, str):
            stream_mode = [stream_mode]
        kwargs = {
            "input": payload.get("input"),
            "command": payload.get("command"),
            "config": payload.get("config") or {},
            "context": payload.get("context") or {},
            "checkpoint": payload.get("checkpoint"),
            "checkpoint_id": payload.get("checkpoint_id"),
            "stream_mode": stream_mode,
            "subgraphs": bool(payload.get("stream_subgraphs")),
            "interrupt_before": payload.get("interrupt_before"),
            "interrupt_after": payload.get("interrupt_after"),
            "durability": payload.get("durability") or "async",
            "temporary": temporary,
            # "v2": started over /threads/{id}/commands, streams protocol events only.
            "protocol": payload.get("protocol") or "v1",
        }
        run = await self.db.create_run(
            run_id, thread_id, assistant["assistant_id"], payload.get("metadata") or {}, kwargs, strategy
        )
        await self.db.update_thread(
            thread_id,
            status="busy",
            metadata_patch={"graph_id": assistant["graph_id"], "assistant_id": str(assistant["assistant_id"])},
        )
        if inflight and strategy in ("interrupt", "rollback"):
            for other in inflight:
                await self.cancel(other["run_id"], strategy)
        self._start(run)
        return run

    async def cancel(self, run_id: UUID, action: str = "interrupt") -> bool:
        task = self._tasks.get(run_id)
        if task is None or task.done():
            return False
        self._cancel_actions[run_id] = action
        task.cancel()
        return True

    async def join(self, run_id: UUID) -> None:
        task = self._tasks.get(run_id)
        if task is not None:
            await asyncio.shield(task)

    def is_active(self, run_id: UUID) -> bool:
        task = self._tasks.get(run_id)
        return task is not None and not task.done()

    # -- execution ----------------------------------------------------------

    def _start(self, run: dict) -> None:
        run_id = run["run_id"]
        self.broker.open(run_id)
        task = asyncio.create_task(self._execute(run), name=f"run-{run_id}")
        self._tasks[run_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(run_id, None))

    async def _execute(self, run: dict) -> None:
        run_id, thread_id = run["run_id"], run["thread_id"]
        kwargs = run["kwargs"]
        stream = self.broker.get(run_id)
        events = self.hub.log(thread_id)
        protocol_v2 = kwargs.get("protocol") == "v2"
        status, error = "success", None
        graph = config = None
        try:
            async with self._thread_locks[thread_id], self._slots:
                assistant = await self.db.get_assistant(run["assistant_id"])
                if assistant is None:
                    raise LookupError(f"Assistant {run['assistant_id']} not found")
                await self.db.set_run_status(run_id, "running")
                await self.db.update_thread(thread_id, status="busy")
                await stream.publish("metadata", {"run_id": str(run_id), "attempt": 1})
                await events.append(str(run_id), "lifecycle", [], {"event": "started", "graph_name": assistant["graph_id"]})

                config, context = build_config(assistant, thread_id, run_id, kwargs)
                graph = await self.graphs.get(assistant["graph_id"], config)
                graph_input = await self._resolve_input(graph, run, config)
                if protocol_v2:
                    async for method, namespace, data, node in self._stream_protocol(graph, graph_input, config, context, kwargs):
                        await events.append(str(run_id), method, namespace, data, node)
                else:
                    async for event, data in self._stream(graph, graph_input, config, context, kwargs):
                        await stream.publish(event, data)
        except asyncio.CancelledError:
            if self._shutting_down:
                await stream.close()
                raise
            action = self._cancel_actions.pop(run_id, "interrupt")
            status = "interrupted"
            if action == "rollback":
                await self.db.delete_run_checkpoints(thread_id, run_id)
                await self.db.delete_run(thread_id, run_id)
                status = None
        except Exception as exc:  # noqa: BLE001 - surfaced to the client
            logger.exception("Run %s failed", run_id)
            status, error = "error", {"error": type(exc).__name__, "message": str(exc)}
            await stream.publish("error", error)

        try:
            if status is not None:
                await self.db.set_run_status(run_id, status, error)
            if kwargs.get("temporary"):
                await self._delete_thread_data(thread_id)
                self.hub.drop(thread_id)
            else:
                state = await self._sync_thread(thread_id, graph, error)
                if status is None:  # rolled back: forget its events too
                    events.drop_run(str(run_id))
                await self._publish_outcome(events, str(run_id), status, error, state, emit_values=not protocol_v2)
        except Exception:
            logger.exception("Failed to finalize run %s", run_id)
        finally:
            await stream.close()

    @staticmethod
    async def _publish_outcome(events, run_id: str, status: str | None, error: dict | None, state, *, emit_values: bool):
        """Final protocol events: state, pending interrupts, then root lifecycle."""
        interrupts = thread_interrupts(state) if state is not None else {}
        if state is not None and emit_values:
            await events.append(run_id, "values", [], state.values)
        for items in interrupts.values():
            for interrupt in items:
                await events.append(run_id, "input.requested", [], {"interrupt_id": interrupt["id"], "payload": interrupt["value"]})
        if status == "error":
            lifecycle = {"event": "failed", "error": (error or {}).get("message", "Run failed")}
        elif status in ("interrupted", None):
            lifecycle = {"event": "failed", "error": "Run was cancelled"}
        elif interrupts:
            lifecycle = {"event": "interrupted"}
        else:
            lifecycle = {"event": "completed"}
        await events.append(run_id, "lifecycle", [], lifecycle)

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

    async def _resolve_input(self, graph, run: dict, config: dict) -> Any:
        kwargs = run["kwargs"]
        if run["status"] == "running":
            # Recovering after a restart: continue from the last checkpoint this run wrote.
            state = await graph.aget_state({"configurable": {"thread_id": str(run["thread_id"])}})
            if state.metadata and state.metadata.get("run_id") == str(run["run_id"]) and state.next:
                return None
        command = _command(kwargs.get("command"))
        return command if command is not None else kwargs.get("input")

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

        async for item in graph.astream(
            graph_input, config, stream_mode=list(modes), subgraphs=subgraphs, **options
        ):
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

    async def _sync_thread(self, thread_id: UUID, graph, error: dict | None):
        """Cache the latest state on the thread row and derive its status."""
        if graph is None:
            if not await self.db.active_runs(thread_id):
                await self.db.update_thread(thread_id, status="error" if error else "idle", error=error)
            return None
        state = await graph.aget_state({"configurable": {"thread_id": str(thread_id)}})
        if await self.db.active_runs(thread_id):
            return state  # another queued run will update the thread when it finishes
        interrupts = thread_interrupts(state)
        if error:
            status = "error"
        elif interrupts or state.next:
            status = "interrupted"
        else:
            status = "idle"
        await self.db.update_thread(
            thread_id,
            status=status,
            state_values=serde.to_jsonable(state.values),
            interrupts=serde.to_jsonable(interrupts),
            error=error,
        )
        return state

    async def _delete_thread_data(self, thread_id: UUID) -> None:
        await self.graphs.checkpointer.adelete_thread(str(thread_id))
        await self.db.delete_thread(thread_id)

    async def thread_state(self, thread: dict, *, subgraphs: bool = False, checkpoint: dict | None = None):
        graph = await self.graph_for_thread(thread)
        if graph is None:
            return None
        configurable = {"thread_id": str(thread["thread_id"]), **(checkpoint or {})}
        state = await graph.aget_state({"configurable": configurable}, subgraphs=subgraphs)
        return snapshot_to_thread_state(state)

    async def graph_for_thread(self, thread: dict):
        graph_id = (thread.get("metadata") or {}).get("graph_id")
        if graph_id is None or graph_id not in self.graphs.graph_ids:
            return None
        return await self.graphs.get(graph_id, {"configurable": {"thread_id": str(thread["thread_id"])}})
