"""API-side run operations: enqueue, cancel, wait.

Runs execute on queue workers (``queue.py``); an API server never runs graphs.
It records runs in Postgres, wakes workers and signals cancels through Redis,
and follows run output from the Redis event streams.
"""

import asyncio
import logging
from collections.abc import Mapping
from uuid import UUID, uuid4

from redis.asyncio import Redis
from redis.exceptions import RedisError

from ..auth import current_user
from ..graphs import GraphRegistry
from ..queue.executor import sync_thread
from ..storage.db import ACTIVE_RUN_STATUSES, Database
from ..storage.redis import CANCEL_CHANNEL, WAKE_KEY, cancel_key
from ..storage.streams import RunEvents, ThreadEvents
from ..wire.headers import configurable_headers, request_headers
from ..wire.state import snapshot_to_thread_state

logger = logging.getLogger("agent_server.runs")

CANCEL_SIGNAL_TTL_SECONDS = 3600


class RunConflict(Exception):
    pass


def run_metadata(assistant: dict, thread: dict | None, payload: dict, *, temporary: bool = False) -> dict:
    """As in langgraph-api: the assistant's, the thread's, the config's and the request's metadata."""
    metadata = {
        **(assistant.get("metadata") or {}),
        **((thread or {}).get("metadata") or {}),
        # A thread records its graph with its first run; a stateless run's throwaway thread doesn't.
        **({} if temporary else {"graph_id": assistant["graph_id"]}),
        **((payload.get("config") or {}).get("metadata") or {}),
        **(payload.get("metadata") or {}),
    }
    metadata["assistant_id"] = str(assistant["assistant_id"])  # never the caller's
    return metadata


def run_config(
    assistant: dict,
    thread: dict | None,
    payload: dict,
    run_id: UUID,
    thread_id: UUID,
    metadata: dict,
    user,
    headers: Mapping[str, str] | None = None,
    http_config: Mapping | None = None,
) -> dict:
    """The run's config as langgraph-api stores it in ``kwargs`` (the worker merges assistant defaults again)."""
    request = payload.get("config") or {}
    headers, http_config = headers or {}, http_config or {}
    checkpoint = dict(payload.get("checkpoint") or {})
    if payload.get("checkpoint_id"):
        checkpoint["checkpoint_id"] = payload["checkpoint_id"]

    def user_id_in(config: dict | None):
        return ((config or {}).get("configurable") or {}).get("user_id")

    configurable = {
        **(request.get("configurable") or {}),
        **configurable_headers(headers, http_config.get("configurable_headers")),
        **{k: v for k, v in checkpoint.items() if k != "thread_id"},
        "langgraph_auth_user": user,
        "langgraph_auth_user_id": user.identity if user else "",
        "langgraph_auth_permissions": user.permissions if user else [],
        "langgraph_request_id": str(uuid4()),
        "run_id": str(run_id),
        "thread_id": str(thread_id),
        "graph_id": assistant["graph_id"],
        "assistant_id": str(assistant["assistant_id"]),
        "user_id": user_id_in(request)
        or user_id_in((thread or {}).get("config"))
        or user_id_in(assistant.get("config"))
        or (user.identity if user else ""),
    }
    return {**(assistant.get("config") or {}), **request, "configurable": configurable, "metadata": metadata}


class RunService:
    def __init__(
        self,
        db: Database,
        graphs: GraphRegistry,
        redis: Redis,
        run_events: RunEvents,
        thread_events: ThreadEvents,
    ):
        self.db = db
        self.graphs = graphs
        self.redis = redis
        self.run_events = run_events
        self.thread_events = thread_events
        self.http_config: dict = {}  # langgraph.json "http"; set at startup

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
        thread = await self.db.get_thread(thread_id)
        metadata = run_metadata(assistant, thread, payload, temporary=temporary)
        user = current_user()
        kwargs = {
            "input": payload.get("input"),
            "command": payload.get("command"),
            "config": run_config(
                assistant, thread, payload, run_id, thread_id, metadata, user, request_headers.get(), self.http_config
            ),
            "context": {**(assistant.get("context") or {}), **(payload.get("context") or {})},
            "stream_mode": stream_mode,
            "interrupt_before": payload.get("interrupt_before"),
            "interrupt_after": payload.get("interrupt_after"),
            "webhook": payload.get("webhook"),
            "feedback_keys": payload.get("feedback_keys"),
            "temporary": temporary,
            "subgraphs": bool(payload.get("stream_subgraphs")),
            "resumable": bool(payload.get("stream_resumable")),
            "checkpoint_during": payload.get("checkpoint_during", True),
            # checkpoint_during=false is the older spelling of durability="exit".
            "durability": payload.get("durability") or ("exit" if payload.get("checkpoint_during") is False else "async"),
            # "v2": started over /threads/{id}/commands, streams protocol events only.
            "protocol": payload.get("protocol") or "v1",
            # The caller, from custom auth; the worker hands it to the graph as langgraph_auth_user.
            "auth_user": user,
        }
        run = await self.db.create_run(
            run_id,
            thread_id,
            assistant["assistant_id"],
            metadata,
            kwargs,
            strategy,
            graph_id=assistant["graph_id"],
            after_seconds=float(payload.get("after_seconds") or 0),
        )
        if inflight and strategy in ("interrupt", "rollback"):
            for other in inflight:
                await self.cancel(other["run_id"], strategy)
        await self._wake()
        return run

    async def cancel(self, run_id: UUID, action: str = "interrupt") -> bool:
        """Cancel a pending run directly, or signal the worker running it."""
        cancelled = await (self.db.delete_pending if action == "rollback" else self.db.cancel_pending)(run_id)
        if cancelled is not None:
            try:
                await self.run_events.close(run_id)
            except RedisError:
                pass
            await self.resync_thread(cancelled["thread_id"])
            return True
        run = await self.db.get_run_by_id(run_id)
        if run is None or run["status"] != "running":
            return False
        async with self.redis.pipeline(transaction=False) as pipe:
            pipe.set(cancel_key(run_id), action, ex=CANCEL_SIGNAL_TTL_SECONDS)
            pipe.publish(CANCEL_CHANNEL, str(run_id))
            await pipe.execute()
        return True

    async def join(self, run_id: UUID, poll_seconds: float = 2.0) -> None:
        """Wait until the run is no longer pending or running, on whichever worker."""

        async def done() -> bool:
            run = await self.db.get_run_by_id(run_id)
            return run is None or run["status"] not in ACTIVE_RUN_STATUSES

        if await done():
            return
        try:
            async for _ in self.run_events.subscribe(run_id, None, done, block_ms=int(poll_seconds * 1000)):
                pass
        except RedisError:
            while not await done():
                await asyncio.sleep(poll_seconds)

    async def is_active(self, run_id: UUID) -> bool:
        run = await self.db.get_run_by_id(run_id)
        return run is not None and run["status"] in ACTIVE_RUN_STATUSES

    async def _wake(self) -> None:
        try:
            async with self.redis.pipeline(transaction=False) as pipe:
                pipe.lpush(WAKE_KEY, 1)
                pipe.ltrim(WAKE_KEY, 0, 999)
                await pipe.execute()
        except RedisError as exc:
            # The run is safely in Postgres; workers find it on their next poll.
            logger.warning("Could not wake queue workers: %s", exc)

    async def resync_thread(self, thread_id: UUID) -> None:
        thread = await self.db.get_thread(thread_id)
        if thread is not None:
            await sync_thread(self.db, thread_id, await self.graph_for_thread(thread), None)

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
