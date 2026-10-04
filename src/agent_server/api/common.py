"""State and helpers shared by the HTTP routers."""

from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID, uuid5

from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.store.postgres.aio import AsyncPostgresStore
from redis.asyncio import Redis

from ..config import Settings
from ..graphs import GraphRegistry
from ..queue.worker import QueueWorker
from ..storage.db import Database
from ..storage.streams import RunEvents, ThreadEvents
from ..wire import serde
from .run_service import RunService

# Same namespace as Agent Server, so default assistant ids match `langgraph dev`.
ASSISTANT_NAMESPACE = UUID("6ba7b821-9dad-11d1-80b4-00c04fd430c8")
VERSION = "0.1.0"


def system_assistant_id(graph_id: str) -> UUID:
    return uuid5(ASSISTANT_NAMESPACE, graph_id)


class JSON(JSONResponse):
    def render(self, content: Any) -> bytes:
        return serde.dumpb(content)


# -- app state ----------------------------------------------------------------


class Server:
    settings: Settings
    db: Database
    redis: Redis
    graphs: GraphRegistry
    runs: RunService
    run_events: RunEvents
    thread_events: ThreadEvents
    store: AsyncPostgresStore
    worker: QueueWorker | None = None


server = Server()


# -- helpers ------------------------------------------------------------------


def _uuid(value: str, what: str) -> UUID:
    try:
        return UUID(str(value))
    except ValueError:
        raise HTTPException(422, f"Invalid {what}: {value!r}") from None


def assistant_out(row: dict) -> dict:
    return {
        "assistant_id": row["assistant_id"],
        "graph_id": row["graph_id"],
        "name": row["name"],
        "description": row["description"],
        "config": row["config"],
        "context": row["context"],
        "metadata": row["metadata"],
        "version": row["version"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def thread_out(row: dict) -> dict:
    return {
        "thread_id": row["thread_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "metadata": row["metadata"],
        "config": row["config"],
        "status": row["status"],
        "values": row["state_values"],
        "interrupts": row["interrupts"],
        "error": row["error"],
    }


def run_out(row: dict) -> dict:
    return {
        "run_id": row["run_id"],
        "thread_id": row["thread_id"],
        "assistant_id": row["assistant_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "status": row["status"],
        "metadata": row["metadata"],
        "kwargs": row["kwargs"],
        "multitask_strategy": row["multitask_strategy"],
    }


async def resolve_assistant(assistant_id: str) -> dict:
    """Accept either an assistant UUID or a graph id (as `langgraph dev` does)."""
    if assistant_id in server.graphs.graph_ids:
        row = await server.db.get_assistant(system_assistant_id(assistant_id))
    else:
        row = await server.db.get_assistant(_uuid(assistant_id, "assistant_id"))
    if row is None:
        raise HTTPException(404, f"Assistant {assistant_id} not found")
    return row


async def get_thread_or_404(thread_id: UUID) -> dict:
    row = await server.db.get_thread(thread_id)
    if row is None:
        raise HTTPException(404, f"Thread {thread_id} not found")
    return row


async def graph_for_thread(thread: dict):
    graph = await server.runs.graph_for_thread(thread)
    if graph is None and len(server.graphs.graph_ids) == 1:
        graph_id = server.graphs.graph_ids[0]
        await server.db.update_thread(thread["thread_id"], metadata_patch={"graph_id": graph_id})
        graph = await server.graphs.get(graph_id)
    return graph


def sse(event: str, data: bytes, event_id: int | str | None = None) -> bytes:
    event = event.replace("\n", "").replace("\r", "")
    out = b"event: " + event.encode() + b"\r\ndata: " + data + b"\r\n"
    if event_id is not None:
        out += b"id: " + str(event_id).encode() + b"\r\n"
    return out + b"\r\n"


async def sse_run_events(run_id: UUID, after: str | None, cancel_on_disconnect: bool) -> AsyncIterator[bytes]:
    async def done() -> bool:
        return not await server.runs.is_active(run_id)

    finished = False
    try:
        async for item in server.run_events.subscribe(run_id, after, done):
            if item is None:
                yield b": heartbeat\r\n\r\n"
                continue
            entry_id, event, data = item
            yield sse(event, data, entry_id)
        finished = True
    finally:
        if not finished and cancel_on_disconnect and await server.runs.is_active(run_id):
            await server.runs.cancel(run_id)


def stream_response(run: dict, body: dict, after: str | None = None) -> StreamingResponse:
    run_id, thread_id = run["run_id"], run["thread_id"]
    return StreamingResponse(
        sse_run_events(run_id, after, body.get("on_disconnect") == "cancel"),
        media_type="text/event-stream",
        headers={
            "Location": f"/threads/{thread_id}/runs/{run_id}/stream",
            "Content-Location": f"/threads/{thread_id}/runs/{run_id}",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def run_result(thread_id: UUID, run_id: UUID) -> dict:
    """Final output of a run, as returned by /wait and /join."""
    run = await server.db.get_run(thread_id, run_id)
    if run and run["status"] == "error":
        return {"__error__": run.get("error")}
    thread = await server.db.get_thread(thread_id)
    if thread is None:
        return {}
    values = thread["state_values"] or {}
    if thread["status"] == "interrupted" and thread["interrupts"]:
        interrupts = [i for items in thread["interrupts"].values() for i in items]
        values = {**values, "__interrupt__": interrupts} if isinstance(values, dict) else values
    return values
