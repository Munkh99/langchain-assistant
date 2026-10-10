"""State and helpers shared by the HTTP routers."""

from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID, uuid5

from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.store.postgres.aio import AsyncPostgresStore
from redis.asyncio import Redis

from ..auth import Authorizer, current_user, matches
from ..config import Settings
from ..graphs import GraphRegistry
from ..queue.worker import QueueWorker
from ..storage.db import Database
from ..storage.streams import RunEvents, ThreadEvents
from .. import __version__
from ..wire import serde
from .run_service import RunService

# Same namespace as Agent Server, so default assistant ids match `langgraph dev`.
ASSISTANT_NAMESPACE = UUID("6ba7b821-9dad-11d1-80b4-00c04fd430c8")
VERSION = __version__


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
    auth: Authorizer | None = None  # custom auth from langgraph.json, if configured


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
        "state_updated_at": row.get("state_updated_at") or row["updated_at"],
        "metadata": row["metadata"],
        "config": row["config"],
        "status": row["status"],
        "values": row["state_values"],
        "interrupts": row["interrupts"],
        "error": row["error"],
    }


def page(body: dict) -> tuple[int, int]:
    """(offset, limit) of a search request; search with ``limit + 1`` to learn if there is more."""
    return int(body.get("offset") or 0), int(body.get("limit") or 10)


def paginated(rows: list[dict], offset: int, limit: int, out, select: list[str] | None = None) -> "JSON":
    """A search response, with langgraph-api's ``X-Pagination-*`` headers and ``select``."""
    more = len(rows) > limit
    items = [out(row) for row in rows[:limit]]
    if select:
        items = [{k: v for k, v in item.items() if k in select} for item in items]
    if more:  # as in langgraph-api: "total" is the next offset + 1 when there are more
        headers = {"X-Pagination-Total": str(offset + limit + 1), "X-Pagination-Next": str(offset + limit)}
    else:
        headers = {"X-Pagination-Total": str(offset + len(items))}
    return JSON(items, headers=headers)


# Run kwargs only this server reads: who started the run, and which stream protocol it uses.
INTERNAL_RUN_KWARGS = ("auth_user", "protocol")


def run_out(row: dict) -> dict:
    return {
        "run_id": row["run_id"],
        "thread_id": row["thread_id"],
        "assistant_id": row["assistant_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "status": row["status"],
        "metadata": row["metadata"],
        "kwargs": {k: v for k, v in row["kwargs"].items() if k not in INTERNAL_RUN_KWARGS},
        "multitask_strategy": row["multitask_strategy"],
        "langsmith_session_name": None,
    }


def run_location(thread_id: UUID, run_id: UUID) -> dict[str, str]:
    """Headers on /wait and /join responses, as in langgraph-api."""
    return {
        "Content-Location": f"/threads/{thread_id}/runs/{run_id}",
        "Location": f"/threads/{thread_id}/runs/{run_id}/join",
    }


async def authorize(resource: str, action: str, value: dict) -> dict | None:
    """Run the custom auth handler for this action; returns its metadata filter, if any.

    Handlers may mutate ``value`` (add ``metadata``, rewrite ``namespace``), so use it afterwards.
    """
    if server.auth is None:
        return None
    return await server.auth.authorize(current_user(), resource, action, value)


async def resolve_assistant(assistant_id: str, action: str | None = None, value: dict | None = None) -> dict:
    """Accept either an assistant UUID or a graph id (as `langgraph dev` does).

    With ``action``, the caller must also pass the assistants handler for it; the
    handler sees (and may mutate) ``value``.
    """
    if assistant_id in server.graphs.graph_ids:
        row = await server.db.get_assistant(system_assistant_id(assistant_id))
    else:
        row = await server.db.get_assistant(_uuid(assistant_id, "assistant_id"))
    filters = None
    if action is not None:
        value = value if value is not None else {}
        value["assistant_id"] = row["assistant_id"] if row else assistant_id
        filters = await authorize("assistants", action, value)
    if row is None or not matches(row["metadata"], filters):
        raise HTTPException(404, f"Assistant {assistant_id} not found")
    return row


async def resolve_run_assistant(assistant_id: str) -> dict:
    """The assistant a run uses. As on the official server, a graph's default assistant is
    open to every caller; any other needs the caller to pass ``assistants.read``."""
    row = await resolve_assistant(assistant_id)
    if (row["metadata"] or {}).get("created_by") == "system":
        return row
    return await resolve_assistant(assistant_id, "read")


async def authorize_run(thread_id: UUID | None, assistant: dict, body: dict) -> tuple[dict, dict | None]:
    """``threads.create_run``: returns the run request with the handler's metadata, and its thread filter."""
    value = {
        "thread_id": thread_id,
        "assistant_id": assistant["assistant_id"],
        "run_id": body.get("run_id"),
        "status": "pending",
        "metadata": body.get("metadata") or {},
        "prevent_insert_if_inflight": body.get("multitask_strategy") == "reject",
        "multitask_strategy": body.get("multitask_strategy") or "enqueue",
        "if_not_exists": body.get("if_not_exists") or "reject",
        "after_seconds": body.get("after_seconds") or 0,
        "kwargs": body,
    }
    filters = await authorize("threads", "create_run", value)
    return {**body, "metadata": value["metadata"]}, filters


async def get_thread_or_404(thread_id: UUID, action: str = "read", value: dict | None = None) -> dict:
    """Load a thread the caller may perform ``action`` on; others get 404, as if it didn't exist.

    Runs inherit their thread's access, so run endpoints authorize through here too.
    The handler sees (and may mutate) ``value``.
    """
    value = value if value is not None else {}
    value["thread_id"] = thread_id
    filters = await authorize("threads", action, value)
    row = await server.db.get_thread(thread_id)
    if row is None or not matches(row["metadata"], filters):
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
    if run and run["status"] in ("error", "timeout"):
        return {"__error__": run.get("error")}
    thread = await server.db.get_thread(thread_id)
    if thread is None:
        return {}
    values = thread["state_values"] or {}
    if thread["status"] == "interrupted" and thread["interrupts"]:
        interrupts = [i for items in thread["interrupts"].values() for i in items]
        values = {**values, "__interrupt__": interrupts} if isinstance(values, dict) else values
    return values
