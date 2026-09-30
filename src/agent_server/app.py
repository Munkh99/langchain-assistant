"""FastAPI app exposing the LangGraph Agent Server REST + SSE API.

Only the subset of endpoints used by `langgraph_sdk`, `useStream` and
Agent Chat UI is implemented: assistants, threads, runs and the store.

``AGENT_SERVER_MODE`` picks the role of this process: ``api`` serves HTTP,
``queue`` executes runs (and only answers ``/ok``), ``all`` does both.
"""

import json
import logging
import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import version as package_version
from typing import Any
from uuid import UUID, uuid4, uuid5

import psycopg.errors
from dotenv import load_dotenv
from redis.asyncio import Redis
from redis.exceptions import RedisError
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore

from . import serde
from .config import Settings, load_settings
from .db import Database
from .executor import Executor, sync_thread
from .graphs import GraphRegistry
from .protocol import Filter, is_supported_channel
from .queue import QueueWorker
from .redis_client import create_redis
from .runs import RunConflict, RunService
from .state import snapshot_to_thread_state
from .streams import RunEvents, ThreadEvents

logger = logging.getLogger("agent_server")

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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = load_settings()
    if settings.env_file:
        load_dotenv(settings.config_path.parent / settings.env_file, override=False)

    db = Database(settings.database_uri, settings.pool_max_size)
    await db.open()
    redis = create_redis(settings.redis_uri, settings.redis_max_connections)
    checkpointer = AsyncPostgresSaver(db.pool)
    store_config = json.loads(settings.config_path.read_text()).get("store") or {}
    store = AsyncPostgresStore(db.pool, index=store_config.get("index"))
    async with db.setup_lock():  # replicas starting together migrate one at a time
        await db.migrate()
        await checkpointer.setup()
        await store.setup()

    graphs = GraphRegistry(settings.graphs, settings.config_path.parent, checkpointer, store)
    graphs.load_all()
    for graph_id in graphs.graph_ids:
        await db.upsert_system_assistant(system_assistant_id(graph_id), graph_id)

    run_events = RunEvents(redis, settings.stream_retention_seconds)
    thread_events = ThreadEvents(redis, settings.stream_retention_seconds)
    server.settings, server.db, server.redis, server.graphs, server.store = settings, db, redis, graphs, store
    server.run_events, server.thread_events = run_events, thread_events
    server.runs = RunService(db, graphs, redis, run_events, thread_events)
    server.worker = None
    if settings.mode in ("all", "queue"):
        server.worker = QueueWorker(
            db,
            redis,
            Executor(db, graphs, run_events, thread_events),
            concurrency=settings.max_concurrent_runs,
            lease_seconds=settings.run_lease_seconds,
            heartbeat_seconds=settings.run_heartbeat_seconds,
            resume_interrupted=settings.resume_interrupted_runs,
        )
        await server.worker.start()
    logger.info("Agent server ready (mode=%s) with graphs: %s", settings.mode, ", ".join(graphs.graph_ids))
    try:
        yield
    finally:
        if server.worker is not None:
            # Leave a margin inside the container's stop grace period to hand runs back.
            await server.worker.stop(max(settings.graceful_shutdown_seconds - 5, 0))
        await redis.aclose()
        await db.close()


app = FastAPI(title="Agent Server", version=VERSION, lifespan=lifespan, default_response_class=JSON)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Location", "Location", "X-Pagination-Total"],
)


@app.middleware("http")
async def queue_mode_only_health(request: Request, call_next):
    # Queue workers run graphs only; all API traffic goes to `api` replicas.
    if getattr(server, "settings", None) and server.settings.mode == "queue" and request.url.path != "/ok":
        return JSON({"detail": "This is a queue worker; send API requests to an api server"}, status_code=404)
    return await call_next(request)


@app.middleware("http")
async def api_key_auth(request: Request, call_next):
    expected = os.getenv("AGENT_SERVER_API_KEY")
    if expected and request.method != "OPTIONS" and request.url.path not in ("/ok", "/info"):
        supplied = request.headers.get("x-api-key") or ""
        auth = request.headers.get("authorization") or ""
        if auth.lower().startswith("bearer "):
            supplied = supplied or auth[7:]
        if not secrets.compare_digest(supplied.encode(), expected.encode()):
            return JSON({"detail": "Invalid or missing API key"}, status_code=401)
    return await call_next(request)


@app.exception_handler(RunConflict)
async def _conflict(_request: Request, exc: RunConflict):
    return JSON({"detail": str(exc)}, status_code=409)


@app.exception_handler(ValueError)
async def _invalid(_request: Request, exc: ValueError):
    return JSON({"detail": str(exc)}, status_code=422)


@app.exception_handler(RedisError)
async def _redis_down(_request: Request, exc: RedisError):
    logger.warning("Redis unavailable: %s", exc)
    return JSON({"detail": "Streaming backend unavailable"}, status_code=503)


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


# -- system -------------------------------------------------------------------


@app.get("/ok")
async def ok():
    try:
        async with server.db.pool.connection() as conn:
            await conn.execute("SELECT 1")
        await server.redis.ping()
    except Exception as exc:  # noqa: BLE001 - report, don't crash the probe
        return JSON({"ok": False, "detail": f"{type(exc).__name__}: {exc}"}, status_code=503)
    return {"ok": True}


@app.get("/info")
async def info():
    return {
        "version": VERSION,
        "langgraph_py_version": package_version("langgraph"),
        "flags": {"assistants": True, "crons": False, "langsmith": bool(os.getenv("LANGSMITH_API_KEY"))},
    }


# -- assistants ---------------------------------------------------------------


@app.post("/assistants")
async def create_assistant(body: dict = Body(...)):
    if body.get("graph_id") not in server.graphs.graph_ids:
        raise HTTPException(404, f"Graph {body.get('graph_id')!r} not found")
    assistant_id = _uuid(body["assistant_id"], "assistant_id") if body.get("assistant_id") else uuid4()
    try:
        row = await server.db.create_assistant(assistant_id, body, body.get("if_exists") or "raise")
    except psycopg.errors.UniqueViolation:
        raise HTTPException(409, f"Assistant {assistant_id} already exists") from None
    return assistant_out(row)


@app.post("/assistants/search")
async def search_assistants(body: dict = Body(default_factory=dict)):
    return [assistant_out(r) for r in await server.db.search_assistants(body)]


@app.post("/assistants/count")
async def count_assistants(body: dict = Body(default_factory=dict)):
    return len(await server.db.search_assistants({**body, "limit": 10_000, "offset": 0}))


@app.get("/assistants/{assistant_id}")
async def get_assistant(assistant_id: str):
    return assistant_out(await resolve_assistant(assistant_id))


@app.patch("/assistants/{assistant_id}")
async def patch_assistant(assistant_id: str, body: dict = Body(...)):
    current = await resolve_assistant(assistant_id)
    row = await server.db.update_assistant(current["assistant_id"], body)
    return assistant_out(row)


@app.delete("/assistants/{assistant_id}", status_code=204)
async def delete_assistant(assistant_id: str):
    current = await resolve_assistant(assistant_id)
    await server.db.delete_assistant(current["assistant_id"])
    return Response(status_code=204)


@app.post("/assistants/{assistant_id}/versions")
async def assistant_versions(assistant_id: str):
    return [assistant_out(await resolve_assistant(assistant_id))]


@app.get("/assistants/{assistant_id}/graph")
async def assistant_graph(assistant_id: str, xray: str = "false"):
    assistant = await resolve_assistant(assistant_id)
    graph = await server.graphs.get(assistant["graph_id"], assistant["config"])
    depth: bool | int = xray.isdigit() and int(xray) or xray.lower() == "true"
    drawable = await graph.aget_graph(xray=depth)
    return drawable.to_json()


@app.get("/assistants/{assistant_id}/schemas")
async def assistant_schemas(assistant_id: str):
    assistant = await resolve_assistant(assistant_id)
    graph = await server.graphs.get(assistant["graph_id"], assistant["config"])

    def schema(fn_name: str):
        try:
            return getattr(graph, fn_name)()
        except Exception:  # noqa: BLE001 - schemas are best effort
            return None

    return {
        "graph_id": assistant["graph_id"],
        "input_schema": schema("get_input_jsonschema"),
        "output_schema": schema("get_output_jsonschema"),
        "state_schema": schema("get_output_jsonschema"),
        "config_schema": schema("get_config_jsonschema"),
        "context_schema": schema("get_context_jsonschema"),
    }


# -- threads ------------------------------------------------------------------


@app.post("/threads")
async def create_thread(body: dict = Body(default_factory=dict)):
    thread_id = _uuid(body["thread_id"], "thread_id") if body.get("thread_id") else uuid4()
    row = await server.db.create_thread(thread_id, body.get("metadata") or {}, body.get("if_exists") or "raise")
    if row is None:
        raise HTTPException(409, f"Thread {thread_id} already exists")
    return thread_out(row)


@app.post("/threads/search")
async def search_threads(body: dict = Body(default_factory=dict)):
    return [thread_out(r) for r in await server.db.search_threads(body)]


@app.post("/threads/count")
async def count_threads(body: dict = Body(default_factory=dict)):
    return await server.db.count_threads(body)


@app.get("/threads/{thread_id}")
async def get_thread(thread_id: UUID):
    return thread_out(await get_thread_or_404(thread_id))


@app.patch("/threads/{thread_id}")
async def patch_thread(thread_id: UUID, body: dict = Body(...)):
    await get_thread_or_404(thread_id)
    row = await server.db.update_thread(thread_id, metadata_patch=body.get("metadata") or {})
    return thread_out(row)


@app.delete("/threads/{thread_id}", status_code=204)
async def delete_thread(thread_id: UUID):
    await get_thread_or_404(thread_id)
    for run in await server.db.active_runs(thread_id):
        await server.runs.cancel(run["run_id"])
    await server.graphs.checkpointer.adelete_thread(str(thread_id))
    await server.db.delete_thread(thread_id)
    await server.thread_events.delete(thread_id)
    return Response(status_code=204)


@app.get("/threads/{thread_id}/state")
async def get_thread_state(thread_id: UUID, subgraphs: bool = False):
    thread = await get_thread_or_404(thread_id)
    state = await server.runs.thread_state(thread, subgraphs=subgraphs)
    return state or _empty_state()


@app.get("/threads/{thread_id}/state/{checkpoint_id}")
async def get_thread_state_at(thread_id: UUID, checkpoint_id: str, subgraphs: bool = False):
    thread = await get_thread_or_404(thread_id)
    state = await server.runs.thread_state(thread, subgraphs=subgraphs, checkpoint={"checkpoint_id": checkpoint_id})
    return state or _empty_state()


@app.post("/threads/{thread_id}/state/checkpoint")
async def post_thread_state_at(thread_id: UUID, body: dict = Body(...)):
    thread = await get_thread_or_404(thread_id)
    checkpoint = {k: v for k, v in (body.get("checkpoint") or {}).items() if k != "thread_id"}
    state = await server.runs.thread_state(thread, subgraphs=bool(body.get("subgraphs")), checkpoint=checkpoint)
    return state or _empty_state()


@app.post("/threads/{thread_id}/state")
async def update_thread_state(thread_id: UUID, body: dict = Body(...)):
    thread = await get_thread_or_404(thread_id)
    graph = await graph_for_thread(thread)
    if graph is None:
        raise HTTPException(400, "Thread has no graph yet; start a run first")
    configurable = {"thread_id": str(thread_id)}
    checkpoint = body.get("checkpoint") or {}
    if body.get("checkpoint_id"):
        checkpoint = {**checkpoint, "checkpoint_id": body["checkpoint_id"]}
    configurable.update({k: v for k, v in checkpoint.items() if k != "thread_id"})
    new_config = await graph.aupdate_state({"configurable": configurable}, body.get("values"), as_node=body.get("as_node"))
    await sync_thread(server.db, thread_id, graph, None)
    return {"checkpoint": new_config["configurable"]}


@app.get("/threads/{thread_id}/history", operation_id="get_thread_history")
@app.post("/threads/{thread_id}/history", operation_id="post_thread_history")
async def thread_history(thread_id: UUID, request: Request, limit: int = Query(10)):
    body = (await request.json() if await request.body() else {}) if request.method == "POST" else {}
    thread = await get_thread_or_404(thread_id)
    graph = await server.runs.graph_for_thread(thread)
    if graph is None:
        return []
    configurable = {"thread_id": str(thread_id)}
    configurable.update({k: v for k, v in (body.get("checkpoint") or {}).items() if k != "thread_id"})
    before = body.get("before")
    if isinstance(before, str):
        before = {"configurable": {"checkpoint_id": before}}
    elif isinstance(before, dict) and "configurable" not in before:
        before = {"configurable": before}
    return [
        snapshot_to_thread_state(s)
        async for s in graph.aget_state_history(
            {"configurable": configurable},
            filter=body.get("metadata"),
            before=before,
            limit=int(body.get("limit") or limit),
        )
    ]


def _empty_state() -> dict:
    return {
        "values": {},
        "next": [],
        "tasks": [],
        "metadata": {},
        "created_at": None,
        "checkpoint": None,
        "parent_checkpoint": None,
        "interrupts": [],
        "checkpoint_id": None,
        "parent_checkpoint_id": None,
    }


# -- runs ---------------------------------------------------------------------


async def _prepare_thread(thread_id: UUID, body: dict) -> None:
    if await server.db.get_thread(thread_id) is None:
        if body.get("if_not_exists") != "create":
            raise HTTPException(404, f"Thread {thread_id} not found")
        await server.db.create_thread(thread_id, {}, "do_nothing")


async def _create_run(thread_id: UUID | None, body: dict) -> dict:
    if thread_id is None and body.get("thread_id"):  # Agent Protocol puts it in the body
        thread_id = _uuid(body["thread_id"], "thread_id")
    assistant_id = body.get("assistant_id") or body.get("agent_id")
    if not assistant_id and len(server.graphs.graph_ids) == 1:
        assistant_id = server.graphs.graph_ids[0]
    assistant = await resolve_assistant(str(assistant_id or ""))
    temporary = False
    if thread_id is None:  # stateless run on a throwaway thread
        thread_id = uuid4()
        await server.db.create_thread(thread_id, {}, "raise")
        temporary = (body.get("on_completion") or "delete") == "delete"
    else:
        await _prepare_thread(thread_id, body)
    return await server.runs.create(thread_id, assistant, body, temporary=temporary)


@app.post("/threads/{thread_id}/runs")
async def create_background_run(thread_id: UUID, body: dict = Body(...)):
    return run_out(await _create_run(thread_id, body))


@app.post("/threads/{thread_id}/runs/stream")
async def create_stream_run(thread_id: UUID, body: dict = Body(...)):
    await server.redis.ping()  # fail with 503 before creating a run nobody can watch
    return stream_response(await _create_run(thread_id, body), body)


@app.post("/threads/{thread_id}/runs/wait")
async def create_wait_run(thread_id: UUID, body: dict = Body(...)):
    run = await _create_run(thread_id, body)
    await server.runs.join(run["run_id"])
    return await run_result(thread_id, run["run_id"])


@app.post("/runs")
async def create_stateless_background_run(body: dict = Body(...)):
    return run_out(await _create_run(None, body))


@app.post("/runs/stream")
async def create_stateless_stream_run(body: dict = Body(...)):
    await server.redis.ping()
    return stream_response(await _create_run(None, body), body)


@app.post("/runs/wait")
async def create_stateless_wait_run(body: dict = Body(...)):
    run = await _create_run(None, body)
    if not run["kwargs"].get("temporary"):
        await server.runs.join(run["run_id"])
        return await run_result(run["thread_id"], run["run_id"])
    await server.runs.join(run["run_id"])
    # The thread is deleted by now, so answer from the last streamed values.
    for _id, event, data in reversed(await server.run_events.entries(run["run_id"])):
        if event == "values":
            return Response(data, media_type="application/json")
        if event == "error":
            return Response(b'{"__error__":' + data + b"}", media_type="application/json")
    return {}


@app.get("/threads/{thread_id}/runs")
async def list_runs(thread_id: UUID, limit: int = 10, offset: int = 0, status: str | None = None):
    await get_thread_or_404(thread_id)
    return [run_out(r) for r in await server.db.list_runs(thread_id, limit, offset, status)]


@app.get("/threads/{thread_id}/runs/{run_id}")
async def get_run(thread_id: UUID, run_id: UUID):
    run = await server.db.get_run(thread_id, run_id)
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    return run_out(run)


@app.delete("/threads/{thread_id}/runs/{run_id}", status_code=204)
async def delete_run(thread_id: UUID, run_id: UUID):
    run = await server.db.get_run(thread_id, run_id)
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    if await server.runs.is_active(run_id):
        raise HTTPException(409, "Cannot delete an active run; cancel it first")
    await server.db.delete_run(thread_id, run_id)
    return Response(status_code=204)


@app.post("/threads/{thread_id}/runs/{run_id}/cancel")
async def cancel_run(thread_id: UUID, run_id: UUID, wait: bool = False, action: str = "interrupt"):
    if action not in ("interrupt", "rollback"):
        raise HTTPException(422, "action must be 'interrupt' or 'rollback'")
    run = await server.db.get_run(thread_id, run_id)
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    await server.runs.cancel(run_id, action)
    if wait:
        await server.runs.join(run_id)
    return Response(status_code=202 if not wait else 204)


@app.get("/threads/{thread_id}/runs/{run_id}/join")
async def join_run(thread_id: UUID, run_id: UUID):
    if await server.db.get_run(thread_id, run_id) is None:
        raise HTTPException(404, f"Run {run_id} not found")
    await server.runs.join(run_id)
    return await run_result(thread_id, run_id)


@app.get("/threads/{thread_id}/runs/{run_id}/stream")
async def join_run_stream(thread_id: UUID, run_id: UUID, request: Request, cancel_on_disconnect: bool = False):
    run = await server.db.get_run(thread_id, run_id)
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    await server.redis.ping()
    after = request.headers.get("last-event-id")
    return stream_response(run, {"on_disconnect": "cancel" if cancel_on_disconnect else "continue"}, after)


# -- event streaming protocol (useStream in @langchain/react >= 1.0) -----------


def _protocol_error(command_id: Any, code: str, message: str) -> dict:
    return {"type": "error", "id": command_id, "error": code, "message": message}


@app.post("/threads/{thread_id}/stream/events")
async def thread_event_stream(thread_id: UUID, body: dict = Body(...)):
    channels = body.get("channels")
    if not isinstance(channels, list) or not channels:
        raise HTTPException(400, "channels is required and must be a non-empty array")
    bad = [repr(c) for c in channels if not is_supported_channel(c)]
    if bad:
        raise HTTPException(400, f"channels contains unsupported entries: {', '.join(bad[:5])}")
    namespaces = body.get("namespaces")
    if isinstance(namespaces, list):
        namespaces = tuple(
            tuple(ns) for ns in namespaces if isinstance(ns, list) and all(isinstance(p, str) for p in ns)
        ) or None
    else:
        namespaces = None
    depth = body.get("depth")
    depth = depth if isinstance(depth, int) and not isinstance(depth, bool) and depth >= 0 else None
    since = body.get("since")
    since = since if isinstance(since, int) and not isinstance(since, bool) and since >= 0 else None

    flt = Filter(frozenset(channels), namespaces, depth)
    await server.redis.ping()

    async def events():
        async for item in server.thread_events.subscribe(thread_id, flt, since):
            if item is None:
                yield b": heartbeat\r\n\r\n"
            else:
                yield sse(item.method, item.payload, item.seq)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/threads/{thread_id}/commands")
async def thread_command(thread_id: UUID, command: dict = Body(...)):
    command_id, method = command.get("id"), command.get("method")
    if not isinstance(command_id, int) or not isinstance(method, str):
        return JSON(
            _protocol_error(command_id, "invalid_argument", "Protocol commands must include an integer id and string method."),
            status_code=400,
        )
    params = command.get("params") if isinstance(command.get("params"), dict) else {}
    try:
        if method == "run.start":
            run = await _protocol_run_start(thread_id, params)
        elif method == "input.respond":
            run = await _protocol_input_respond(thread_id, params)
        elif method in ("subscription.subscribe", "subscription.unsubscribe", "subscription.reconnect", "agent.getTree"):
            return _protocol_error(command_id, "not_supported", f"{method} is only available over WebSocket, which this server does not support.")
        else:
            return _protocol_error(command_id, "unknown_command", f"Unknown command: {method}")
    except HTTPException as exc:
        code = "no_such_run" if exc.status_code == 404 else "invalid_argument"
        return _protocol_error(command_id, code, str(exc.detail))
    except _ProtocolError as exc:
        return _protocol_error(command_id, exc.code, str(exc))
    except (RunConflict, ValueError) as exc:
        return _protocol_error(command_id, "invalid_argument", str(exc))
    return {
        "type": "success",
        "id": command_id,
        "result": {"run_id": str(run["run_id"])},
        "meta": {"applied_through_seq": await server.thread_events.last_seq(thread_id)},
    }


class _ProtocolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


async def _ensure_thread(thread_id: UUID) -> dict:
    thread = await server.db.get_thread(thread_id)
    if thread is None:  # protocol clients may mint the thread id themselves
        thread = await server.db.create_thread(thread_id, {}, "do_nothing")
    return thread


async def _protocol_run_start(thread_id: UUID, params: dict) -> dict:
    if not params.get("assistant_id"):
        raise _ProtocolError("invalid_argument", "run.start requires an assistant_id.")
    assistant = await resolve_assistant(str(params["assistant_id"]))
    await _ensure_thread(thread_id)
    payload = {
        "input": params.get("input"),
        "config": params.get("config") or {},
        "context": params.get("context") or {},
        "metadata": params.get("metadata") or {},
        "multitask_strategy": params.get("multitaskStrategy") or params.get("multitask_strategy"),
        "protocol": "v2",
    }
    return await server.runs.create(thread_id, assistant, payload)


async def _protocol_input_respond(thread_id: UUID, params: dict) -> dict:
    entries = params.get("responses") if isinstance(params.get("responses"), list) else [params]
    if not entries or any(not isinstance(e, dict) or not isinstance(e.get("interrupt_id"), str) for e in entries):
        raise _ProtocolError("invalid_argument", "input.respond requires an interrupt_id for every response.")
    thread = await server.db.get_thread(thread_id)
    if thread is None:
        raise _ProtocolError("no_such_run", f"Thread {thread_id} not found")
    pending = {i.get("id") for items in (thread["interrupts"] or {}).values() for i in items}
    unknown = [e["interrupt_id"] for e in entries if e["interrupt_id"] not in pending]
    if unknown:
        raise _ProtocolError("no_such_interrupt", f"No pending interrupt with id {unknown[0]}")

    metadata = thread["metadata"] or {}
    assistant = await resolve_assistant(str(metadata.get("assistant_id") or metadata.get("graph_id") or ""))
    command: dict[str, Any] = {"resume": {e["interrupt_id"]: e.get("response") for e in entries}}
    if params.get("update") is not None:
        command["update"] = params["update"]
    if params.get("goto") is not None:
        command["goto"] = params["goto"]
    payload = {
        "command": command,
        "config": params.get("config") or {},
        "metadata": params.get("metadata") or {},
        "protocol": "v2",
    }
    return await server.runs.create(thread_id, assistant, payload)


# -- Agent Protocol aliases (https://github.com/langchain-ai/agent-protocol) ---


def agent_out(row: dict) -> dict:
    return {
        "agent_id": str(row["assistant_id"]),
        "name": row["name"],
        "description": row["description"],
        "metadata": {**row["metadata"], "graph_id": row["graph_id"]},
        "capabilities": {"ap.io.messages": True, "ap.io.streaming": True},
    }


@app.post("/agents/search")
async def search_agents(body: dict = Body(default_factory=dict)):
    return [agent_out(r) for r in await server.db.search_assistants(body)]


@app.get("/agents/{agent_id}")
async def get_agent(agent_id: str):
    return agent_out(await resolve_assistant(agent_id))


@app.get("/agents/{agent_id}/schemas")
async def get_agent_schemas(agent_id: str):
    schemas = await assistant_schemas(agent_id)
    return {"agent_id": agent_id, **{k: v for k, v in schemas.items() if k != "graph_id"}}


async def _run_or_404(run_id: UUID) -> dict:
    run = await server.db.get_run_by_id(run_id)
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    return run


@app.post("/runs/search")
async def search_runs(body: dict = Body(default_factory=dict)):
    return [run_out(r) for r in await server.db.search_runs(body)]


@app.get("/runs/{run_id}")
async def get_run_top(run_id: UUID):
    return run_out(await _run_or_404(run_id))


@app.delete("/runs/{run_id}", status_code=204)
async def delete_run_top(run_id: UUID):
    run = await _run_or_404(run_id)
    if await server.runs.is_active(run_id):
        await server.runs.cancel(run_id)
        await server.runs.join(run_id)
    await server.db.delete_run(run["thread_id"], run_id)
    return Response(status_code=204)


@app.get("/runs/{run_id}/wait")
async def wait_run_top(run_id: UUID):
    run = await _run_or_404(run_id)
    return await join_run(run["thread_id"], run_id)


@app.get("/runs/{run_id}/stream")
async def stream_run_top(run_id: UUID, request: Request, cancel_on_disconnect: bool = False):
    run = await _run_or_404(run_id)
    return await join_run_stream(run["thread_id"], run_id, request, cancel_on_disconnect)


@app.post("/runs/{run_id}/cancel")
async def cancel_run_top(run_id: UUID, wait: bool = False, action: str = "interrupt"):
    run = await _run_or_404(run_id)
    return await cancel_run(run["thread_id"], run_id, wait, action)


# -- store --------------------------------------------------------------------


def _namespace(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(p for p in value.split(".") if p)
    return tuple(value or ())


@app.put("/store/items", status_code=204)
async def put_item(body: dict = Body(...)):
    await server.store.aput(
        _namespace(body.get("namespace")),
        body["key"],
        body["value"],
        index=body.get("index"),
        **({"ttl": body["ttl"]} if body.get("ttl") is not None else {}),
    )
    return Response(status_code=204)


@app.get("/store/items")
async def get_item(key: str, namespace: str = ""):
    item = await server.store.aget(_namespace(namespace), key)
    if item is None:
        raise HTTPException(404, "Item not found")
    return item.dict()


@app.delete("/store/items", status_code=204)
async def delete_item(body: dict = Body(...)):
    await server.store.adelete(_namespace(body.get("namespace")), body["key"])
    return Response(status_code=204)


@app.post("/store/items/search")
async def search_items(body: dict = Body(default_factory=dict)):
    items = await server.store.asearch(
        _namespace(body.get("namespace_prefix")),
        query=body.get("query"),
        filter=body.get("filter"),
        limit=int(body.get("limit") or 10),
        offset=int(body.get("offset") or 0),
    )
    return {"items": [i.dict() for i in items]}


@app.post("/store/namespaces")
async def list_namespaces(body: dict = Body(default_factory=dict)):
    namespaces = await server.store.alist_namespaces(
        prefix=_namespace(body.get("prefix")) or None,
        suffix=_namespace(body.get("suffix")) or None,
        max_depth=body.get("max_depth"),
        limit=int(body.get("limit") or 100),
        offset=int(body.get("offset") or 0),
    )
    return {"namespaces": namespaces}
