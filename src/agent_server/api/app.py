"""FastAPI app exposing the LangGraph Agent Server REST + SSE API.

Only the subset of endpoints used by `langgraph_sdk`, `useStream` and
Agent Chat UI is implemented: assistants, threads, runs and the store.

``AGENT_SERVER_MODE`` picks the role of this process: ``api`` serves HTTP,
``queue`` executes runs (and only answers ``/ok``), ``all`` does both.
"""

import json
import logging
import os
from contextlib import asynccontextmanager
from importlib.metadata import version as package_version

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from langgraph_sdk.auth.exceptions import HTTPException as AuthHTTPException
from redis.exceptions import RedisError

from ..auth import load_authorizer, reset_current_user, set_current_user
from ..config import load_settings
from ..graphs import GraphRegistry
from ..queue.executor import Executor
from ..queue.worker import QueueWorker
from ..storage.db import Database
from ..storage.redis import create_redis
from ..storage.streams import RunEvents, ThreadEvents
from . import agent_protocol, assistants, runs, store, streaming, threads
from .common import JSON, VERSION, server, system_assistant_id
from .run_service import RunConflict, RunService

logger = logging.getLogger("agent_server")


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
    server.auth = None
    if settings.mode != "queue":  # queue workers serve no API traffic
        server.auth = load_authorizer(settings.auth, settings.config_path.parent)
        if server.auth is None:
            logger.warning("No auth in %s: every request is allowed", settings.config_path.name)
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


PUBLIC_PATHS = ("/ok", "/info", "/docs", "/openapi.json")


@app.middleware("http")
async def authenticate(request: Request, call_next):
    # Custom auth from langgraph.json: @auth.authenticate identifies the caller of every request.
    if request.method == "OPTIONS" or request.url.path in PUBLIC_PATHS or getattr(server, "auth", None) is None:
        return await call_next(request)
    try:
        user = await server.auth.authenticate(request)
    except AuthHTTPException as exc:
        return _auth_error(exc)
    token = set_current_user(user)
    try:
        return await call_next(request)
    finally:
        reset_current_user(token)


def _auth_error(exc: AuthHTTPException) -> JSON:
    return JSON({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)


@app.exception_handler(AuthHTTPException)
async def _auth_denied(_request: Request, exc: AuthHTTPException):
    return _auth_error(exc)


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

# -- routers ------------------------------------------------------------------
# Registered in this order on purpose: it is the order routes were matched in.

for module in (assistants, threads, runs, streaming, agent_protocol, store):
    app.include_router(module.router)
