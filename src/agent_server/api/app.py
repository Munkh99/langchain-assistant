"""FastAPI app exposing the LangGraph Agent Server REST + SSE API.

Only the subset of endpoints used by `langgraph_sdk`, `useStream` and
Agent Chat UI is implemented: assistants, threads, runs and the store.

``AGENT_SERVER_MODE`` picks the role of this process: ``api`` serves HTTP,
``queue`` executes runs (and only answers ``/ok``), ``all`` does both.
"""

import asyncio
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
from ..queue.ttl import ThreadSweeper
from ..queue.worker import QueueWorker
from ..storage.db import Database
from ..storage.redis import create_redis
from ..storage.streams import RunEvents, ThreadEvents
from . import a2a, agent_protocol, assistants, crons, mcp, metrics, runs, store, streaming, threads
from ..wire.headers import request_headers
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
    db.default_thread_ttl_minutes = settings.thread_ttl_minutes
    # store.ttl uses the store's own TTL support (expiry, refresh on read, sweeper).
    store = AsyncPostgresStore(db.pool, index=settings.store.get("index"), ttl=settings.store.get("ttl"))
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
    server.runs.http_config = settings.http
    server.worker = None
    sweeper = None
    if settings.mode in ("all", "queue"):
        server.worker = QueueWorker(
            db,
            redis,
            Executor(
                db,
                graphs,
                run_events,
                thread_events,
                max_retries=settings.max_retries,
                run_timeout_seconds=settings.run_timeout_seconds,
                webhooks=settings.webhooks,
                webhooks_enabled=not settings.http.get("disable_webhooks"),
            ),
            concurrency=settings.max_concurrent_runs,
            lease_seconds=settings.run_lease_seconds,
            heartbeat_seconds=settings.run_heartbeat_seconds,
            resume_interrupted=settings.resume_interrupted_runs,
        )
        await server.worker.start()
        # Workers sweep expired data; at least one always runs, API replicas stay request-only.
        sweeper = ThreadSweeper(
            db, checkpointer, thread_events, interval_minutes=settings.ttl_sweep_minutes, limit=settings.ttl_sweep_limit
        )
        sweeper.start()
        server.crons = crons.CronScheduler(interval=settings.cron_interval_seconds)
        server.crons.start()
        if store.ttl_config:
            await store.start_ttl_sweeper()
    logger.info("Agent server ready (mode=%s) with graphs: %s", settings.mode, ", ".join(graphs.graph_ids))
    try:
        yield
    finally:
        if sweeper is not None:
            await server.crons.stop()
            await sweeper.stop()
            await store.stop_ttl_sweeper()
        if server.worker is not None:
            # Leave a margin inside the container's stop grace period to hand runs back.
            await server.worker.stop(max(settings.graceful_shutdown_seconds - 5, 0))
        await redis.aclose()
        await db.close()


app = FastAPI(title="Agent Server", version=VERSION, lifespan=lifespan, default_response_class=JSON)


@app.middleware("http")
async def queue_mode_only_health(request: Request, call_next):
    # Queue workers run graphs only; all API traffic goes to `api` replicas.
    if getattr(server, "settings", None) and server.settings.mode == "queue" and request.url.path not in ("/ok", "/metrics"):
        return JSON({"detail": "This is a queue worker; send API requests to an api server"}, status_code=404)
    return await call_next(request)


PUBLIC_PATHS = ("/ok", "/info", "/metrics", "/docs", "/openapi.json")


@app.middleware("http")
async def remember_headers(request: Request, call_next):
    token = request_headers.set(request.headers)
    try:
        return await call_next(request)
    finally:
        request_headers.reset(token)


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


app.middleware("http")(metrics.record_request)


# Added last, so it wraps the middleware above: their responses (a 401, say) get CORS headers too.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Location", "Location", "X-Pagination-Total"],
)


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


HEALTHCHECK_TIMEOUT_SECONDS = 5


async def _check_postgres() -> None:
    async with server.db.pool.connection() as conn:
        await conn.execute("SELECT 1")


async def _check_redis() -> None:
    await server.redis.ping()


@app.get("/ok")
async def ok(check_db: int = 0):
    """Liveness, as in langgraph-api; ``?check_db=1`` also probes Postgres and Redis."""
    checks = {"postgres": _check_postgres, "redis": _check_redis}
    if not check_db:
        return {"ok": True, "services": dict.fromkeys(checks, "skipped")}
    results = await asyncio.gather(
        *(asyncio.wait_for(check(), HEALTHCHECK_TIMEOUT_SECONDS) for check in checks.values()), return_exceptions=True
    )
    services = {}
    for name, result in zip(checks, results):
        services[name] = "unhealthy" if isinstance(result, BaseException) else "healthy"
        if isinstance(result, BaseException):
            logger.warning("Healthcheck failed for %s: %s", name, result)
    healthy = all(state == "healthy" for state in services.values())
    return JSON({"ok": healthy, "services": services}, status_code=200 if healthy else 500)


@app.get("/info")
async def info():
    return {
        "version": VERSION,
        "langgraph_py_version": package_version("langgraph"),
        "flags": {
            "assistants": True,
            "crons": True,
            "langsmith": bool(os.getenv("LANGSMITH_API_KEY")),
            "langsmith_tracing_replicas": False,
            "langsmith_tracing_session_on_runs": False,
        },
        "host": {"kind": "self-hosted", "project_id": None, "host_revision_id": None, "revision_id": None, "tenant_id": None},
    }

# -- routers ------------------------------------------------------------------
# Registered in this order on purpose: it is the order routes were matched in.

for module in (assistants, threads, runs, crons, streaming, agent_protocol, store, metrics, mcp, a2a):
    app.include_router(module.router)
