"""Prometheus ``/metrics``, with langgraph-api's metric names.

- ``lg_api_http_requests_total`` / ``lg_api_http_requests_latency``: per route, method, status.
- ``lg_api_workers_max`` / ``_active`` / ``_available``: this process's run slots (0 on API servers).
- ``lg_api_num_pending_runs``, ``lg_api_num_running_runs``, ``lg_api_pending_runs_wait_time_*``:
  the whole queue, read from Postgres on each scrape. The official server exports these over
  OTLP; here they're scraped like the rest, so queue workers can autoscale on pending runs.
"""

import time

from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from starlette.routing import Match

from .common import server

router = APIRouter()
registry = CollectorRegistry()

# Always empty here; kept so dashboards built for the official server keep working.
_DEPLOYMENT = {"deployment_type": "", "project_id": "", "revision_id": ""}
_DEPLOYMENT_LABELS = tuple(_DEPLOYMENT)

http_requests = Counter(
    "lg_api_http_requests",
    "HTTP requests served",
    ("deployment_type", "method", "path", "project_id", "revision_id", "status"),
    registry=registry,
)
http_latency = Histogram(
    "lg_api_http_requests_latency",
    "HTTP request latency, in seconds",
    ("deployment_type", "method", "path", "project_id", "revision_id", "status"),
    registry=registry,
)
_gauges = {
    name: Gauge(name, description, _DEPLOYMENT_LABELS, registry=registry)
    for name, description in (
        ("lg_api_workers_max", "Run slots in this process"),
        ("lg_api_workers_active", "Run slots in use in this process"),
        ("lg_api_workers_available", "Free run slots in this process"),
        ("lg_api_num_pending_runs", "The number of runs currently pending"),
        ("lg_api_num_running_runs", "The number of runs currently running"),
        ("lg_api_pending_runs_wait_time_max", "The maximum time a run has been pending, in seconds"),
        ("lg_api_pending_runs_wait_time_med", "The median pending wait time across runs, in seconds"),
        (
            "lg_api_pending_unblocked_runs_wait_time_max",
            "The maximum time a run has been pending excluding runs blocked by another run on the same thread, in seconds",
        ),
    )
}


def _route_path(request: Request) -> str:
    """The route template (``/threads/{thread_id}``), so metrics don't get a label per id."""
    if (route := request.scope.get("route")) is not None:  # set by Starlette's router
        return getattr(route, "path", "")
    for route in request.app.router.routes:
        match, _ = route.matches(request.scope)
        if match == Match.FULL:
            return getattr(route, "path", "")
    return ""


async def record_request(request: Request, call_next):
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        labels = {**_DEPLOYMENT, "method": request.method, "path": _route_path(request), "status": str(status)}
        http_requests.labels(**labels).inc()
        http_latency.labels(**labels).observe(time.perf_counter() - started)


@router.get("/metrics", include_in_schema=False)
async def metrics():
    worker = server.worker
    slots, active = (worker.max_jobs, worker.active_jobs) if worker is not None else (0, 0)
    stats = await server.db.queue_stats()
    values = {
        "lg_api_workers_max": slots,
        "lg_api_workers_active": active,
        "lg_api_workers_available": slots - active,
        "lg_api_num_pending_runs": stats["pending"],
        "lg_api_num_running_runs": stats["running"],
        "lg_api_pending_runs_wait_time_max": stats["wait_max"],
        "lg_api_pending_runs_wait_time_med": stats["wait_med"],
        "lg_api_pending_unblocked_runs_wait_time_max": stats["unblocked_wait_max"],
    }
    for name, value in values.items():
        _gauges[name].labels(**_DEPLOYMENT).set(value)
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
