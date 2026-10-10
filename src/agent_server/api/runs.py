"""Runs on a thread or stateless: background, streamed, waited on."""

from uuid import UUID, uuid4

from fastapi import APIRouter, Body, HTTPException, Request, Response

from ..auth import matches
from .common import (
    JSON,
    _uuid,
    authorize,
    authorize_run,
    get_thread_or_404,
    resolve_run_assistant,
    run_location,
    run_out,
    run_result,
    server,
    stream_response,
)

router = APIRouter()


# -- runs ---------------------------------------------------------------------


async def _prepare_thread(thread_id: UUID, body: dict, filters: dict | None) -> None:
    thread = await server.db.get_thread(thread_id)
    if thread is None:
        if body.get("if_not_exists") != "create":
            raise HTTPException(404, f"Thread {thread_id} not found")
        # A thread created for the run carries the run's (auth) metadata, so its creator can see it.
        thread = await server.db.create_thread(thread_id, body.get("metadata") or {}, "do_nothing")
    if not matches(thread["metadata"], filters):
        raise HTTPException(404, f"Thread {thread_id} not found")


async def _create_run(thread_id: UUID | None, body: dict) -> dict:
    if thread_id is None and body.get("thread_id"):  # Agent Protocol puts it in the body
        thread_id = _uuid(body["thread_id"], "thread_id")
    assistant_id = body.get("assistant_id") or body.get("agent_id")
    if not assistant_id and len(server.graphs.graph_ids) == 1:
        assistant_id = server.graphs.graph_ids[0]
    assistant = await resolve_run_assistant(str(assistant_id or ""))
    body, filters = await authorize_run(thread_id, assistant, body)
    temporary = False
    if thread_id is None:  # stateless run on a throwaway thread
        thread_id = uuid4()
        await server.db.create_thread(thread_id, body.get("metadata") or {}, "raise")
        temporary = (body.get("on_completion") or "delete") == "delete"
    else:
        await _prepare_thread(thread_id, body, filters)
    return await server.runs.create(thread_id, assistant, body, temporary=temporary)


@router.post("/threads/{thread_id}/runs")
async def create_background_run(thread_id: UUID, body: dict = Body(...)):
    run = await _create_run(thread_id, body)
    return JSON(run_out(run), headers={"Content-Location": f"/threads/{thread_id}/runs/{run['run_id']}"})


@router.post("/threads/{thread_id}/runs/stream")
async def create_stream_run(thread_id: UUID, body: dict = Body(...)):
    await server.redis.ping()  # fail with 503 before creating a run nobody can watch
    return stream_response(await _create_run(thread_id, body), body)


@router.post("/threads/{thread_id}/runs/wait")
async def create_wait_run(thread_id: UUID, body: dict = Body(...)):
    run = await _create_run(thread_id, body)
    await server.runs.join(run["run_id"])
    return JSON(await run_result(thread_id, run["run_id"]), headers=run_location(thread_id, run["run_id"]))


@router.post("/runs")
async def create_stateless_background_run(body: dict = Body(...)):
    run = await _create_run(None, body)
    return JSON(run_out(run), headers={"Content-Location": f"/runs/{run['run_id']}"})


@router.post("/runs/stream")
async def create_stateless_stream_run(body: dict = Body(...)):
    await server.redis.ping()
    return stream_response(await _create_run(None, body), body)


@router.post("/runs/wait")
async def create_stateless_wait_run(body: dict = Body(...)):
    run = await _create_run(None, body)
    headers = run_location(run["thread_id"], run["run_id"])
    if not run["kwargs"].get("temporary"):
        await server.runs.join(run["run_id"])
        return JSON(await run_result(run["thread_id"], run["run_id"]), headers=headers)
    await server.runs.join(run["run_id"])
    # The thread is deleted by now, so answer from the last streamed values.
    for _id, event, data in reversed(await server.run_events.entries(run["run_id"])):
        if event == "values":
            return Response(data, media_type="application/json", headers=headers)
        if event == "error":
            return Response(b'{"__error__":' + data + b"}", media_type="application/json", headers=headers)
    return JSON({}, headers=headers)


@router.post("/runs/batch")
async def create_stateless_run_batch(body: list[dict] = Body(...)):
    """Several stateless background runs in one request."""
    return [run_out(await _create_run(None, payload)) for payload in body]


@router.post("/runs/cancel", status_code=204)
async def cancel_runs(body: dict = Body(...), action: str = "interrupt"):
    """Cancel runs by id on one thread, or every run in a status ('pending', 'running', 'all')."""
    action = action if action in ("interrupt", "rollback") else "interrupt"
    status = (body.get("status") or "").lower() or None
    if status:
        if status not in ("pending", "running", "all"):
            raise HTTPException(422, "Invalid status: must be 'pending', 'running', or 'all'")
        if body.get("thread_id") or body.get("run_ids"):
            raise HTTPException(422, "When providing a 'status', 'thread_id' and 'run_ids' must be omitted.")
        filters = await authorize("threads", "update", {"action": action})
        statuses = ["pending", "running"] if status == "all" else [status]
        targets = await server.db.runs_with_status(statuses, filters)
    else:
        thread_id = _uuid(body.get("thread_id") or "", "thread_id")
        await get_thread_or_404(thread_id, "update", {"action": action})
        targets = [run for rid in body.get("run_ids") or [] if (run := await server.db.get_run(thread_id, _uuid(rid, "run_id")))]
    for run in targets:
        await server.runs.cancel(run["run_id"], action)
    return Response(status_code=204)


@router.get("/threads/{thread_id}/runs")
async def list_runs(thread_id: UUID, limit: int = 10, offset: int = 0, status: str | None = None):
    await get_thread_or_404(thread_id)
    return [run_out(r) for r in await server.db.list_runs(thread_id, limit, offset, status)]


@router.get("/threads/{thread_id}/runs/{run_id}")
async def get_run(thread_id: UUID, run_id: UUID):
    await get_thread_or_404(thread_id, "read", {"run_id": run_id})
    run = await server.db.get_run(thread_id, run_id)
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    return run_out(run)


@router.delete("/threads/{thread_id}/runs/{run_id}", status_code=204)
async def delete_run(thread_id: UUID, run_id: UUID):
    await get_thread_or_404(thread_id, "delete", {"run_id": run_id})
    run = await server.db.get_run(thread_id, run_id)
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    if await server.runs.is_active(run_id):
        raise HTTPException(409, "Cannot delete an active run; cancel it first")
    await server.db.delete_run(thread_id, run_id)
    return Response(status_code=204)


@router.post("/threads/{thread_id}/runs/{run_id}/cancel")
async def cancel_run(thread_id: UUID, run_id: UUID, wait: bool = False, action: str = "interrupt"):
    if action not in ("interrupt", "rollback"):
        raise HTTPException(422, "action must be 'interrupt' or 'rollback'")
    await get_thread_or_404(thread_id, "update", {"run_id": run_id, "action": action})
    run = await server.db.get_run(thread_id, run_id)
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    await server.runs.cancel(run_id, action)
    if wait:
        await server.runs.join(run_id)
    return Response(status_code=202 if not wait else 204)


@router.get("/threads/{thread_id}/runs/{run_id}/join")
async def join_run(thread_id: UUID, run_id: UUID):
    await get_thread_or_404(thread_id, "read", {"run_id": run_id})
    if await server.db.get_run(thread_id, run_id) is None:
        raise HTTPException(404, f"Run {run_id} not found")
    await server.runs.join(run_id)
    return JSON(await run_result(thread_id, run_id), headers=run_location(thread_id, run_id))


@router.get("/threads/{thread_id}/runs/{run_id}/stream")
async def join_run_stream(thread_id: UUID, run_id: UUID, request: Request, cancel_on_disconnect: bool = False):
    await get_thread_or_404(thread_id, "read", {"run_id": run_id})
    run = await server.db.get_run(thread_id, run_id)
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    await server.redis.ping()
    after = request.headers.get("last-event-id")
    return stream_response(run, {"on_disconnect": "cancel" if cancel_on_disconnect else "continue"}, after)
