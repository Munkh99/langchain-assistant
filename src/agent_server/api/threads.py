"""Threads: conversations, their state and checkpoint history."""

from uuid import UUID, uuid4

from fastapi import APIRouter, Body, HTTPException, Query, Request, Response

from ..queue.executor import sync_thread
from ..wire.state import snapshot_to_thread_state
from ..auth import matches
from .common import _uuid, authorize, get_thread_or_404, graph_for_thread, page, paginated, server, thread_out

router = APIRouter()


def _ttl_minutes(ttl) -> float | None:
    """A thread's ``ttl``: minutes, or ``{"ttl": minutes, "strategy": "delete"}`` as the SDK sends it."""
    if ttl is None:
        return None
    if isinstance(ttl, dict):
        if ttl.get("strategy", "delete") != "delete":
            raise HTTPException(422, f"ttl strategy {ttl['strategy']!r} is not supported (keep_latest isn't); use 'delete'")
        ttl = ttl.get("ttl")
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or ttl <= 0:
        raise HTTPException(422, "ttl must be a positive number of minutes")
    return float(ttl)


# -- threads ------------------------------------------------------------------


@router.post("/threads")
async def create_thread(body: dict = Body(default_factory=dict)):
    thread_id = _uuid(body["thread_id"], "thread_id") if body.get("thread_id") else uuid4()
    value = {"thread_id": thread_id, "metadata": body.get("metadata") or {}, "if_exists": body.get("if_exists") or "raise"}
    filters = await authorize("threads", "create", value)
    ttl_minutes = _ttl_minutes(body.get("ttl"))
    row = await server.db.create_thread(thread_id, value["metadata"], value["if_exists"], ttl_minutes)
    if row is None or not matches(row["metadata"], filters):  # never hand back someone else's thread
        raise HTTPException(409, f"Thread {thread_id} already exists")
    return thread_out(row)


@router.post("/threads/search")
async def search_threads(body: dict = Body(default_factory=dict)):
    filters = await authorize("threads", "search", body)
    offset, limit = page(body)
    rows = await server.db.search_threads({**body, "limit": limit + 1}, filters)
    return paginated(rows, offset, limit, thread_out, body.get("select"))


@router.post("/threads/count")
async def count_threads(body: dict = Body(default_factory=dict)):
    filters = await authorize("threads", "search", body)
    return await server.db.count_threads(body, filters)


@router.get("/threads/{thread_id}")
async def get_thread(thread_id: UUID):
    return thread_out(await get_thread_or_404(thread_id))


@router.patch("/threads/{thread_id}")
async def patch_thread(thread_id: UUID, body: dict = Body(...)):
    value = {"metadata": body.get("metadata") or {}}
    ttl_minutes = _ttl_minutes(body.get("ttl"))
    await get_thread_or_404(thread_id, "update", value)
    fields = {"ttl_minutes": ttl_minutes} if ttl_minutes is not None else {}
    row = await server.db.update_thread(thread_id, metadata_patch=value["metadata"], **fields)
    return thread_out(row)


@router.delete("/threads/{thread_id}", status_code=204)
async def delete_thread(thread_id: UUID):
    await get_thread_or_404(thread_id, "delete")
    for run in await server.db.active_runs(thread_id):
        await server.runs.cancel(run["run_id"])
    await server.graphs.checkpointer.adelete_thread(str(thread_id))
    await server.db.delete_thread(thread_id)
    await server.thread_events.delete(thread_id)
    return Response(status_code=204)


@router.post("/threads/{thread_id}/copy")
async def copy_thread(thread_id: UUID):
    """A new thread with the same metadata and full checkpoint history (409 if the source isn't found)."""
    new_id = uuid4()
    filters = await authorize("threads", "read", {"thread_id": thread_id})
    await authorize("threads", "create", {"thread_id": new_id})  # the caller must be allowed to create threads
    source = await server.db.get_thread(thread_id)
    if source is None or not matches(source["metadata"], filters):
        raise HTTPException(409, f"Thread {thread_id} not found")
    row = await server.db.copy_thread(thread_id, new_id)
    try:
        await server.graphs.checkpointer.acopy_thread(str(thread_id), str(new_id))
    except NotImplementedError:  # langgraph-checkpoint-postgres 3.1 doesn't implement it yet
        await server.db.copy_checkpoints(thread_id, new_id)
    return thread_out(row)


@router.get("/threads/{thread_id}/state")
async def get_thread_state(thread_id: UUID, subgraphs: bool = False):
    thread = await get_thread_or_404(thread_id)
    state = await server.runs.thread_state(thread, subgraphs=subgraphs)
    return state or _empty_state()


@router.get("/threads/{thread_id}/state/{checkpoint_id}")
async def get_thread_state_at(thread_id: UUID, checkpoint_id: str, subgraphs: bool = False):
    thread = await get_thread_or_404(thread_id)
    state = await server.runs.thread_state(thread, subgraphs=subgraphs, checkpoint={"checkpoint_id": checkpoint_id})
    return state or _empty_state()


@router.post("/threads/{thread_id}/state/checkpoint")
async def post_thread_state_at(thread_id: UUID, body: dict = Body(...)):
    thread = await get_thread_or_404(thread_id)
    checkpoint = {k: v for k, v in (body.get("checkpoint") or {}).items() if k != "thread_id"}
    state = await server.runs.thread_state(thread, subgraphs=bool(body.get("subgraphs")), checkpoint=checkpoint)
    return state or _empty_state()


@router.post("/threads/{thread_id}/state")
async def update_thread_state(thread_id: UUID, body: dict = Body(...)):
    thread = await get_thread_or_404(thread_id, "update")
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
    checkpoint = new_config["configurable"]
    return {"checkpoint": checkpoint, "configurable": checkpoint, "checkpoint_id": checkpoint.get("checkpoint_id")}


@router.get("/threads/{thread_id}/history", operation_id="get_thread_history")
@router.post("/threads/{thread_id}/history", operation_id="post_thread_history")
async def thread_history(thread_id: UUID, request: Request, limit: int = Query(1), before: str | None = None):
    body = (await request.json() if await request.body() else {}) if request.method == "POST" else {}
    thread = await get_thread_or_404(thread_id)
    graph = await server.runs.graph_for_thread(thread)
    if graph is None:
        return []
    configurable = {"thread_id": str(thread_id)}
    configurable.update({k: v for k, v in (body.get("checkpoint") or {}).items() if k != "thread_id"})
    before = body.get("before") or before  # POST: body; GET: query string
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
