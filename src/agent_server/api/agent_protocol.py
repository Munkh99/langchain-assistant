"""Agent Protocol aliases (https://github.com/langchain-ai/agent-protocol)."""

from uuid import UUID

from fastapi import APIRouter, Body, HTTPException, Request, Response

from .assistants import assistant_schemas
from .common import authorize, get_thread_or_404, resolve_assistant, run_out, server
from .runs import cancel_run, join_run, join_run_stream

router = APIRouter()


# -- Agent Protocol aliases (https://github.com/langchain-ai/agent-protocol) ---


def agent_out(row: dict) -> dict:
    return {
        "agent_id": str(row["assistant_id"]),
        "name": row["name"],
        "description": row["description"],
        "metadata": {**row["metadata"], "graph_id": row["graph_id"]},
        "capabilities": {"ap.io.messages": True, "ap.io.streaming": True},
    }


@router.post("/agents/search")
async def search_agents(body: dict = Body(default_factory=dict)):
    filters = await authorize("assistants", "search", body)
    return [agent_out(r) for r in await server.db.search_assistants(body, filters)]


@router.get("/agents/{agent_id}")
async def get_agent(agent_id: str):
    return agent_out(await resolve_assistant(agent_id, "read"))


@router.get("/agents/{agent_id}/schemas")
async def get_agent_schemas(agent_id: str):
    schemas = await assistant_schemas(agent_id)
    return {"agent_id": agent_id, **{k: v for k, v in schemas.items() if k != "graph_id"}}


async def _run_or_404(run_id: UUID) -> dict:
    run = await server.db.get_run_by_id(run_id)
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    return run


@router.post("/runs/search")
async def search_runs(body: dict = Body(default_factory=dict)):
    filters = await authorize("threads", "search", body)
    return [run_out(r) for r in await server.db.search_runs(body, filters)]


@router.get("/runs/{run_id}")
async def get_run_top(run_id: UUID):
    run = await _run_or_404(run_id)
    await get_thread_or_404(run["thread_id"], "read", {"run_id": run_id})
    return run_out(run)


@router.delete("/runs/{run_id}", status_code=204)
async def delete_run_top(run_id: UUID):
    run = await _run_or_404(run_id)
    await get_thread_or_404(run["thread_id"], "delete", {"run_id": run_id})
    if await server.runs.is_active(run_id):
        await server.runs.cancel(run_id)
        await server.runs.join(run_id)
    await server.db.delete_run(run["thread_id"], run_id)
    return Response(status_code=204)


@router.get("/runs/{run_id}/wait")
async def wait_run_top(run_id: UUID):
    run = await _run_or_404(run_id)
    return await join_run(run["thread_id"], run_id)


@router.get("/runs/{run_id}/stream")
async def stream_run_top(run_id: UUID, request: Request, cancel_on_disconnect: bool = False):
    run = await _run_or_404(run_id)
    return await join_run_stream(run["thread_id"], run_id, request, cancel_on_disconnect)


@router.post("/runs/{run_id}/cancel")
async def cancel_run_top(run_id: UUID, wait: bool = False, action: str = "interrupt"):
    run = await _run_or_404(run_id)
    return await cancel_run(run["thread_id"], run_id, wait, action)
