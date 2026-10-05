"""Assistants: the configured versions of each graph."""

import psycopg.errors
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Response

from .common import _uuid, assistant_out, authorize, resolve_assistant, server

router = APIRouter()


# -- assistants ---------------------------------------------------------------


@router.post("/assistants")
async def create_assistant(body: dict = Body(...)):
    if body.get("graph_id") not in server.graphs.graph_ids:
        raise HTTPException(404, f"Graph {body.get('graph_id')!r} not found")
    assistant_id = _uuid(body["assistant_id"], "assistant_id") if body.get("assistant_id") else uuid4()
    value = {
        "assistant_id": assistant_id,
        "graph_id": body["graph_id"],
        "config": body.get("config") or {},
        "context": body.get("context") or {},
        "metadata": body.get("metadata") or {},
        "if_exists": body.get("if_exists") or "raise",
        "name": body.get("name"),
    }
    await authorize("assistants", "create", value)
    body = {**body, "metadata": value["metadata"]}
    try:
        row = await server.db.create_assistant(assistant_id, body, body.get("if_exists") or "raise")
    except psycopg.errors.UniqueViolation:
        raise HTTPException(409, f"Assistant {assistant_id} already exists") from None
    return assistant_out(row)


@router.post("/assistants/search")
async def search_assistants(body: dict = Body(default_factory=dict)):
    filters = await authorize("assistants", "search", body)
    return [assistant_out(r) for r in await server.db.search_assistants(body, filters)]


@router.post("/assistants/count")
async def count_assistants(body: dict = Body(default_factory=dict)):
    body = {**body, "limit": 10_000, "offset": 0}
    filters = await authorize("assistants", "search", body)
    return len(await server.db.search_assistants(body, filters))


@router.get("/assistants/{assistant_id}")
async def get_assistant(assistant_id: str):
    return assistant_out(await resolve_assistant(assistant_id, "read"))


@router.patch("/assistants/{assistant_id}")
async def patch_assistant(assistant_id: str, body: dict = Body(...)):
    value = {k: body.get(k) for k in ("graph_id", "config", "context", "name", "version")}
    value["metadata"] = body.get("metadata") or {}
    current = await resolve_assistant(assistant_id, "update", value)
    body = {**body, "metadata": value["metadata"]}  # merged into the stored metadata
    row = await server.db.update_assistant(current["assistant_id"], body)
    return assistant_out(row)


@router.delete("/assistants/{assistant_id}", status_code=204)
async def delete_assistant(assistant_id: str):
    current = await resolve_assistant(assistant_id, "delete")
    await server.db.delete_assistant(current["assistant_id"])
    return Response(status_code=204)


@router.post("/assistants/{assistant_id}/versions")
async def assistant_versions(assistant_id: str):
    return [assistant_out(await resolve_assistant(assistant_id, "read"))]


@router.get("/assistants/{assistant_id}/graph")
async def assistant_graph(assistant_id: str, xray: str = "false"):
    assistant = await resolve_assistant(assistant_id, "read")
    graph = await server.graphs.get(assistant["graph_id"], assistant["config"])
    depth: bool | int = xray.isdigit() and int(xray) or xray.lower() == "true"
    drawable = await graph.aget_graph(xray=depth)
    return drawable.to_json()


@router.get("/assistants/{assistant_id}/schemas")
async def assistant_schemas(assistant_id: str):
    assistant = await resolve_assistant(assistant_id, "read")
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
