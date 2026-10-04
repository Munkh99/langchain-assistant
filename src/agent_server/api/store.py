"""Long-term memory store (backed by langgraph's AsyncPostgresStore)."""

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Response

from .common import server

router = APIRouter()


# -- store --------------------------------------------------------------------


def _namespace(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(p for p in value.split(".") if p)
    return tuple(value or ())


@router.put("/store/items", status_code=204)
async def put_item(body: dict = Body(...)):
    await server.store.aput(
        _namespace(body.get("namespace")),
        body["key"],
        body["value"],
        index=body.get("index"),
        **({"ttl": body["ttl"]} if body.get("ttl") is not None else {}),
    )
    return Response(status_code=204)


@router.get("/store/items")
async def get_item(key: str, namespace: str = ""):
    item = await server.store.aget(_namespace(namespace), key)
    if item is None:
        raise HTTPException(404, "Item not found")
    return item.dict()


@router.delete("/store/items", status_code=204)
async def delete_item(body: dict = Body(...)):
    await server.store.adelete(_namespace(body.get("namespace")), body["key"])
    return Response(status_code=204)


@router.post("/store/items/search")
async def search_items(body: dict = Body(default_factory=dict)):
    items = await server.store.asearch(
        _namespace(body.get("namespace_prefix")),
        query=body.get("query"),
        filter=body.get("filter"),
        limit=int(body.get("limit") or 10),
        offset=int(body.get("offset") or 0),
    )
    return {"items": [i.dict() for i in items]}


@router.post("/store/namespaces")
async def list_namespaces(body: dict = Body(default_factory=dict)):
    namespaces = await server.store.alist_namespaces(
        prefix=_namespace(body.get("prefix")) or None,
        suffix=_namespace(body.get("suffix")) or None,
        max_depth=body.get("max_depth"),
        limit=int(body.get("limit") or 100),
        offset=int(body.get("offset") or 0),
    )
    return {"namespaces": namespaces}
