"""A2A agent cards: one per assistant, describing its A2A endpoint and input."""

import os

from fastapi import Request

from ..common import VERSION
from .convert import INVALID_PARAMS, A2AError
from .tasks import HISTORY_SCOPE_HEADER, get_assistant, input_schema

DEFAULT_MODES = ["application/json", "text/plain"]
HISTORY_SCOPE_EXTENSION = {
    "uri": "https://langchain.com/a2a/extensions/history-scope/v1",
    "description": "Choose task-only or full-context response history",
    "required": False,
    "params": {
        "header": HISTORY_SCOPE_HEADER,
        "values": ["context", "task"],
        "default": "context",
        "methods": ["SendMessage", "GetTask", "ListTasks"],
    },
}


def _modes(a2a: dict, key: str) -> list[str]:
    modes = a2a.get(key)
    if modes is None:
        return list(DEFAULT_MODES)
    if not isinstance(modes, list) or not modes or not all(isinstance(m, str) and m.strip() for m in modes):
        raise A2AError(INVALID_PARAMS, f"Assistant metadata.a2a.{key} must be a non-empty array of strings.")
    return [m.strip() for m in modes]


def base_url(request: Request, assistant_id: str) -> str:
    """LANGGRAPH_API_URL, else the URL the client used (keeping any mount prefix)."""
    if configured := os.getenv("LANGGRAPH_API_URL"):
        return configured.rstrip("/")
    scheme = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.url.hostname or "localhost"
    if ":" in host:
        host = f"[{host}]"
    port = request.url.port
    path = request.url.path.rstrip("/")
    for suffix in ("/.well-known/agent-card.json", "/.well-known/agent.json", f"/a2a/{assistant_id}"):
        path = path.removesuffix(suffix)
    default_port = {"http": 80, "https": 443}.get(scheme)
    netloc = host if port is None or port == default_port else f"{host}:{port}"
    return f"{scheme}://{netloc}{path}"


async def agent_card(assistant_id: str, request: Request) -> dict:
    assistant = await get_assistant(assistant_id)
    schema = await input_schema(assistant) or {}
    metadata = assistant.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise A2AError(INVALID_PARAMS, "Assistant metadata must be an object.")
    a2a = metadata.get("a2a")
    if a2a is None:
        a2a = {}
    elif not isinstance(a2a, dict):
        raise A2AError(INVALID_PARAMS, "Assistant metadata.a2a must be an object.")
    input_modes, output_modes = _modes(a2a, "input_modes"), _modes(a2a, "output_modes")
    name = assistant["name"]
    description = assistant.get("description") or f"{name} assistant"
    url = f"{base_url(request, assistant_id)}/a2a/{assistant_id}"
    properties = schema.get("properties") or {}
    return {
        "name": name,
        "description": description,
        "url": url,
        "supportedInterfaces": [{"url": url, "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}],
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": False,
            "extensions": [HISTORY_SCOPE_EXTENSION],
        },
        "defaultInputModes": input_modes,
        "defaultOutputModes": output_modes,
        "skills": [{
            "id": f"{assistant_id}-main",
            "name": f"{name} Capabilities",
            "description": description,
            "tags": ["assistant", "langgraph"],
            "examples": [],
            "inputModes": input_modes,
            "outputModes": output_modes,
            "metadata": {"inputSchema": {
                "required": schema.get("required") or [],
                "properties": sorted(properties),
                "supportsA2A": "messages" in properties,
            }},
        }],
        "version": VERSION,
    }
