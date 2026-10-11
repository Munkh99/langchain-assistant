"""A2A <-> LangGraph conversion: message parts to graph input, messages to A2A parts and history.

Parts are told apart by key ('text', 'file', 'data'), never by 'kind'. Text-only messages
become one LangChain message per text part (sharing the A2A messageId); a message with a
file part becomes one message with content blocks. Data parts become top-level input keys.
"""

import base64
import binascii
import os
from datetime import UTC, datetime
from uuid import uuid4

ROLE_USER, ROLE_AGENT = "ROLE_USER", "ROLE_AGENT"
SUBMITTED, WORKING, COMPLETED = "TASK_STATE_SUBMITTED", "TASK_STATE_WORKING", "TASK_STATE_COMPLETED"
FAILED, CANCELED, INPUT_REQUIRED = "TASK_STATE_FAILED", "TASK_STATE_CANCELED", "TASK_STATE_INPUT_REQUIRED"
REJECTED, AUTH_REQUIRED = "TASK_STATE_REJECTED", "TASK_STATE_AUTH_REQUIRED"
TERMINAL_STATES = frozenset((COMPLETED, FAILED, CANCELED, REJECTED))

# v1 enum -> v0.x spelling, used when a request came in under a legacy method name.
LEGACY_ROLES = {ROLE_USER: "user", ROLE_AGENT: "agent"}
LEGACY_STATES = {
    f"TASK_STATE_{name.upper().replace('-', '_')}": name
    for name in (
        "submitted", "working", "completed", "failed", "canceled", "input-required", "rejected", "auth-required"
    )
}
STATES_BY_LEGACY = {legacy: state for state, legacy in LEGACY_STATES.items()}

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
TASK_NOT_FOUND, TASK_NOT_CANCELABLE, UNSUPPORTED_OPERATION = -32001, -32002, -32004
CONTENT_TYPE_NOT_SUPPORTED, INVALID_AGENT_RESPONSE = -32005, -32006

A2UI_MIME_TYPES = ("application/json+a2ui", "application/a2ui+json")
_PART_KEYS = ("text", "file", "data")
_ONLY_PARTS = "A2A agents support 'text', 'data', and 'file' parts only."


class A2AError(Exception):
    """A JSON-RPC error: ``code``, ``message`` and optional ``data``."""

    def __init__(self, code: int, message: str, data: dict | None = None):
        super().__init__(message)
        self.code, self.message, self.data = code, message, data

    def body(self) -> dict:
        return {"code": self.code, "message": self.message, **({"data": self.data} if self.data is not None else {})}


def now() -> str:
    return datetime.now(UTC).isoformat()


def to_legacy(obj):
    """The v0.x form of a response: role/state values renamed, ``{"result": {"task": X}}`` unwrapped."""
    if isinstance(obj, list):
        return [to_legacy(item) for item in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for key, value in obj.items():
        if key == "result" and isinstance(value, dict) and list(value) == ["task"]:
            value = value["task"]
        if key == "role" and isinstance(value, str):
            out[key] = LEGACY_ROLES.get(value, value)
        elif key == "state" and isinstance(value, str):
            out[key] = LEGACY_STATES.get(value, value)
        else:
            out[key] = to_legacy(value)
    return out


# -- A2A message -> graph input ----------------------------------------------------


def normalize_role(role):
    return {"user": ROLE_USER, "agent": ROLE_AGENT}.get(role, role) if isinstance(role, str) else role


def _is_a2ui(part: dict) -> bool:
    metadata = part.get("metadata")
    return "data" in part and isinstance(metadata, dict) and metadata.get("mimeType") in A2UI_MIME_TYPES


def is_message_part(part) -> bool:
    """Parts that need a 'messages' field in the graph input (data parts don't)."""
    return isinstance(part, dict) and ("text" in part or "file" in part or _is_a2ui(part))


def _file_block(file) -> dict:
    if not isinstance(file, dict):
        raise A2AError(CONTENT_TYPE_NOT_SUPPORTED, "FilePart must contain a 'file' object with 'bytes' or 'uri'.")
    has_bytes, has_uri = file.get("bytes") is not None, file.get("uri") is not None
    if not has_bytes and not has_uri:
        raise A2AError(CONTENT_TYPE_NOT_SUPPORTED, "FilePart 'file' must contain either 'bytes' or 'uri'.")
    if has_bytes and has_uri:
        raise A2AError(CONTENT_TYPE_NOT_SUPPORTED, "FilePart 'file' must contain only one of 'bytes' or 'uri'.")
    mime = file.get("mimeType")
    kind = str(mime).split("/")[0].strip().lower() if mime else ""
    block = {"type": kind if kind in ("image", "audio", "video") else "file"}
    if has_bytes:
        block["base64"] = file["bytes"]  # passed through as sent
    else:
        block["url"] = file["uri"]  # never fetched
    if mime:
        block["mime_type"] = mime
    if file.get("name"):
        block["extras"] = {"filename": file["name"]}
    return block


def message_input(
    message: dict, *, task_id: str | None = None, task_start_id: str | None = None, extensions: list[str] = ()
) -> dict:
    """Graph input for an A2A message. Each message is stamped with the task it belongs to
    (``additional_kwargs.a2a``), so history can attribute it later."""
    metadata = message.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise A2AError(INVALID_PARAMS, "Invalid A2A message metadata")
    lc_role = "human" if normalize_role(message.get("role")) == ROLE_USER else "assistant"
    parts = message["parts"]
    as_blocks = any(isinstance(p, dict) and ("file" in p or _is_a2ui(p)) for p in parts)
    messages, blocks, data = [], [], {}
    for part in parts:
        if not isinstance(part, dict):
            raise A2AError(CONTENT_TYPE_NOT_SUPPORTED, f"Each message part must be an object. {_ONLY_PARTS}")
        present = [key for key in _PART_KEYS if key in part]
        if len(present) > 1:
            raise A2AError(
                CONTENT_TYPE_NOT_SUPPORTED,
                f"Each message part must contain exactly one of 'text', 'file', or 'data'. Got multiple: {present}.",
            )
        if not present:
            raise A2AError(CONTENT_TYPE_NOT_SUPPORTED, f"Unsupported part type. {_ONLY_PARTS}")
        if "text" in part:
            if as_blocks:
                blocks.append({"type": "text", "text": part["text"]})
            else:
                messages.append({"role": lc_role, "content": part["text"], "id": message["messageId"]})
        elif "file" in part:
            blocks.append(_file_block(part["file"]))
        elif _is_a2ui(part):
            raise A2AError(INVALID_PARAMS, "A2UI is not enabled for this agent")
        elif isinstance(part["data"], dict):
            data.update(part["data"])
        else:
            raise A2AError(CONTENT_TYPE_NOT_SUPPORTED, "DataPart must contain a JSON object in the 'data' field")
    if as_blocks:
        messages = [{"role": lc_role, "content": blocks, "id": message["messageId"]}]
    stamp = {"task_id": task_id, "task_start_id": task_start_id, "metadata": metadata, "extensions": list(extensions)}
    stamp = {k: v for k, v in stamp.items() if v}
    if stamp:
        for msg in messages:
            msg["additional_kwargs"] = {"a2a": stamp}
    if not messages and not data:
        raise A2AError(CONTENT_TYPE_NOT_SUPPORTED, "Message must contain at least one valid text, data, or file part")
    graph_input: dict = {"messages": messages} if messages else {}
    graph_input.update(data)
    return graph_input


# -- LangGraph messages -> A2A ------------------------------------------------------


def _norm(value) -> str:
    return str(value).lower().replace("_", "").replace("-", "") if value else ""


def message_role(msg) -> str | None:
    """ROLE_USER, ROLE_AGENT, or None for internal messages (system, tool, ...)."""
    if not isinstance(msg, dict):
        return None
    kind, role = _norm(msg.get("type")), _norm(msg.get("role"))
    by_type = None
    if kind in ("human", "humanmessage", "humanmessagechunk"):
        by_type = ROLE_USER
    elif kind in ("ai", "aimessage", "aimessagechunk"):
        by_type = ROLE_AGENT
    elif kind and kind not in ("chat", "chatmessage", "chatmessagechunk"):
        return None
    by_role = {"human": ROLE_USER, "user": ROLE_USER, "agent": ROLE_AGENT, "assistant": ROLE_AGENT}.get(role)
    if role and by_role is None:
        return None
    if by_type and by_role and by_type != by_role:
        return None
    return by_type or by_role


def _invalid(message: str) -> A2AError:
    return A2AError(INVALID_AGENT_RESPONSE, message)


def _file_part(block: dict) -> dict:
    source = next((key for key in ("base64", "data", "url") if block.get(key) is not None), None)
    if source is None:
        raise _invalid("Media content blocks must contain 'base64', 'data', or 'url'.")
    file: dict = {}
    if source == "url":
        if not isinstance(block["url"], str) or not block["url"]:
            raise _invalid("Media content block 'url' must be a non-empty string.")
        file["uri"] = block["url"]
    else:
        value = block[source]
        if isinstance(value, (bytes, bytearray)):
            value = base64.b64encode(value).decode()
        if not isinstance(value, str):
            raise _invalid(f"Media content block '{source}' must be base64-encoded text or bytes.")
        cleaned = "".join(value.split())
        cleaned += "=" * (-len(cleaned) % 4)
        try:
            raw = base64.b64decode(cleaned.replace("-", "+").replace("_", "/"), validate=True)
        except (binascii.Error, ValueError):
            raise _invalid(f"Media content block '{source}' must contain valid base64 data.") from None
        file["bytes"] = base64.b64encode(raw).decode()
    mime = block.get("mime_type")
    if mime is not None:
        if not isinstance(mime, str):
            raise _invalid("Media content block 'mime_type' must be a string.")
        if mime:
            file["mimeType"] = mime
    name = block.get("filename")
    if name is None and isinstance(block.get("extras"), dict):
        name = block["extras"].get("filename")
    if name is not None:
        if not isinstance(name, str):
            raise _invalid("Media content block filename must be a string.")
        if name:
            file["name"] = name
    return {"kind": "file", "file": file}


def content_parts(content) -> list[dict]:
    """A2A parts for LangChain message content (text and media; other blocks are dropped)."""
    if isinstance(content, str):
        return [{"kind": "text", "text": content}]
    if content is None:
        return []
    if not isinstance(content, list):
        return [{"kind": "text", "text": str(content)}]
    parts: list[dict] = []
    text: list[str] = []

    def flush():
        if text:
            parts.append({"kind": "text", "text": "".join(text)})
            text.clear()

    for block in content:
        if isinstance(block, str):
            text.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            if isinstance(block.get("text"), str):
                text.append(block["text"])
        elif isinstance(block, dict) and block.get("type") in ("image", "audio", "video", "file"):
            flush()
            parts.append(_file_part(block))
    flush()
    return parts


def has_content(parts: list[dict]) -> bool:
    return any(p.get("kind") in ("data", "file") or (p.get("kind") == "text" and p.get("text")) for p in parts)


def _allowed_tool(name) -> bool:
    allowed = os.getenv("A2A_ALLOWED_TOOL_CALL_RESULTS")
    return not allowed or name in {n.strip() for n in allowed.split(",") if n.strip()}


def tool_result(msg: dict) -> dict | None:
    """``{toolCallId, content?, name?, status?}`` for a tool message, if it may be published."""
    call_id = msg.get("tool_call_id")
    if not isinstance(call_id, str) or not call_id or not _allowed_tool(msg.get("name")):
        return None
    result = {"toolCallId": call_id}
    if msg.get("content") is not None and msg.get("content") != "":
        result["content"] = msg["content"]
    for key in ("name", "status"):
        if isinstance(msg.get(key), str) and msg[key]:
            result[key] = msg[key]
    return result


def agent_message(text: str, task_id: str, context_id: str | None = None) -> dict:
    msg = {"kind": "message", "role": ROLE_AGENT, "parts": [{"kind": "text", "text": text}],
           "messageId": str(uuid4()), "taskId": task_id}
    if context_id is not None:
        msg["contextId"] = context_id
    return msg


def history(
    messages: list,
    *,
    task_id: str,
    context_id: str,
    scope: str,
    length: int | None,
    start_ids: dict[str, str] | None,
) -> list[dict]:
    """A2A history of a thread's messages, each attributed to the task that produced it.

    A user message stamped by A2A switches the current task (by ``task_id``, or
    ``task_start_id`` looked up in ``start_ids``); the replies after it belong to that task.
    Unstamped messages belong to the requested task in 'context' scope.
    """
    current = task_id if scope == "context" else None
    known = set(start_ids.values()) if start_ids is not None else None
    out = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        kwargs = msg.get("additional_kwargs")
        a2a = kwargs.get("a2a") if isinstance(kwargs, dict) else None
        a2a = a2a if isinstance(a2a, dict) else {}
        stamped_id, start_id = a2a.get("task_id"), a2a.get("task_start_id")
        if isinstance(stamped_id, str) and stamped_id:
            current = stamped_id if known is None or stamped_id == task_id or stamped_id in known else None
        elif isinstance(start_id, str) and start_id:
            if start_ids is not None:
                current = start_ids.get(start_id)
            elif scope == "task":
                current = None
        if current is None:
            continue
        role = message_role(msg)
        if role is None:
            result = tool_result(msg)
            if result is None:
                continue
            role, parts = ROLE_AGENT, [{"kind": "data", "data": {"tool_results": [result]}}]
        else:
            parts = content_parts(msg.get("content", ""))
            if role == ROLE_AGENT and not has_content(parts):
                continue
            if role == ROLE_USER and not parts:
                parts = [{"kind": "text", "text": ""}]
        out.append({"kind": "message", "role": role, "parts": parts, "messageId": msg.get("id") or str(uuid4()),
                    "taskId": current, "contextId": context_id})
    if scope == "task":
        out = [m for m in out if m["taskId"] == task_id]
    if length is None:
        return out
    return out[-length:] if length else []


def current_turn(messages: list) -> list:
    """The messages after the last user message (all of them if there is none)."""
    last_user = max((i for i, m in enumerate(messages) if message_role(m) == ROLE_USER), default=-1)
    return messages[last_user + 1:]


def reply_parts(result, turn: list | None = None) -> list[dict]:
    """The response artifact's parts: the newest agent message with content in this turn."""
    messages = result.get("messages") if isinstance(result, dict) else None
    if (isinstance(result, dict) and "__error__" in result) or not isinstance(messages, list) or not messages:
        return [{"kind": "text", "text": str(result)}]
    for msg in reversed(turn if turn is not None else current_turn(messages)):
        if isinstance(msg, dict) and message_role(msg) == ROLE_AGENT and "content" in msg:
            parts = content_parts(msg["content"])
            if has_content(parts):
                return parts
    return [{"kind": "text", "text": ""}]


def response_artifact(assistant_id: str, parts: list[dict]) -> dict:
    return {"artifactId": str(uuid4()), "name": "Assistant Response",
            "description": f"Response from assistant {assistant_id}", "parts": parts}


def interrupt_artifact(interrupts: list) -> dict:
    parts = []
    for item in interrupts:
        item = item if isinstance(item, dict) else {"value": item}
        data = {"id": item.get("id"), "value": item.get("value")}
        if item.get("response_schema") is not None:
            data["response_schema"] = item["response_schema"]
        parts.append({"kind": "data", "data": data})
    return {"artifactId": str(uuid4()), "name": "Interrupt", "description": "Agent requires input to continue",
            "parts": parts}


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b if isinstance(b, str) else b["text"]
            for b in content
            if isinstance(b, str)
            or (isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
        )
    return ""


def stream_parts(items: list) -> list[dict]:
    """Parts of a streamed 'working' update: the text so far, then any tool results."""
    texts, results = [], []
    for item in items:
        if not isinstance(item, dict):
            continue
        if message_role(item) is None:
            if (result := tool_result(item)) is not None:
                results.append(result)
        elif text := _text(item.get("content")):
            texts.append(text)
    parts = []
    if texts:
        parts.append({"kind": "text", "text": "".join(texts)})
    if results:
        parts.append({"kind": "data", "data": {"tool_results": results}})
    return parts
