"""A2A tasks on top of threads and runs, as in langgraph-api.

A context is a thread. A task is the run that started it plus the later runs on that thread
(follow-ups, resumes) whose ``metadata.a2a.task_id`` names it; its id is
``"<thread_id>:<first run_id>"``. The task's newest run gives its state.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID, uuid4

import orjson
from fastapi import HTTPException
from langgraph_sdk.auth.exceptions import HTTPException as AuthHTTPException

from ...queue.executor import sync_thread
from ...wire import serde
from ...wire.schemas import graph_schemas
from ..common import authorize, get_thread_or_404, graph_for_thread, resolve_assistant, run_result, server
from ..run_service import RunConflict
from ..runs import _create_run
from .convert import (
    CANCELED,
    COMPLETED,
    FAILED,
    INPUT_REQUIRED,
    INTERNAL_ERROR,
    INVALID_AGENT_RESPONSE,
    INVALID_PARAMS,
    LEGACY_STATES,
    STATES_BY_LEGACY,
    SUBMITTED,
    TASK_NOT_CANCELABLE,
    TASK_NOT_FOUND,
    TERMINAL_STATES,
    UNSUPPORTED_OPERATION,
    WORKING,
    A2AError,
    agent_message,
    history,
    interrupt_artifact,
    is_message_part,
    message_input,
    now,
    reply_parts,
    response_artifact,
    stream_parts,
)

logger = logging.getLogger("agent_server.a2a")

MAX_HISTORY_LENGTH = 10
HISTORY_SCOPE_HEADER = "LangGraph-A2A-History-Scope"
RUN_SCAN_LIMIT = 1000  # most runs read per context
CONTEXT_SEARCH_LIMIT = 1000  # most threads ListTasks looks at
LIST_CONCURRENCY = 10
STATE_BY_STATUS = {
    "pending": SUBMITTED,
    "running": WORKING,
    "success": COMPLETED,
    "interrupted": CANCELED,  # cancelled from outside; a graph interrupt() ends as 'success'
    "error": FAILED,
    "timeout": FAILED,
}
NOT_FOUND_STATUSES = (400, 404, 422)


class Internal(Exception):
    """An unexpected failure answered as -32603 with this message."""


# -- runs as tasks ---------------------------------------------------------------


def _a2a(run: dict) -> dict:
    a2a = (run.get("metadata") or {}).get("a2a")
    return a2a if isinstance(a2a, dict) else {}


def run_task_id(context_id: str, run: dict) -> str:
    stored = _a2a(run).get("task_id")
    return stored if isinstance(stored, str) and stored else f"{context_id}:{run['run_id']}"


def _iso(value) -> str:
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat()
    return str(value or "")


def _sort_key(run: dict) -> tuple[str, str]:
    return _iso(run.get("created_at")), str(run["run_id"])


def _for_assistant(runs: list[dict], assistant_id: str) -> list[dict]:
    return sorted((r for r in runs if str(r["assistant_id"]) == assistant_id), key=_sort_key, reverse=True)


def _newest_run_id(runs: list[dict]):
    return max(runs, key=_sort_key)["run_id"] if runs else None


def task_state(run: dict, thread: dict | None) -> str:
    """A run's task state; INPUT_REQUIRED when it is the thread's newest run and left an interrupt."""
    if run["status"] == "success" and thread is not None and thread["status"] == "interrupted":
        return INPUT_REQUIRED
    return STATE_BY_STATUS.get(run["status"], SUBMITTED)


def run_timestamp(run: dict) -> str:
    return _iso(run.get("updated_at") or run.get("created_at")) or now()


def start_ids(runs: list[dict], context_id: str, assistant_id: str) -> dict[str, str]:
    """``task_start_id`` -> task id, to attribute stamped user messages to their task."""
    out = {}
    for run in _for_assistant(runs, assistant_id):
        start_id = _a2a(run).get("task_start_id")
        if isinstance(start_id, str) and start_id:
            out[start_id] = run_task_id(context_id, run)
    return out


async def context_runs(thread_id: UUID) -> list[dict]:
    runs = await server.db.list_runs(thread_id, RUN_SCAN_LIMIT, 0, None)
    if len(runs) == RUN_SCAN_LIMIT:
        logger.warning("A2A context run scan reached its limit; task state or history may be truncated")
    return runs


@dataclass
class Task:
    task_id: str  # as the client sent it
    context_id: str
    run: dict  # the task's newest run
    thread: dict
    state: str
    timestamp: str
    start_ids: dict[str, str]


async def resolve_task(task_id: str, context_id: str | None, assistant_id: str) -> Task | None:
    """The task a client names, or None when it doesn't exist (or isn't visible to the caller)."""
    parsed_ctx, _, anchor_id = task_id.partition(":") if ":" in task_id else ("", "", task_id)
    if parsed_ctx and context_id and parsed_ctx != context_id:
        return None
    ctx = context_id or parsed_ctx
    if not ctx:
        return None
    try:
        thread_id, run_id = UUID(ctx), UUID(anchor_id)
    except ValueError:
        return None
    try:
        thread = await get_thread_or_404(thread_id, "read", {"run_id": run_id})
    except HTTPException as exc:
        if exc.status_code in NOT_FOUND_STATUSES:
            return None
        raise
    anchor = await server.db.get_run(thread_id, run_id)
    if anchor is None or str(anchor["assistant_id"]) != assistant_id:
        return None
    stored = _a2a(anchor).get("task_id")
    if isinstance(stored, str) and stored and stored != task_id:
        return None  # a follow-up run, not a task
    runs = await context_runs(thread_id)
    mine = _for_assistant(runs, assistant_id)  # newest first
    latest = next((r for r in mine if r["run_id"] == anchor["run_id"] or _a2a(r).get("task_id") == task_id), anchor)
    state = task_state(latest, thread if latest["run_id"] == _newest_run_id(runs) else None)
    return Task(task_id, ctx, latest, thread, state, run_timestamp(latest), start_ids(runs, ctx, assistant_id))


async def run_messages(thread: dict, run_id) -> tuple[list, int | None]:
    """The thread's messages at the end of a run, and where that run's own messages start."""
    graph = await graph_for_thread(thread)
    if graph is None:
        return [], None
    config = {"configurable": {"thread_id": str(thread["thread_id"])}}

    async def newest(metadata: dict):
        async for snapshot in graph.aget_state_history(config, filter=metadata, limit=1):
            values = snapshot.values if isinstance(snapshot.values, dict) else {}
            return serde.to_jsonable(values.get("messages") or [])
        return None

    messages, before = await asyncio.gather(
        newest({"run_id": str(run_id)}), newest({"run_id": str(run_id), "source": "input"})
    )
    if messages is None:
        return [], None
    if before is None:
        return messages, None
    if messages[: len(before)] == before:
        return messages, len(before)
    ids = [m.get("id") if isinstance(m, dict) else None for m in before]
    if all(i is not None for i in ids) and len(set(ids)) == len(ids):
        seen = set(ids)
        last = max((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("id") in seen), default=-1)
        return messages, last + 1
    return messages, None


def stamped(messages: list, added: int | None, task_id: str) -> list:
    """Attribute a run's first message to the task when nothing else did (runs not started by A2A)."""
    if added is None or added >= len(messages) or not isinstance(messages[added], dict):
        return messages
    first = messages[added]
    kwargs = first.get("additional_kwargs") if isinstance(first.get("additional_kwargs"), dict) else {}
    a2a = kwargs.get("a2a") if isinstance(kwargs.get("a2a"), dict) else {}
    if "task_id" in a2a or "task_start_id" in a2a:
        return messages
    copy = list(messages)
    copy[added] = {**first, "additional_kwargs": {**kwargs, "a2a": {**a2a, "task_id": task_id}}}
    return copy


async def task_history(task: Task, scope: str, length: int | None) -> list[dict]:
    messages, added = await run_messages(task.thread, task.run["run_id"])
    return history(stamped(messages, added, task.task_id), task_id=task.task_id, context_id=task.context_id,
                   scope=scope, length=length, start_ids=task.start_ids)


# -- request validation -------------------------------------------------------------


def history_length(value) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise A2AError(INVALID_PARAMS, "historyLength must be a non-negative integer")
    if value > MAX_HISTORY_LENGTH:
        raise A2AError(INVALID_PARAMS, f"historyLength cannot exceed {MAX_HISTORY_LENGTH}")
    return value


def history_scope(options: dict, headers) -> str:
    scope = options.get("historyScope")
    if scope is None:
        scope = headers.get(HISTORY_SCOPE_HEADER, "context")
    if scope not in ("context", "task"):
        raise A2AError(INVALID_PARAMS, "historyScope must be 'context' or 'task'")
    return scope


def extensions(headers) -> list[str]:
    out: list[str] = []
    for header in ("A2A-Extensions", "X-A2A-Extensions"):
        for value in headers.getlist(header):
            for item in value.split(","):
                if (item := item.strip()) and item not in out:
                    out.append(item)
    return out


async def get_assistant(assistant_id: str) -> dict:
    try:
        UUID(assistant_id)
    except ValueError:
        raise A2AError(
            INVALID_PARAMS, f"Failed to get assistant '{assistant_id}': Invalid assistant ID: must be a UUID"
        ) from None
    try:
        return await resolve_assistant(assistant_id, "read")
    except (HTTPException, AuthHTTPException) as exc:
        if exc.status_code == 404:
            raise A2AError(INVALID_PARAMS, f"Assistant '{assistant_id}' not found") from None
        raise A2AError(INVALID_PARAMS, f"Failed to get assistant '{assistant_id}': {exc.detail}") from None


async def input_schema(assistant: dict) -> dict | None:
    graph = await server.graphs.get(assistant["graph_id"], assistant["config"])
    schemas = graph_schemas(graph)
    return schemas.get("input_schema") or schemas.get("state_schema")


async def _check_accepts_messages(assistant: dict, parts: list) -> None:
    if not any(is_message_part(p) for p in parts):
        return  # data-only messages work with any graph
    aid = assistant["assistant_id"]
    try:
        schema = await input_schema(assistant)
    except Exception as exc:  # noqa: BLE001 - reported to the client
        raise A2AError(INVALID_PARAMS, f"Failed to get schemas for assistant '{aid}': {exc}") from None
    if not schema:
        raise A2AError(
            INVALID_PARAMS,
            f"Assistant '{aid}' has no input schema defined. A2A conversational agents using text or file parts "
            "must have an input schema with a 'messages' field.",
        )
    properties = schema.get("properties") or {}
    if "messages" not in properties:
        raise A2AError(
            INVALID_PARAMS,
            f"Assistant '{aid}' (graph '{assistant['graph_id']}') does not support A2A conversational messages. "
            "Graph input schema must include a 'messages' field to accept text or file parts. "
            f"Available input fields: {list(properties)}",
        )


async def is_interrupted(context_id: str | None) -> bool:
    """Whether the thread waits on an interrupt (retried briefly: a run that just ended may lag)."""
    try:
        thread_id = UUID(str(context_id))
    except ValueError:
        return False
    for attempt in range(3):
        try:
            thread = await get_thread_or_404(thread_id)
        except Exception:  # noqa: BLE001 - not visible: not interrupted
            return False
        if thread["status"] == "interrupted":
            return True
        if attempt < 2:
            await asyncio.sleep(0.05)
    return False


def _task_ids(params: dict) -> tuple[str, str | None]:
    task_id, context_id = params.get("id"), params.get("contextId")
    if not task_id:
        raise A2AError(INVALID_PARAMS, "Missing required parameter: id (task_id)")
    if not isinstance(task_id, str) or (context_id is not None and not isinstance(context_id, str)):
        raise A2AError(INVALID_PARAMS, "Task id and contextId must be strings")
    return task_id, context_id


# -- SendMessage --------------------------------------------------------------------


@dataclass
class Send:
    """A message accepted and its run created."""

    message: dict
    task_id: str
    context_id: str
    run: dict
    graph_input: dict
    command: dict | None
    scope: str
    length: int | None
    start_ids: dict[str, str]


async def _start_run(context_id: str, assistant_id: str, body: dict) -> dict:
    try:
        thread_id = UUID(context_id)
    except ValueError:
        raise A2AError(INVALID_PARAMS, "Failed to create run: Invalid thread ID") from None
    try:
        return await _create_run(thread_id, body)
    except (HTTPException, AuthHTTPException) as exc:
        detail = str(exc.detail)
        if exc.status_code == 404 and "thread" in detail.lower():
            raise A2AError(
                INVALID_PARAMS,
                f"Thread '{context_id}' not found. Please create the thread first before sending messages to it.",
                {"thread_id": context_id, "error_type": "thread_not_found"},
            ) from None
        if exc.status_code == 404:
            raise A2AError(INVALID_PARAMS, f"Assistant '{assistant_id}' not found") from None
        if exc.status_code == 400:
            raise A2AError(INVALID_PARAMS, f"Invalid request: {detail}") from None
        if exc.status_code == 403:
            raise A2AError(INVALID_PARAMS, "Access denied to assistant or thread") from None
        raise A2AError(INVALID_PARAMS, f"Failed to create run: {detail}") from None
    except (RunConflict, ValueError) as exc:
        raise A2AError(INVALID_PARAMS, f"Failed to create run: {exc}") from None


async def start_message(params: dict, assistant_id: str, headers, stream_mode: list[str] | None = None) -> Send:
    """Validate a SendMessage request and start its run, in langgraph-api's order of checks."""
    configuration = params.get("configuration")
    configuration = {} if configuration is None else configuration
    if not isinstance(configuration, dict):
        raise A2AError(INVALID_PARAMS, "Invalid params: 'configuration' must be an object")
    length = history_length(configuration.get("historyLength"))
    scope = history_scope(configuration, headers)
    message = params["message"]
    if not message.get("messageId"):
        raise A2AError(INVALID_PARAMS, "Missing required 'messageId' in message")
    if not message.get("role"):
        raise A2AError(INVALID_PARAMS, "Missing required 'role' in message")
    parts = message.get("parts", [])
    if not isinstance(parts, list):
        raise A2AError(INVALID_PARAMS, "Invalid params: 'parts' must be an array")
    if not parts:
        raise A2AError(INVALID_PARAMS, "Message must contain at least one part")
    assistant = await get_assistant(assistant_id)
    await _check_accepts_messages(assistant, parts)
    requested_ctx, requested_task = message.get("contextId"), message.get("taskId")
    if requested_ctx is not None and not isinstance(requested_ctx, str):
        raise A2AError(INVALID_PARAMS, "contextId must be a string")
    if requested_task is not None and not isinstance(requested_task, str):
        raise A2AError(INVALID_PARAMS, "taskId must be a string")

    if requested_task is not None:
        task = await resolve_task(requested_task, requested_ctx, assistant_id)
        if task is None:
            raise A2AError(TASK_NOT_FOUND, f"Task not found: {requested_task}")
        if task.state in TERMINAL_STATES:
            raise A2AError(UNSUPPORTED_OPERATION, "A terminal task cannot accept another message")
        context_id, task_start_id, known = task.context_id, None, task.start_ids
        stamp = {"task_id": requested_task}
    else:
        context_id, task_start_id, known = requested_ctx or str(uuid4()), str(uuid4()), {}
        stamp = {"task_start_id": task_start_id}
    graph_input = message_input(message, **stamp, extensions=extensions(headers))

    command = message.get("command")
    if command is not None:
        if not isinstance(command, dict):
            raise Internal("Internal server error")
        if command.get("resume"):
            if not requested_ctx:
                raise A2AError(INVALID_PARAMS, "contextId is required when resuming a task with command.resume")
            if requested_task is None:
                raise A2AError(INVALID_PARAMS, "taskId is required when resuming a task")
    else:
        command = await _resume_command(parts, context_id if requested_task is not None else requested_ctx,
                                        requested_task, graph_input)
        if requested_task is not None and command is None:
            logger.warning("User requested to resume a task without specifying a Command.")

    body = {"assistant_id": assistant_id, "input": graph_input, "metadata": {"a2a": stamp}, "if_not_exists": "create"}
    if command:
        body["command"] = command
    if params.get("context") is not None:
        if not isinstance(params["context"], dict):
            context = orjson.dumps(params["context"]).decode()
            raise A2AError(INVALID_PARAMS, f'Failed to create run: {context} is not of type "object"')
        body["context"] = params["context"]
    if stream_mode:
        body["stream_mode"] = stream_mode
    run = await _start_run(context_id, assistant_id, body)
    context_id = str(run["thread_id"])
    if requested_task is not None:
        task_id = requested_task
    else:
        task_id = f"{context_id}:{run['run_id']}"
        try:
            known = start_ids(await context_runs(run["thread_id"]), context_id, assistant_id)
        except Exception as exc:  # noqa: BLE001 - history attribution only
            logger.warning("Could not list the runs of context %s: %s", context_id, exc)
        known.setdefault(task_start_id, task_id)
    return Send(message, task_id, context_id, run, graph_input, command or None, scope, length, known)


async def _resume_command(parts: list, context_id: str | None, task_id: str | None, graph_input: dict) -> dict | None:
    """A resume from a data part ``{"resume": v}`` (strict), or from the text on an interrupted task (lenient)."""
    resumes = [p["data"]["resume"] for p in parts
               if isinstance(p, dict) and isinstance(p.get("data"), dict) and "resume" in p["data"]]
    if len(resumes) > 1:
        raise A2AError(INVALID_PARAMS, "Only one resume value is allowed in data parts")
    if resumes and resumes[0] is not None:
        if not context_id or not task_id:
            raise A2AError(INVALID_PARAMS, "contextId and taskId are required when resuming a task")
        if not await is_interrupted(context_id):
            raise A2AError(INVALID_PARAMS, "Task is not awaiting input")
        graph_input.pop("resume", None)
        return {"resume": resumes[0]}
    texts = [p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]
    if texts and context_id and task_id is not None and await is_interrupted(context_id):
        graph_input.pop("messages", None)
        return {"resume": "\n".join(texts)}
    return None


async def finish_message(send: Send) -> tuple[dict, list | None]:
    """Wait for the run; returns its result (as /join does) and the turn to answer from."""
    thread_id = send.run["thread_id"]
    await server.runs.join(send.run["run_id"])
    thread = await get_thread_or_404(thread_id, "read", {"run_id": send.run["run_id"]})
    result = await run_result(thread_id, send.run["run_id"])
    result = result if isinstance(result, dict) else {}
    turn = None
    data_only = send.command is None and "messages" not in send.graph_input
    if data_only or (send.scope == "task" and send.length != 0 and "messages" not in send.graph_input):
        messages, added = await run_messages(thread, send.run["run_id"])
        result = {**result, "messages": stamped(messages, added, send.task_id)}
        if data_only and added is not None:
            turn = result["messages"][added:]
    return result, turn


def task_response(send: Send, assistant_id: str, result: dict, turn: list | None) -> dict:
    task: dict = {"kind": "task", "id": send.task_id, "contextId": send.context_id}
    if send.length != 0:
        task["history"] = history(result.get("messages") or [], task_id=send.task_id, context_id=send.context_id,
                                  scope=send.scope, length=send.length, start_ids=send.start_ids)
    if "__error__" in result:
        error = result["__error__"]
        name = error.get("error") if isinstance(error, dict) else error
        task["status"] = {"state": FAILED,
                          "message": agent_message(f"Error executing assistant: {name}", send.task_id, send.context_id)}
    elif "__interrupt__" in result:
        task["status"] = {"state": INPUT_REQUIRED, "timestamp": now()}
        task["artifacts"] = [interrupt_artifact(result["__interrupt__"])]
    else:
        task["status"] = {"state": COMPLETED, "timestamp": now()}
        task["artifacts"] = [response_artifact(assistant_id, reply_parts(result, turn))]
    return task


async def send_message(params: dict, assistant_id: str, headers) -> dict:
    send = await start_message(params, assistant_id, headers)
    result, turn = await finish_message(send)
    return {"task": task_response(send, assistant_id, result, turn)}


# -- SendStreamingMessage -------------------------------------------------------------


async def stream_message(params: dict, assistant_id: str, headers) -> AsyncIterator[dict | None]:
    """JSON-RPC payloads (``{"result": ...}`` or ``{"error": ...}``) for each SSE event; None while idle."""
    try:
        send = await start_message(params, assistant_id, headers, stream_mode=["messages", "values"])
    except A2AError as exc:
        yield {"error": exc.body()}
        return
    except Exception:  # noqa: BLE001
        logger.exception("A2A streaming message failed (assistant %s)", assistant_id)
        yield {"error": {"code": INTERNAL_ERROR, "message": "Internal server error"}}
        return
    ids = {"taskId": send.task_id, "contextId": send.context_id}
    echo = {"kind": "message", **send.message, "taskId": send.task_id, "contextId": send.context_id}
    yield {"result": {"task": {"kind": "task", "id": send.task_id, "contextId": send.context_id, "history": [echo],
                               "status": {"state": SUBMITTED, "timestamp": now()}}}}
    run_id = send.run["run_id"]
    try:
        async def done() -> bool:
            return not await server.runs.is_active(run_id)

        async for item in server.run_events.subscribe(run_id, None, done):
            if item is None:
                yield None  # a heartbeat, so proxies keep a quiet stream open
                continue
            if not item[1].startswith("messages/") or item[1] == "messages/metadata":
                continue
            items = orjson.loads(item[2])
            if not isinstance(items, list) or not items:
                continue
            parts = stream_parts(items)
            if any(p.get("text") or p.get("data") for p in parts):
                message = {"kind": "message", "role": "ROLE_AGENT", "parts": parts, "messageId": str(uuid4()), **ids}
                yield {"result": {**ids, "kind": "status-update",
                                  "status": {"state": WORKING, "message": message, "timestamp": now()}, "final": False}}
        result, turn = await finish_message(send)
        if "__error__" in result:
            message = agent_message("An internal error occurred", send.task_id, send.context_id)
            yield {"result": {**ids, "kind": "status-update",
                              "status": {"state": FAILED, "message": message, "timestamp": now()}, "final": True}}
        elif "__interrupt__" in result:
            artifact = interrupt_artifact(result["__interrupt__"])
            yield {"result": {**ids, "kind": "artifact-update", "artifact": artifact}}
            yield {"result": {**ids, "kind": "status-update", "status": {"state": INPUT_REQUIRED, "timestamp": now()},
                              "final": True}}
        else:
            artifact = response_artifact(assistant_id, reply_parts(result, turn))
            yield {"result": {**ids, "kind": "artifact-update", "artifact": artifact, "append": False,
                              "lastChunk": True}}
            yield {"result": {**ids, "kind": "status-update", "status": {"state": COMPLETED, "timestamp": now()},
                              "final": True}}
    except A2AError as exc:
        yield {"error": exc.body()}
    except Exception:  # noqa: BLE001
        logger.exception("A2A stream of run %s failed", run_id)
        yield {"error": {"code": INTERNAL_ERROR, "message": "Internal server error"}}


# -- GetTask / CancelTask / ListTasks -------------------------------------------------


async def get_task(params: dict, assistant_id: str, headers) -> dict:
    task_id, context_id = _task_ids(params)
    try:
        task = await resolve_task(task_id, context_id, assistant_id)
    except Exception:  # noqa: BLE001
        logger.exception("Could not resolve A2A task %s", task_id)
        raise Internal("Internal server error") from None
    if task is None:
        where = f" in context '{context_id}'" if context_id else ""
        raise A2AError(TASK_NOT_FOUND, f"Task not found: {task_id}{where}")
    length = history_length(params.get("historyLength"))
    scope = history_scope(params, headers)
    status = {"state": task.state, "timestamp": task.timestamp}
    if task.state == COMPLETED:
        status["message"] = agent_message("Task completed successfully", task_id)
    elif task.state == FAILED:
        status["message"] = agent_message(f"Task failed with status: {task.run['status']}", task_id)
    out = {"kind": "task", "id": task_id, "contextId": task.context_id, "status": status}
    if length != 0:
        try:
            out["history"] = await task_history(task, scope, length)
        except A2AError as exc:
            if exc.code == INVALID_AGENT_RESPONSE:
                raise
            out["history"] = []
        except Exception:  # noqa: BLE001 - the task is still worth returning
            logger.exception("Could not load the history of A2A task %s", task_id)
            out["history"] = []
    return out


async def cancel_task(params: dict, assistant_id: str, headers) -> dict:
    task_id, context_id = _task_ids(params)
    try:
        task = await resolve_task(task_id, context_id, assistant_id)
    except Exception:  # noqa: BLE001
        logger.exception("Could not resolve A2A task %s", task_id)
        raise Internal("Failed to check task status") from None
    if task is None:
        raise A2AError(TASK_NOT_FOUND, f"Task not found: {task_id}")
    if task.state in TERMINAL_STATES:
        raise A2AError(TASK_NOT_CANCELABLE, "Task is not cancelable in its current state")
    thread_id = task.thread["thread_id"]
    marker = None
    try:
        if task.state == INPUT_REQUIRED:
            # Nothing runs: record the cancel as a run of the task, then end the pending interrupt.
            a2a = {**_a2a(task.run), "task_id": run_task_id(task.context_id, task.run)}
            marker = await _create_run(thread_id, {"assistant_id": assistant_id, "metadata": {"a2a": a2a},
                                                   "after_seconds": 3600})
            await _cancel_run(thread_id, marker["run_id"])
            thread = await get_thread_or_404(thread_id, "update")
            graph = await graph_for_thread(thread)
            await graph.aupdate_state({"configurable": {"thread_id": str(thread_id)}}, None, as_node="__end__")
            await sync_thread(server.db, thread_id, graph, None)
        elif task.run["status"] in ("pending", "running"):
            await _cancel_run(thread_id, task.run["run_id"])
        else:
            raise A2AError(TASK_NOT_CANCELABLE, "Task has no active run to cancel")
    except A2AError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Could not cancel A2A task %s", task_id)
        if marker is not None:
            try:
                await get_thread_or_404(thread_id, "delete", {"run_id": marker["run_id"]})
                await server.db.delete_run(thread_id, marker["run_id"])
            except Exception:  # noqa: BLE001
                logger.exception("Could not delete the cancel marker run %s", marker["run_id"])
        raise Internal(f"Failed to cancel task: {exc}") from None
    message = agent_message("Task was canceled", task_id)
    return {"kind": "task", "id": task_id, "contextId": task.context_id,
            "status": {"state": CANCELED, "timestamp": now(), "message": message}}


async def _cancel_run(thread_id: UUID, run_id: UUID) -> None:
    await get_thread_or_404(thread_id, "update", {"run_id": run_id, "action": "interrupt"})
    await server.runs.cancel(run_id, "interrupt")
    await server.runs.join(run_id)


def _list_params(params: dict, headers) -> dict:
    size = params.get("pageSize")
    if size is not None and (not isinstance(size, int) or not 1 <= size <= 100):
        raise A2AError(INVALID_PARAMS, "pageSize must be an integer between 1 and 100.")
    length = history_length(params.get("historyLength"))
    scope = history_scope(params, headers)
    status = params.get("status")
    if status is not None:
        status = STATES_BY_LEGACY.get(status, status) if isinstance(status, str) else status
        if not isinstance(status, str) or status not in LEGACY_STATES:
            raise A2AError(INVALID_PARAMS, f"Invalid status value: '{status}'.")
    after = params.get("statusTimestampAfter")
    if after is not None:
        try:
            datetime.fromisoformat(after.replace("Z", "+00:00"))
        except (AttributeError, ValueError):
            raise A2AError(INVALID_PARAMS, "statusTimestampAfter must be a valid ISO 8601 timestamp.") from None
    token = params.get("pageToken")
    if token is not None and not isinstance(token, str):
        raise A2AError(INVALID_PARAMS, "pageToken must be a string.")
    try:
        offset = int(token) if token else 0
    except ValueError:
        raise A2AError(INVALID_PARAMS, "Invalid pageToken.") from None
    context_id = params.get("contextId")
    if context_id is not None and not isinstance(context_id, str):
        raise A2AError(INVALID_PARAMS, "contextId must be a string.")
    return {"size": 50 if size is None else int(size), "length": length, "scope": scope, "status": status,
            "after": after, "offset": offset, "context_id": context_id}


async def _threads(context_id: str | None) -> list[dict]:
    if context_id is None:
        query = {"limit": CONTEXT_SEARCH_LIMIT, "offset": 0}
        filters = await authorize("threads", "search", query)
        return await server.db.search_threads(query, filters)
    if not context_id:
        raise Internal("Internal server error")
    try:
        return [await get_thread_or_404(UUID(context_id))]
    except ValueError:
        return []
    except HTTPException as exc:
        if exc.status_code in NOT_FOUND_STATUSES:
            return []
        raise


async def list_tasks(params: dict, assistant_id: str, headers) -> dict:
    opts = _list_params(params, headers)
    threads = await _threads(opts["context_id"])
    limit = asyncio.Semaphore(LIST_CONCURRENCY)

    async def runs_of(thread: dict) -> list[dict]:
        async with limit:
            return await context_runs(thread["thread_id"])

    found, seen = [], set()
    for thread, runs in zip(threads, await asyncio.gather(*(runs_of(t) for t in threads))):
        context_id = str(thread["thread_id"])
        newest, known = _newest_run_id(runs), start_ids(runs, context_id, assistant_id)
        for run in _for_assistant(runs, assistant_id):  # newest first: a task shows its newest run
            task_id = run_task_id(context_id, run)
            if task_id in seen:
                continue
            seen.add(task_id)
            state = task_state(run, thread if run["run_id"] == newest else None)
            timestamp = run_timestamp(run)
            if (opts["status"] and state != opts["status"]) or (opts["after"] and timestamp < opts["after"]):
                continue
            found.append(Task(task_id, context_id, run, thread, state, timestamp, known))
    found.sort(key=lambda t: t.timestamp, reverse=True)
    offset, size = opts["offset"], opts["size"]
    page = found[offset: offset + size]
    items = []
    for task in page:
        item = {"kind": "task", "id": task.task_id, "contextId": task.context_id,
                "status": {"state": task.state, "timestamp": task.timestamp}}
        if not params.get("includeArtifacts"):
            item["artifacts"] = []
        items.append(item)
    if opts["length"] != 0:
        histories = await asyncio.gather(*(task_history(t, opts["scope"], opts["length"]) for t in page))
        for item, messages in zip(items, histories):
            item["history"] = messages
    end = offset + len(page)
    return {"tasks": items, "totalSize": len(found), "pageSize": len(page),
            "nextPageToken": str(end) if end < len(found) else ""}

