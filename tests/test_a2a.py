"""A2A endpoints. Expected values come from langgraph dev 0.16 on the same requests."""

import asyncio
import json
from uuid import uuid4

import pytest

from test_app import G, client, http, url  # noqa: F401 - shared fixtures

ASSISTANT = "8c7677b4-3ef8-54b0-8846-c6ca0bd4124f"  # the default assistant of graph "t"
A2A = f"/a2a/{ASSISTANT}"
JSON_ACCEPT = {"accept": "application/json"}
SSE_ACCEPT = {"accept": "text/event-stream"}


def rpc(method, id_=1, **params):
    return {"jsonrpc": "2.0", "id": id_, "method": method, "params": params}


def message(text=None, *, parts=None, context=None, task=None, role="ROLE_USER", **extra):
    msg = {"role": role, "messageId": f"m-{uuid4().hex[:8]}", "parts": parts or [{"text": text}]}
    if context:
        msg["contextId"] = context
    if task:
        msg["taskId"] = task
    return {**msg, **extra}


async def call(http, method, **params):
    resp = await http.post(A2A, json=rpc(method, **params), headers=JSON_ACCEPT)
    assert resp.status_code == 200
    return resp.json()


async def send(http, *args, method="SendMessage", configuration=None, **kwargs):
    params = {"message": message(*args, **kwargs)}
    if configuration is not None:
        params["configuration"] = configuration
    body = await call(http, method, **params)
    if "error" in body:
        return body
    return body["result"]["task"] if method == "SendMessage" else body["result"]


def texts(task_or_message):
    return [p.get("text") for p in task_or_message["parts"]]


# -- agent card -------------------------------------------------------------------


async def test_agent_card(http):
    card = (await http.get(f"{A2A}/.well-known/agent-card.json")).json()
    assert list(card) == ["name", "description", "url", "supportedInterfaces", "capabilities",
                          "defaultInputModes", "defaultOutputModes", "skills", "version"]
    assert (card["name"], card["description"]) == (G, f"{G} assistant")
    assert card["url"].endswith(A2A)
    assert card["supportedInterfaces"] == [{"url": card["url"], "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}]
    assert card["capabilities"]["streaming"] is True and card["capabilities"]["pushNotifications"] is False
    assert card["capabilities"]["extensions"][0]["params"]["header"] == "LangGraph-A2A-History-Scope"
    assert card["defaultInputModes"] == card["defaultOutputModes"] == ["application/json", "text/plain"]
    (skill,) = card["skills"]
    assert (skill["id"], skill["name"], skill["tags"]) == (f"{ASSISTANT}-main", f"{G} Capabilities", ["assistant", "langgraph"])
    assert skill["metadata"]["inputSchema"] == {"required": ["messages", "steps"], "properties": ["messages", "steps"],
                                                "supportsA2A": True}
    for path in (f"{A2A}/.well-known/agent.json", A2A, f"/.well-known/agent-card.json?assistant_id={ASSISTANT}"):
        assert (await http.get(path)).json() == card
    missing = await http.get("/.well-known/agent-card.json")
    assert missing.status_code == 400
    assert missing.json() == {"error": {"code": -32602, "message": "Missing required query parameter: assistant_id"}}
    unknown = await http.get("/a2a/00000000-0000-4000-8000-000000000000/.well-known/agent-card.json")
    assert unknown.status_code == 400
    assert unknown.json()["error"]["message"] == "Assistant '00000000-0000-4000-8000-000000000000' not found"
    assert (await http.delete(A2A)).status_code == 405
    extended = await call(http, "GetExtendedAgentCard")
    assert extended["result"] == card


# -- JSON-RPC envelope ------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "headers", "code", "message_", "id_"),
    [
        (b"{nope", JSON_ACCEPT, -32700, "Invalid JSON payload", None),
        (b"[]", JSON_ACCEPT, -32600, "Invalid message format: expected object", None),
        ({"jsonrpc": "1.0", "id": 3, "method": "GetTask"}, JSON_ACCEPT, -32600,
         "Invalid JSON-RPC message: missing or invalid jsonrpc version", 3),
        ({"jsonrpc": "2.0", "id": {"a": 1}, "method": "GetTask"}, JSON_ACCEPT, -32600,
         "Invalid JSON-RPC request: 'id' must be a string, number, or null", None),
        ({"jsonrpc": "2.0", "id": 1, "method": 5}, JSON_ACCEPT, -32601, "Method not found: method must be a string", 1),
        ({"jsonrpc": "2.0", "id": 1, "method": "tasks/list"}, JSON_ACCEPT, -32601, "Method not found: tasks/list", 1),
        ({"jsonrpc": "2.0", "method": "GetTask", "params": {"id": "x"}}, JSON_ACCEPT, -32600,
         "Invalid message format: must be a JSON-RPC request or notification", None),
        ({"jsonrpc": "2.0", "id": 1}, JSON_ACCEPT, -32600, "Invalid JSON-RPC request: missing 'method' field", 1),
        ({"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {}}, {}, -32602,
         "Missing or invalid 'message' in params", 1),  # params are checked before Accept
        ({"jsonrpc": "2.0", "id": 1, "method": "GetTask", "params": {"id": "x"}}, {"accept": "*/*"}, -32001,
         "Task not found: x", 1),
    ],
)
async def test_jsonrpc_envelope(http, body, headers, code, message_, id_):
    kwargs = {"content": body} if isinstance(body, bytes) else {"json": body}
    resp = await http.post(A2A, headers=headers, **kwargs)
    assert resp.status_code == 200
    assert resp.json() == {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message_}}


async def test_accept_and_assistant_checks(http):
    resp = await http.post(A2A, json=rpc("GetTask", id="x"), headers={"accept": "text/event-stream"})
    assert (resp.status_code, resp.json()) == (400, {"error": "Accept header must include application/json"})
    resp = await http.post(A2A, json=rpc("SendStreamingMessage", message=message("hi")), headers=JSON_ACCEPT)
    assert resp.json() == {"error": "Accept header must include text/event-stream for streaming"}
    assert (await http.post(A2A, json={"jsonrpc": "2.0", "id": 1, "result": {}}, headers=JSON_ACCEPT)).status_code == 202
    by_graph = await http.post("/a2a/t", json=rpc("GetTask", id="x"), headers=JSON_ACCEPT)
    assert by_graph.json()["error"] == {"code": -32602, "message": "Invalid assistant ID: must be a UUID"}


# -- SendMessage --------------------------------------------------------------------


async def test_send_message_and_follow_up(http, client):
    ctx = str(uuid4())
    task = await send(http, "hi", context=ctx)
    (run,) = await client.runs.list(ctx)
    assert (task["kind"], task["id"], task["contextId"]) == ("task", f"{ctx}:{run['run_id']}", ctx)
    assert task["status"]["state"] == "TASK_STATE_COMPLETED" and "timestamp" in task["status"]
    user_msg, agent_msg = task["history"]
    assert (user_msg["role"], texts(user_msg), user_msg["taskId"]) == ("ROLE_USER", ["hi"], task["id"])
    assert (agent_msg["role"], texts(agent_msg)) == ("ROLE_AGENT", ["PONG from the fake model"])
    (artifact,) = task["artifacts"]
    assert (artifact["name"], artifact["description"]) == ("Assistant Response", f"Response from assistant {ASSISTANT}")
    assert artifact["parts"] == [{"kind": "text", "text": "PONG from the fake model"}]

    again = await send(http, "again", context=ctx)
    assert again["id"] != task["id"] and len(again["history"]) == 4  # the whole context
    assert [m["taskId"] for m in again["history"]] == [task["id"]] * 2 + [again["id"]] * 2
    only_task = await send(http, "scoped", context=ctx, configuration={"historyScope": "task", "historyLength": 1})
    assert [texts(m) for m in only_task["history"]] == [["PONG from the fake model"]]
    no_history = await send(http, "quiet", context=ctx, configuration={"historyLength": 0})
    assert "history" not in no_history

    finished = await send(http, "more", context=ctx, task=task["id"])
    assert finished["error"] == {"code": -32004, "message": "A terminal task cannot accept another message"}
    unknown = await send(http, "more", context=ctx, task=f"{ctx}:{uuid4()}")
    assert unknown["error"]["code"] == -32001


async def test_legacy_method_names_answer_in_v0_format(http):
    msg = {"kind": "message", "role": "user", "messageId": "m-1", "parts": [{"kind": "text", "text": "hi"}]}
    body = await call(http, "message/send", message=msg)
    task = body["result"]  # not wrapped in {"task": ...}
    assert task["status"]["state"] == "completed"
    assert [m["role"] for m in task["history"]] == ["user", "agent"]
    got = (await call(http, "tasks/get", id=task["id"]))["result"]
    assert got["status"]["state"] == "completed"


@pytest.mark.parametrize(
    ("msg", "code", "text"),
    [
        ({"role": "ROLE_USER", "parts": [{"text": "x"}]}, -32602, "Missing required 'messageId' in message"),
        ({"messageId": "m", "parts": [{"text": "x"}]}, -32602, "Missing required 'role' in message"),
        ({"role": "ROLE_USER", "messageId": "m", "parts": []}, -32602, "Message must contain at least one part"),
        ({"role": "ROLE_USER", "messageId": "m", "parts": "x"}, -32602, "Invalid params: 'parts' must be an array"),
        ({"role": "ROLE_USER", "messageId": "m", "parts": [{"text": "a", "data": {}}]}, -32005,
         "Each message part must contain exactly one of 'text', 'file', or 'data'. Got multiple: ['text', 'data']."),
        ({"role": "ROLE_USER", "messageId": "m", "parts": [{"raw": "x"}]}, -32005,
         "Unsupported part type. A2A agents support 'text', 'data', and 'file' parts only."),
        ({"role": "ROLE_USER", "messageId": "m", "parts": [{"file": {"bytes": "a", "uri": "b"}}]}, -32005,
         "FilePart 'file' must contain only one of 'bytes' or 'uri'."),
        ({"role": "ROLE_USER", "messageId": "m", "parts": [{"data": [1]}]}, -32005,
         "DataPart must contain a JSON object in the 'data' field"),
        ({"role": "ROLE_USER", "messageId": "m", "parts": [{"text": "x"}], "contextId": 5}, -32602,
         "contextId must be a string"),
    ],
)
async def test_invalid_messages(http, msg, code, text):
    assert (await call(http, "SendMessage", message=msg))["error"] == {"code": code, "message": text}


async def test_file_and_data_parts(http, client):
    ctx = str(uuid4())
    parts = [{"text": "look"}, {"file": {"bytes": "aGVsbG8=", "mimeType": "image/png", "name": "a.png"}}]
    task = await send(http, parts=parts, context=ctx)
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    state = await client.threads.get_state(ctx)
    assert state["values"]["messages"][0]["content"] == [
        {"type": "text", "text": "look"},
        {"type": "image", "base64": "aGVsbG8=", "mime_type": "image/png", "extras": {"filename": "a.png"}},
    ]
    failed = await send(http, parts=[{"data": {"steps": [1]}}], context=str(uuid4()))  # no messages: the graph fails
    assert failed["status"]["state"] == "TASK_STATE_FAILED" and failed["history"] == []
    assert texts(failed["status"]["message"]) == ["Error executing assistant: IndexError"]


# -- interrupts ---------------------------------------------------------------------


async def test_interrupt_and_resume(http):
    ctx = str(uuid4())
    asked = await send(http, "ASK", context=ctx)
    assert asked["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    (artifact,) = asked["artifacts"]
    assert (artifact["name"], artifact["description"]) == ("Interrupt", "Agent requires input to continue")
    assert artifact["parts"][0]["data"]["value"] == {"question": "approve?"}
    got = (await call(http, "GetTask", id=asked["id"]))["result"]
    assert got["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"

    done = await send(http, "yes", context=ctx, task=asked["id"])  # a text answer resumes the interrupt
    assert (done["id"], done["status"]["state"]) == (asked["id"], "TASK_STATE_COMPLETED")
    assert done["artifacts"][0]["parts"] == [{"kind": "text", "text": "you answered yes"}]
    again = await send(http, "no", context=ctx, task=asked["id"])
    assert again["error"]["code"] == -32004

    ctx2 = str(uuid4())
    asked2 = await send(http, "ASK", context=ctx2)
    two = await send(http, parts=[{"data": {"resume": 1}}, {"data": {"resume": 2}}], context=ctx2, task=asked2["id"])
    assert two["error"] == {"code": -32602, "message": "Only one resume value is allowed in data parts"}
    by_data = await send(http, parts=[{"data": {"resume": {"approved": True}}}], task=asked2["id"])
    assert by_data["artifacts"][0]["parts"][0]["text"] == "you answered {'approved': True}"

    ctx3 = str(uuid4())
    asked3 = await send(http, "ASK", context=ctx3)
    by_command = await send(http, "ignored", context=ctx3, task=asked3["id"], command={"resume": "ok"})
    assert by_command["artifacts"][0]["parts"][0]["text"] == "you answered ok"


# -- GetTask / CancelTask / ListTasks -----------------------------------------------


async def test_get_task(http):
    ctx = str(uuid4())
    first = await send(http, "one", context=ctx)
    second = await send(http, "two", context=ctx)
    got = (await call(http, "GetTask", id=second["id"]))["result"]
    assert list(got) == ["kind", "id", "contextId", "status", "history"]  # no artifacts
    assert texts(got["status"]["message"]) == ["Task completed successfully"]
    assert len(got["history"]) == 4
    assert [texts(m) for m in (await call(http, "GetTask", id=second["id"], historyScope="task"))["result"]["history"]] == [
        ["two"], ["PONG from the fake model"]]
    assert len((await call(http, "GetTask", id=second["id"], historyLength=1))["result"]["history"]) == 1
    assert (await call(http, "GetTask", id=second["id"], historyLength=11))["error"]["message"] == "historyLength cannot exceed 10"
    run_id = first["id"].split(":", 1)[1]
    raw = (await call(http, "GetTask", id=run_id, contextId=ctx))["result"]
    assert raw["id"] == run_id  # echoed as sent
    other = (await call(http, "GetTask", id=first["id"], contextId=str(uuid4())))["error"]
    assert other["code"] == -32001 and "in context" in other["message"]
    assert (await call(http, "GetTask"))["error"]["message"] == "Missing required parameter: id (task_id)"


async def test_cancel_task(http):
    ctx = str(uuid4())
    task_future = asyncio.ensure_future(send(http, "SLOW", context=ctx))  # blocks until the run ends
    for _ in range(50):  # wait until the run exists
        listed = (await call(http, "ListTasks", contextId=ctx))["result"]["tasks"]
        if listed and listed[0]["status"]["state"] == "TASK_STATE_WORKING":
            break
        await asyncio.sleep(0.1)
    task_id = listed[0]["id"]
    canceled = (await call(http, "CancelTask", id=task_id))["result"]
    assert canceled["status"]["state"] == "TASK_STATE_CANCELED"
    assert texts(canceled["status"]["message"]) == ["Task was canceled"] and "history" not in canceled
    await task_future
    assert (await call(http, "GetTask", id=task_id))["result"]["status"]["state"] == "TASK_STATE_CANCELED"
    assert (await call(http, "CancelTask", id=task_id))["error"] == {
        "code": -32002, "message": "Task is not cancelable in its current state"}

    asked = await send(http, "ASK", context=str(uuid4()))
    canceled = (await call(http, "CancelTask", id=asked["id"]))["result"]
    assert canceled["status"]["state"] == "TASK_STATE_CANCELED"
    assert (await call(http, "GetTask", id=asked["id"]))["result"]["status"]["state"] == "TASK_STATE_CANCELED"


async def test_list_tasks(http):
    ctx = str(uuid4())
    one = await send(http, "one", context=ctx)
    two = await send(http, "two", context=ctx)
    ask = await send(http, "ASK", context=ctx)
    listed = (await call(http, "ListTasks", contextId=ctx))["result"]
    assert [t["id"] for t in listed["tasks"]] == [ask["id"], two["id"], one["id"]]  # newest first
    assert [t["status"]["state"] for t in listed["tasks"]] == ["TASK_STATE_INPUT_REQUIRED", "TASK_STATE_COMPLETED",
                                                               "TASK_STATE_COMPLETED"]
    assert (listed["totalSize"], listed["pageSize"], listed["nextPageToken"]) == (3, 3, "")
    assert list(listed["tasks"][0]) == ["kind", "id", "contextId", "status", "artifacts", "history"]
    page = (await call(http, "ListTasks", contextId=ctx, pageSize=1, pageToken="1"))["result"]
    assert ([t["id"] for t in page["tasks"]], page["nextPageToken"]) == ([two["id"]], "2")
    done = (await call(http, "ListTasks", contextId=ctx, status="completed"))["result"]  # v0.x name works too
    assert [t["id"] for t in done["tasks"]] == [two["id"], one["id"]]
    assert (await call(http, "ListTasks", pageSize=0))["error"]["message"] == "pageSize must be an integer between 1 and 100."
    assert (await call(http, "ListTasks", contextId=str(uuid4())))["result"]["tasks"] == []


# -- streaming ----------------------------------------------------------------------


async def stream(http, msg):
    events = []
    async with http.stream("POST", A2A, json=rpc("SendStreamingMessage", message=msg), headers=SSE_ACCEPT) as resp:
        assert resp.headers["content-type"].startswith("text/event-stream")
        async for line in resp.aiter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


async def test_streaming(http):
    ctx = str(uuid4())
    events = [e["result"] for e in await stream(http, message("hi", context=ctx))]
    first, *updates, artifact, last = events
    assert first["task"]["status"]["state"] == "TASK_STATE_SUBMITTED"
    task_id = first["task"]["id"]
    assert first["task"]["history"][0]["taskId"] == task_id
    assert updates and all(u["kind"] == "status-update" and u["status"]["state"] == "TASK_STATE_WORKING" for u in updates)
    assert texts(updates[-1]["status"]["message"]) == ["PONG from the fake model"]  # accumulated text
    assert (artifact["kind"], artifact["append"], artifact["lastChunk"]) == ("artifact-update", False, True)
    assert artifact["artifact"]["parts"] == [{"kind": "text", "text": "PONG from the fake model"}]
    assert (last["kind"], last["status"]["state"], last["final"]) == ("status-update", "TASK_STATE_COMPLETED", True)
    assert (await call(http, "GetTask", id=task_id))["result"]["status"]["state"] == "TASK_STATE_COMPLETED"

    asked = [e["result"] for e in await stream(http, message("ASK", context=str(uuid4())))]
    assert [e.get("kind") for e in asked[1:]] == ["artifact-update", "status-update"]
    assert asked[1]["artifact"]["name"] == "Interrupt"
    assert (asked[2]["status"]["state"], asked[2]["final"]) == ("TASK_STATE_INPUT_REQUIRED", True)

    (error,) = await stream(http, message("x", task=f"{ctx}:{uuid4()}"))
    assert error["error"]["code"] == -32001


async def test_a2a_off_switch(http):
    from agent_server.api.common import server

    server.settings.http["disable_a2a"] = True
    try:
        assert (await http.post(A2A, json=rpc("GetTask", id="x"), headers=JSON_ACCEPT)).status_code == 404
    finally:
        server.settings.http.pop("disable_a2a")


# -- conversions the test graph doesn't produce (checked against langgraph dev with a scratch graph) --


def test_media_blocks_become_file_parts():
    from agent_server.api.a2a.convert import A2AError, content_parts

    blocks = [{"type": "text", "text": "a"}, "b", {"type": "text", "text": "c"},
              {"type": "image", "base64": "aGVs\nbG8", "mime_type": "image/png", "filename": "x.png"},
              {"type": "image_url", "image_url": "ignored"}, {"type": "reasoning", "reasoning": "ignored"},
              {"type": "file", "url": "https://x/y.pdf", "extras": {"filename": "y.pdf"}}, "d",
              {"type": "audio", "data": "-_8"}]
    assert content_parts(blocks) == [
        {"kind": "text", "text": "abc"},
        {"kind": "file", "file": {"bytes": "aGVsbG8=", "mimeType": "image/png", "name": "x.png"}},
        {"kind": "file", "file": {"uri": "https://x/y.pdf", "name": "y.pdf"}},
        {"kind": "text", "text": "d"},
        {"kind": "file", "file": {"bytes": "+/8="}},
    ]
    for block, error in (({"type": "image"}, "must contain 'base64', 'data', or 'url'"),
                         ({"type": "image", "base64": "@@"}, "must contain valid base64 data"),
                         ({"type": "file", "url": ""}, "'url' must be a non-empty string")):
        with pytest.raises(A2AError, match=error) as err:
            content_parts([block])
        assert err.value.code == -32006


def test_tool_results_show_in_history_but_not_in_the_reply():
    from agent_server.api.a2a.convert import history, reply_parts

    messages = [
        {"type": "human", "content": "q", "id": "h1", "additional_kwargs": {"a2a": {"task_start_id": "s1"}}},
        {"type": "ai", "content": "", "id": "a1", "tool_calls": [{"id": "c1", "name": "calc", "args": {}}]},
        {"type": "tool", "content": "42", "id": "t1", "tool_call_id": "c1", "name": "calc", "status": "success"},
        {"type": "system", "content": "internal", "id": "s1"},
        {"type": "ai", "content": "", "id": "a2"},
    ]
    got = history(messages, task_id="ctx:r1", context_id="ctx", scope="task", length=None, start_ids={"s1": "ctx:r1"})
    assert [(m["messageId"], m["role"]) for m in got] == [("h1", "ROLE_USER"), ("t1", "ROLE_AGENT")]
    assert got[1]["parts"] == [{"kind": "data", "data": {"tool_results": [
        {"toolCallId": "c1", "content": "42", "name": "calc", "status": "success"}]}}]
    assert reply_parts({"messages": messages}) == [{"kind": "text", "text": ""}]  # no agent text in the turn
    answered = [*messages, {"type": "ai", "content": [{"type": "text", "text": "it is 42"}], "id": "a3"}]
    assert reply_parts({"messages": answered}) == [{"kind": "text", "text": "it is 42"}]
    assert reply_parts({"steps": [1]}) == [{"kind": "text", "text": "{'steps': [1]}"}]
