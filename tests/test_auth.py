"""Custom auth (langgraph.json "auth"), as in https://docs.langchain.com/langsmith/auth."""

import asyncio
import json
import socket
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
import uvicorn
from langgraph_sdk import Auth, get_client
from langgraph_sdk.errors import NotFoundError, PermissionDeniedError

from agent_server.auth import Authorizer, AuthUser, filter_sql, matches
from agent_server.queue.executor import build_config
from conftest import GRAPHS_DIR, PG_URI, REDIS_URI

G = "t"


def user(text):
    return {"messages": [{"role": "user", "content": text}]}


# -- unit: users, handler choice, filters ----------------------------------------


def test_user_coercion():
    assert AuthUser.coerce("alice") == {
        "identity": "alice", "display_name": "alice", "is_authenticated": True, "permissions": [],
    }
    u = AuthUser.coerce({"identity": "bob", "permissions": ("a",), "team": "x"})
    assert (u.identity, u.permissions, u["team"], u.display_name) == ("bob", ["a"], "x", "bob")
    with pytest.raises(TypeError):
        AuthUser.coerce({"name": "no identity"})


def test_custom_user_fields_read_as_attributes():
    assert AuthUser.coerce({"identity": "bob", "org_id": "o-1"}).org_id == "o-1"
    with pytest.raises(AttributeError):
        AuthUser.coerce("bob").org_id

    class ProviderUser:  # some identity SDKs return objects, not dicts
        identity = "carol"

        def __init__(self):
            self.org_id = "o-2"

    carol = AuthUser.coerce(ProviderUser())
    assert (carol.identity, carol.org_id, carol["org_id"]) == ("carol", "o-2", "o-2")


async def test_failed_assert_in_a_handler_means_forbidden():
    auth = Auth()

    @auth.authenticate
    async def authenticate(authorization: str):
        return "u"

    @auth.on.store
    async def own_namespace_only(ctx, value):  # the docs' store-auth pattern
        assert value["namespace"][0] == ctx.user.identity, "Not your namespace"

    authorizer = Authorizer(auth)
    with pytest.raises(Auth.exceptions.HTTPException) as err:
        await authorizer.authorize(AuthUser.coerce("u"), "store", "get", {"namespace": ("v",), "key": "k"})
    # `in`: pytest rewrites asserts in this file and appends its explanation to the message
    assert err.value.status_code == 403 and "Not your namespace" in err.value.detail


def test_clients_cannot_set_the_auth_keys():
    spoof = {"langgraph_auth_user": {"identity": "admin"}, "langgraph_auth_user_id": "admin",
             "langgraph_auth_permissions": ["admin"]}
    assistant = {"assistant_id": uuid4(), "graph_id": G, "config": {"configurable": dict(spoof)}, "context": {}}
    payload = {"config": {"configurable": {**spoof, "model": "m"}}, "context": {**spoof, "tone": "dry"}}
    config, context = build_config(assistant, uuid4(), uuid4(), payload)
    configurable = config["configurable"]
    assert (configurable["langgraph_auth_user"], configurable["langgraph_auth_user_id"],
            configurable["langgraph_auth_permissions"]) == (None, "", [])
    assert configurable["model"] == "m" and context == {"tone": "dry"}


def test_authorizer_validates_auth_object():
    with pytest.raises(ValueError, match="authenticate"):
        Authorizer(Auth())
    auth = Auth()

    @auth.authenticate
    async def authenticate(cookies: str):
        return "x"

    with pytest.raises(ValueError, match="unsupported parameter"):
        Authorizer(auth)


async def test_most_specific_handler_wins():
    auth = Auth()
    calls = []

    @auth.authenticate
    async def authenticate(authorization: str):
        return "u"

    @auth.on
    async def anything(ctx, value):
        calls.append("global")

    @auth.on.threads
    async def threads(ctx, value):
        calls.append("threads")

    @auth.on.threads.create
    async def thread_create(ctx, value):
        calls.append(f"threads.create by {ctx.user.identity} ({ctx.resource}.{ctx.action})")
        return {"owner": "u"}

    authorizer = Authorizer(auth)
    me = AuthUser.coerce("u")
    assert await authorizer.authorize(me, "threads", "create", {}) == {"owner": "u"}
    await authorizer.authorize(me, "threads", "read", {})
    await authorizer.authorize(me, "assistants", "read", {})
    assert calls == ["threads.create by u (threads.create)", "threads", "global"]


async def test_false_means_forbidden_and_none_means_everything():
    auth = Auth()

    @auth.authenticate
    async def authenticate(authorization: str):
        return "u"

    @auth.on.threads.delete
    async def no_deletes(ctx, value):
        return False

    authorizer = Authorizer(auth)
    me = AuthUser.coerce("u")
    with pytest.raises(Auth.exceptions.HTTPException) as err:
        await authorizer.authorize(me, "threads", "delete", {})
    assert err.value.status_code == 403
    assert await authorizer.authorize(me, "threads", "read", {}) is None  # no handler at all


@pytest.mark.parametrize(
    ("metadata", "filters", "expected"),
    [
        ({"owner": "a"}, {"owner": "a"}, True),
        ({"owner": "a"}, {"owner": {"$eq": "b"}}, False),
        ({}, {"owner": "a"}, False),
        ({"users": ["a", "b"]}, {"users": {"$contains": "a"}}, True),
        ({"users": ["a", "b"]}, {"users": {"$contains": ["a", "b"]}}, True),
        ({"users": ["a"]}, {"users": {"$contains": ["a", "c"]}}, False),
        ({"users": "a"}, {"users": {"$contains": "a"}}, False),
        ({"owner": "a", "org": "o"}, {"owner": "a", "org": "x"}, False),
        ({"owner": "a"}, None, True),
        ({"owner": "a"}, {"$or": [{"owner": "a"}, {"shared": True}]}, True),
        ({"shared": True}, {"$or": [{"owner": "a"}, {"shared": True}]}, True),
        ({"owner": "b"}, {"$or": [{"owner": "a"}, {"shared": True}]}, False),
        ({"owner": "a", "org": "o"}, {"$and": [{"owner": "a"}, {"org": "o"}]}, True),
        ({"owner": "a"}, {"$and": [{"owner": "a"}, {"org": "o"}]}, False),
        ({"org": "o", "owner": "b"}, {"org": "o", "$or": [{"owner": "a"}, {"owner": "b"}]}, True),
        ({"org": "x", "owner": "b"}, {"org": "o", "$or": [{"owner": "a"}, {"owner": "b"}]}, False),
        ({"users": ["b"]}, {"$or": [{"owner": "a"}, {"$and": [{"users": {"$contains": "b"}}, {"x": None}]}]}, False),
    ],
)
def test_matches(metadata, filters, expected):
    assert matches(metadata, filters) is expected


@pytest.mark.parametrize(
    "filters",
    [
        {"$or": [{"owner": "a"}]},  # fewer than two groups
        {"$and": {"owner": "a"}},  # not a list
        {"$or": [{"a": 1}, {"$or": [{"b": 1}, {"$or": [{"c": 1}, {"d": 1}]}]}]},  # nested 3 deep
    ],
)
def test_invalid_boolean_filters_are_rejected(filters):
    with pytest.raises(ValueError):
        matches({}, filters)
    with pytest.raises(ValueError):
        filter_sql(filters)


async def test_sql_filters_match_python_filters(db):
    rows = [{"owner": "a"}, {"owner": "b"}, {"owner": "a", "users": ["x", "y"]}, {"users": "x"}]
    for metadata in rows:
        await db.create_thread(uuid4(), metadata, "raise")
    for filters in ({"owner": "a"}, {"owner": {"$eq": "b"}}, {"users": {"$contains": "x"}},
                    {"users": {"$contains": ["x", "y"]}}, {"owner": "a", "users": {"$contains": "y"}},
                    {"$or": [{"owner": "b"}, {"users": {"$contains": "x"}}]},
                    {"$and": [{"owner": "a"}, {"users": {"$contains": "y"}}]},
                    {"owner": "a", "$or": [{"users": {"$contains": "x"}}, {"owner": "b"}]}):
        found = await db.search_threads({"limit": 100}, filters)
        assert sorted(json.dumps(r["metadata"], sort_keys=True) for r in found) == sorted(
            json.dumps(m, sort_keys=True) for m in rows if matches(m, filters)
        ), filters
        assert await db.count_threads({}, filters) == len(found)


# -- API --------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest_asyncio.fixture
async def url(db, redis, monkeypatch):
    monkeypatch.setenv("LANGGRAPH_CONFIG", str(GRAPHS_DIR / "langgraph_auth.json"))
    monkeypatch.setenv("DATABASE_URI", PG_URI)
    monkeypatch.setenv("REDIS_URI", REDIS_URI)
    monkeypatch.setenv("AGENT_SERVER_MODE", "all")
    monkeypatch.setenv("RUN_HEARTBEAT_SECONDS", "1")
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_SECONDS", "5")
    monkeypatch.setenv("CRON_SCHEDULER_SLEEP_TIME", "3600")  # tests tick the scheduler themselves
    from agent_server.api.app import app

    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=1)
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    await task


def client_for(url, who):
    return get_client(url=url, api_key=None, headers={"Authorization": f"Bearer {who}"})


@pytest_asyncio.fixture
async def alice(url):
    return client_for(url, "alice")


@pytest_asyncio.fixture
async def bob(url):
    return client_for(url, "bob")


@pytest_asyncio.fixture
async def http(url):
    async with httpx.AsyncClient(base_url=url, timeout=30) as h:
        yield h


def bearer(who):
    return {"Authorization": f"Bearer {who}"}


async def status_of(call) -> int:
    """HTTP status of a failing SDK call (some SDK methods raise raw httpx errors)."""
    try:
        await call()
    except (NotFoundError, httpx.HTTPStatusError) as exc:
        response = getattr(exc, "response", None)
        return response.status_code if response is not None else 404
    return 200


async def test_requests_need_a_valid_token(http):
    assert (await http.get("/ok")).status_code == 200
    assert (await http.get("/info")).status_code == 200
    resp = await http.post("/threads/search", json={})
    assert resp.status_code == 401 and resp.json() == {"detail": "Invalid token"}
    assert (await http.post("/threads/search", json={}, headers={"x-api-key": "alice"})).status_code == 401
    assert (await http.post("/threads/search", json={}, headers=bearer("mallory"))).status_code == 401
    assert (await http.post("/threads/search", json={}, headers=bearer("alice"))).status_code == 200


async def test_threads_are_private_to_their_owner(alice, bob):
    thread = await alice.threads.create(metadata={"topic": "x"})
    tid = thread["thread_id"]
    assert thread["metadata"] == {"topic": "x", "owner": "alice"}
    await alice.runs.wait(tid, G, input=user("hi"))

    assert [t["thread_id"] for t in await alice.threads.search()] == [tid]
    assert await bob.threads.search() == []
    assert await bob.threads.count() == 0 and await alice.threads.count() == 1
    for call in (
        lambda: bob.threads.get(tid),
        lambda: bob.threads.get_state(tid),
        lambda: bob.threads.get_history(tid),
        lambda: bob.threads.update(tid, metadata={"owner": "bob"}),
        lambda: bob.threads.update_state(tid, {"messages": []}),
        lambda: bob.threads.delete(tid),
        lambda: bob.runs.list(tid),
        lambda: bob.runs.create(tid, G, input=user("hi")),
        lambda: bob.runs.wait(tid, G, input=user("hi")),
    ):
        assert await status_of(call) == 404
    assert (await alice.threads.get(tid))["metadata"]["owner"] == "alice"


async def test_runs_inherit_thread_access(alice, bob, http):
    tid = (await alice.threads.create())["thread_id"]
    run = await alice.runs.create(tid, G, input=user("hi"))
    await alice.runs.join(tid, run["run_id"])
    rid = run["run_id"]
    assert run["metadata"]["owner"] == "alice" and "auth_user" not in run["kwargs"]
    for path, method in (
        (f"/threads/{tid}/runs/{rid}", "GET"),
        (f"/threads/{tid}/runs/{rid}/join", "GET"),
        (f"/threads/{tid}/runs/{rid}/stream", "GET"),
        (f"/threads/{tid}/runs/{rid}/cancel", "POST"),
        (f"/threads/{tid}/runs/{rid}", "DELETE"),
        (f"/runs/{rid}", "GET"),
        (f"/runs/{rid}", "DELETE"),
    ):
        assert (await http.request(method, path, headers=bearer("bob"))).status_code == 404, path
    assert (await http.post("/runs/search", json={}, headers=bearer("bob"))).json() == []
    assert [r["run_id"] for r in (await http.post("/runs/search", json={}, headers=bearer("alice"))).json()] == [rid]
    assert (await alice.runs.get(tid, rid))["status"] == "success"


async def test_graph_receives_the_authenticated_user(alice):
    out = await alice.runs.wait(None, G, input=user("WHO"))  # stateless: temp thread, still owned
    assert out["messages"][-1]["content"] == "you are alice (alice, team-alice, [])"


async def test_run_creating_a_thread_gives_it_an_owner(alice, bob):
    tid = str(uuid4())
    await alice.runs.wait(tid, G, input=user("hi"), if_not_exists="create")
    assert (await alice.threads.get(tid))["metadata"]["owner"] == "alice"
    with pytest.raises(NotFoundError):
        await bob.threads.get(tid)


async def test_protocol_v2_commands_and_stream_are_authorized(http):
    tid = str(uuid4())
    start = {"id": 1, "method": "run.start", "params": {"assistant_id": G, "input": user("ASK")}}
    assert (await http.post(f"/threads/{tid}/commands", json=start, headers=bearer("alice"))).json()["type"] == "success"
    thread = (await http.get(f"/threads/{tid}", headers=bearer("alice"))).json()
    assert thread["metadata"]["owner"] == "alice"

    stolen = (await http.post(f"/threads/{tid}/commands", json={**start, "id": 2}, headers=bearer("bob"))).json()
    assert stolen["type"] == "error" and stolen["error"] == "no_such_run"
    respond = {"id": 3, "method": "input.respond", "params": {"interrupt_id": "whatever", "response": "x"}}
    stolen = (await http.post(f"/threads/{tid}/commands", json=respond, headers=bearer("bob"))).json()
    assert stolen["type"] == "error" and stolen["error"] == "no_such_run"  # not no_such_interrupt
    resp = await http.post(f"/threads/{tid}/stream/events", json={"channels": ["lifecycle"]}, headers=bearer("bob"))
    assert resp.status_code == 404


async def test_store_is_isolated_per_user(alice, bob):
    await alice.store.put_item(["prefs"], "theme", {"v": "dark"})
    await bob.store.put_item(["prefs"], "theme", {"v": "light"})
    assert (await alice.store.get_item(["prefs"], "theme"))["value"] == {"v": "dark"}
    assert (await bob.store.get_item(["prefs"], "theme"))["value"] == {"v": "light"}
    assert (await alice.store.get_item(["prefs"], "theme"))["namespace"] == ["alice", "prefs"]
    assert [i["value"] for i in (await bob.store.search_items(["prefs"]))["items"]] == [{"v": "light"}]
    assert (await alice.store.list_namespaces())["namespaces"] == [["alice", "prefs"]]
    await bob.store.delete_item(["prefs"], "theme")
    assert (await alice.store.get_item(["prefs"], "theme"))["value"] == {"v": "dark"}


async def test_assistants_follow_their_handlers(alice, url):
    assert (await alice.assistants.get(G))["graph_id"] == G  # read: open to everyone
    assert [a["graph_id"] for a in await alice.assistants.search()] == [G]
    mine = await alice.assistants.create(G, name="mine")
    assert mine["metadata"]["owner"] == "alice"
    bob = client_for(url, "bob")
    with pytest.raises(NotFoundError):  # update falls back to the owner-only global handler
        await bob.assistants.update(mine["assistant_id"], name="hijacked")
    with pytest.raises(PermissionDeniedError):  # the delete handler returns False without the permission
        await alice.assistants.delete(mine["assistant_id"])
    await client_for(url, "admin").assistants.delete(mine["assistant_id"])


async def test_runs_check_the_assistants_read_handler(alice, url, http):
    mine = (await alice.assistants.create(G, name="alice's"))["assistant_id"]
    eve = client_for(url, "eve")  # her read handler only matches assistants she owns
    out = await eve.runs.wait(None, G, input=user("WHO"))  # the graph's default assistant: no check
    assert out["messages"][-1]["content"].startswith("you are eve")
    assert await status_of(lambda: eve.runs.wait(None, mine, input=user("hi"))) == 404
    tid = (await eve.threads.create())["thread_id"]
    assert await status_of(lambda: eve.runs.create(tid, mine, input=user("hi"))) == 404
    start = {"id": 1, "method": "run.start", "params": {"assistant_id": mine, "input": user("hi")}}
    resp = (await http.post(f"/threads/{tid}/commands", json=start, headers=bearer("eve"))).json()
    assert resp["type"] == "error"
    assert (await alice.runs.wait(None, mine, input=user("hi")))["messages"][-1]["content"] == "PONG from the fake model"


async def test_create_if_exists_does_not_hand_out_someone_elses_assistant(alice, http):
    mine = await alice.assistants.create(G, name="mine")
    again = {"graph_id": G, "assistant_id": mine["assistant_id"], "if_exists": "do_nothing"}
    resp = await http.post("/assistants", json=again, headers=bearer("bob"))
    assert resp.status_code == 409 and "mine" not in resp.text
    resp = await http.post("/assistants", json=again, headers=bearer("alice"))
    assert resp.status_code == 200 and resp.json()["name"] == "mine"


async def test_auth_errors_carry_cors_headers(http):
    resp = await http.post("/threads/search", json={}, headers={"Origin": "http://ui.example"})
    assert resp.status_code == 401
    assert resp.headers.get("access-control-allow-origin") in ("*", "http://ui.example")


async def test_store_get_of_a_missing_item_is_null(alice):
    assert await alice.store.get_item(["nothing"], "here") is None


async def test_crons_are_private_and_run_as_their_creator(alice, bob, http, db):
    from agent_server.api.common import server

    tid = (await alice.threads.create())["thread_id"]
    cron = await alice.crons.create_for_thread(tid, G, schedule="* * * * *", input=user("WHO"))
    assert (cron["metadata"]["owner"], cron["user_id"]) == ("alice", "alice")
    assert await bob.crons.search() == [] and await bob.crons.count() == 0
    for method in ("GET", "DELETE"):
        assert (await http.request(method, f"/runs/crons/{cron['cron_id']}", headers=bearer("bob"))).status_code == 404
    on_alices_thread = {"assistant_id": G, "schedule": "* * * * *"}
    assert (await http.post(f"/threads/{tid}/runs/crons", json=on_alices_thread, headers=bearer("bob"))).status_code == 404

    async with db.pool.connection() as conn:
        await conn.execute("UPDATE crons SET next_run_date = now() - interval '1 second'")
    assert await server.crons.tick() == 1
    run = (await alice.runs.list(tid))[0]
    await alice.runs.join(tid, run["run_id"])
    state = await alice.threads.get_state(tid)
    assert state["values"]["messages"][-1]["content"].startswith("you are alice")


# -- the project's own auth.py (per-caller bearer tokens checked with the provider) ----


async def test_a2a_tasks_are_private_to_their_owner(http):
    a2a = "/a2a/8c7677b4-3ef8-54b0-8846-c6ca0bd4124f"

    async def rpc(who, method, **params):
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        resp = await http.post(a2a, json=body, headers={**bearer(who), "accept": "application/json"})
        assert resp.status_code == 200
        return resp.json()

    def message(text, **extra):
        return {"message": {"role": "ROLE_USER", "messageId": str(uuid4()), "parts": [{"text": text}], **extra}}

    assert (await http.get(a2a)).status_code == 401  # cards and calls need a token too
    assert (await http.post(a2a, json={})).status_code == 401
    task = (await rpc("alice", "SendMessage", **message("hi")))["result"]["task"]
    ctx = task["contextId"]
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    assert [t["id"] for t in (await rpc("alice", "ListTasks"))["result"]["tasks"]] == [task["id"]]

    assert (await rpc("bob", "ListTasks"))["result"]["tasks"] == []
    for method in ("GetTask", "CancelTask"):
        assert (await rpc("bob", method, id=task["id"]))["error"]["code"] == -32001, method
    assert (await rpc("bob", "SendMessage", **message("more", taskId=task["id"])))["error"]["code"] == -32001
    hijack = (await rpc("bob", "SendMessage", **message("mine now", contextId=ctx)))["error"]
    assert hijack["data"] == {"thread_id": ctx, "error_type": "thread_not_found"}
    assert (await rpc("alice", "GetTask", id=task["id"]))["result"]["status"]["state"] == "TASK_STATE_COMPLETED"


async def test_project_auth_verifies_bearer_tokens_with_the_provider(monkeypatch):
    from pathlib import Path

    from agent_server.graphs import import_export
    from starlette.requests import Request

    monkeypatch.setenv("AUTH_USERINFO_URL", "https://idp.example/userinfo")
    root = Path(__file__).parents[1]
    module_auth = import_export("./src/langchain_assistant/auth.py:auth", root, "project_auth_under_test", "auth")
    module = __import__("sys").modules["project_auth_under_test"]

    def provider(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://idp.example/userinfo"
        if request.headers["authorization"] == "Bearer good":
            return httpx.Response(200, json={"sub": "u-1", "email": "a@example.com", "name": "Ann"})
        return httpx.Response(401)

    monkeypatch.setattr(module, "_provider", httpx.AsyncClient(transport=httpx.MockTransport(provider)))
    authorizer = Authorizer(module_auth)

    def request(authorization=None):
        headers = [(b"authorization", authorization.encode())] if authorization else []
        return Request({"type": "http", "method": "GET", "path": "/threads", "headers": headers, "query_string": b""})

    user_ = await authorizer.authenticate(request("Bearer good"))
    assert (user_.identity, user_.display_name, user_["email"]) == ("u-1", "Ann", "a@example.com")
    for bad in (None, "Basic good", "Bearer bad"):
        with pytest.raises(Auth.exceptions.HTTPException) as err:
            await authorizer.authenticate(request(bad))
        assert err.value.status_code == 401
    # single-owner threads, per-user store, shared default assistant
    value = {"metadata": {}}
    assert await authorizer.authorize(user_, "threads", "create", value) == {"owner": "u-1"}
    assert value["metadata"] == {"owner": "u-1"}
    assert await authorizer.authorize(user_, "assistants", "read", {"assistant_id": "x"}) is None
    store_value = {"namespace": ("memories",), "key": "k"}
    await authorizer.authorize(user_, "store", "get", store_value)
    assert store_value["namespace"] == ("u-1", "memories")
    # organization skills: everyone reads, nobody writes through the API
    skills_value = {"namespace": ("skills",)}
    assert await authorizer.authorize(user_, "store", "search", skills_value) is None
    assert skills_value["namespace"] == ("skills",)
    for action in ("put", "delete"):
        with pytest.raises(Auth.exceptions.HTTPException) as err:
            await authorizer.authorize(user_, "store", action, {"namespace": ("skills",), "key": "/x/SKILL.md"})
        assert err.value.status_code == 403
    # per-user skills and memories: the caller's identity is filled in, another user's is refused
    mine = {"namespace": ("asst", "my-skills")}
    await authorizer.authorize(user_, "store", "search", mine)
    assert mine["namespace"] == ("asst", "my-skills", "u-1")
    with pytest.raises(Auth.exceptions.HTTPException) as err:
        await authorizer.authorize(user_, "store", "get", {"namespace": ("asst", "memories", "u-2"), "key": "k"})
    assert err.value.status_code == 403
