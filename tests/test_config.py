import json
import os

import pytest

from agent_server.config import load_settings


@pytest.fixture
def env(monkeypatch, tmp_path):
    config = tmp_path / "langgraph.json"
    config.write_text(json.dumps({"graphs": {"g": "./g.py:graph"}}))
    monkeypatch.setenv("LANGGRAPH_CONFIG", str(config))
    monkeypatch.setenv("DATABASE_URI", "postgresql://x")
    monkeypatch.setenv("REDIS_URI", "redis://x")
    for name in ("AGENT_SERVER_MODE", "RUN_LEASE_SECONDS", "RUN_HEARTBEAT_SECONDS", "GRACEFUL_SHUTDOWN_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_defaults(env):
    s = load_settings()
    assert (s.mode, s.redis_uri, s.run_lease_seconds, s.run_heartbeat_seconds, s.graceful_shutdown_seconds) == (
        "all", "redis://x", 30, 10, 30,
    )


def write_config(env, **sections):
    """Rewrite the fixture's langgraph.json with extra top-level sections."""
    with open(os.environ["LANGGRAPH_CONFIG"], "w") as f:
        json.dump({"graphs": {"g": "./g.py:graph"}, **sections}, f)


def test_ttl_sections(env):
    write_config(
        env,
        checkpointer={"ttl": {"strategy": "delete", "default_ttl": 43200, "sweep_interval_minutes": 60}},
        store={"ttl": {"default_ttl": 10080}, "index": {"dims": 3}},
    )
    s = load_settings()
    assert (s.thread_ttl_minutes, s.ttl_sweep_minutes, s.ttl_sweep_limit) == (43200, 60, 10000)
    assert s.store == {"ttl": {"default_ttl": 10080}, "index": {"dims": 3}}


def test_no_ttl_by_default(env):
    s = load_settings()
    assert (s.thread_ttl_minutes, s.ttl_sweep_minutes, s.store) == (None, 5, {})


def test_keep_latest_ttl_is_refused(env):
    write_config(env, checkpointer={"ttl": {"strategy": "keep_latest", "default_ttl": 60}})
    with pytest.raises(RuntimeError, match="keep_latest"):
        load_settings()


def test_redis_uri_required(env):
    env.delenv("REDIS_URI")
    with pytest.raises(RuntimeError, match="REDIS_URI"):
        load_settings()


def test_mode_validated(env):
    env.setenv("AGENT_SERVER_MODE", "worker")
    with pytest.raises(RuntimeError, match="AGENT_SERVER_MODE"):
        load_settings()
    env.setenv("AGENT_SERVER_MODE", "QUEUE")
    assert load_settings().mode == "queue"
