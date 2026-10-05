"""Server settings, read from environment variables and langgraph.json."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

MODES = ("all", "api", "queue")


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class Settings:
    database_uri: str
    redis_uri: str
    config_path: Path
    graphs: dict[str, str]
    pool_max_size: int
    max_concurrent_runs: int
    stream_retention_seconds: int
    resume_interrupted_runs: bool
    # "all": serve HTTP and execute runs (single host). "api": HTTP only. "queue": execute runs only.
    mode: str = "all"
    redis_max_connections: int = 500
    run_lease_seconds: int = 30
    run_heartbeat_seconds: int = 10
    graceful_shutdown_seconds: int = 30
    env_file: str | None = field(default=None)
    auth: dict | None = field(default=None)  # langgraph.json "auth" section


def load_settings() -> Settings:
    config_path = Path(os.getenv("LANGGRAPH_CONFIG", "langgraph.json")).resolve()
    config = json.loads(config_path.read_text())
    graphs = config.get("graphs") or {}
    if not graphs:
        raise RuntimeError(f"No graphs defined in {config_path}")

    database_uri = os.getenv("DATABASE_URI") or os.getenv("POSTGRES_URI")
    if not database_uri:
        raise RuntimeError("DATABASE_URI is required (a postgres:// connection string)")
    redis_uri = os.getenv("REDIS_URI")
    if not redis_uri:
        raise RuntimeError("REDIS_URI is required (a redis:// connection string)")
    mode = os.getenv("AGENT_SERVER_MODE", "all").lower()
    if mode not in MODES:
        raise RuntimeError(f"AGENT_SERVER_MODE must be one of {', '.join(MODES)}, got {mode!r}")

    env_file = config.get("env") if isinstance(config.get("env"), str) else None
    return Settings(
        database_uri=database_uri,
        redis_uri=redis_uri,
        config_path=config_path,
        graphs=graphs,
        pool_max_size=int(os.getenv("DB_POOL_MAX_SIZE", "20")),
        max_concurrent_runs=int(os.getenv("N_JOBS_PER_WORKER", "10")),
        stream_retention_seconds=int(os.getenv("STREAM_RETENTION_SECONDS", "300")),
        resume_interrupted_runs=_bool("RESUME_INTERRUPTED_RUNS", True),
        mode=mode,
        redis_max_connections=int(os.getenv("REDIS_MAX_CONNECTIONS", "500")),
        run_lease_seconds=int(os.getenv("RUN_LEASE_SECONDS", "30")),
        run_heartbeat_seconds=int(os.getenv("RUN_HEARTBEAT_SECONDS", "10")),
        graceful_shutdown_seconds=int(os.getenv("GRACEFUL_SHUTDOWN_SECONDS", "30")),
        env_file=env_file,
        auth=config.get("auth") if isinstance(config.get("auth"), dict) else None,
    )
