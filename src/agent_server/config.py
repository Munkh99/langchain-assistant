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
    # Same names and defaults as the official server.
    max_retries: int = 3  # BG_JOB_MAX_RETRIES
    run_timeout_seconds: float = 86400  # BG_JOB_TIMEOUT_SECS
    cron_interval_seconds: float = 5  # CRON_SCHEDULER_SLEEP_TIME
    # langgraph.json `checkpointer.ttl`: threads expire this many minutes after they are
    # created (None: never), checked every ttl_sweep_minutes.
    thread_ttl_minutes: float | None = None
    ttl_sweep_minutes: float = 5
    ttl_sweep_limit: int = 10000
    store: dict = field(default_factory=dict)  # langgraph.json `store` (index, ttl)
    env_file: str | None = field(default=None)
    auth: dict | None = field(default=None)  # langgraph.json "auth" section
    http: dict = field(default_factory=dict)  # langgraph.json "http" section (configurable_headers)
    webhooks: dict = field(default_factory=dict)  # langgraph.json "webhooks" (url policy, headers)


def _thread_ttl(config: dict) -> dict:
    ttl = (config.get("checkpointer") or {}).get("ttl") or {}
    if ttl.get("strategy", "delete") != "delete":
        # The Postgres checkpointer has no safe prune: deepagents keeps messages in a
        # DeltaChannel, and dropping older checkpoints would silently empty them.
        raise RuntimeError(
            f"checkpointer.ttl.strategy {ttl['strategy']!r} is not supported (keep_latest needs a "
            "checkpointer that implements aprune); use 'delete'"
        )
    return {
        "thread_ttl_minutes": ttl.get("default_ttl"),
        "ttl_sweep_minutes": ttl.get("sweep_interval_minutes", 5),
        "ttl_sweep_limit": ttl.get("sweep_limit", 10000),
    }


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
        max_retries=int(os.getenv("BG_JOB_MAX_RETRIES", "3")),
        run_timeout_seconds=float(os.getenv("BG_JOB_TIMEOUT_SECS", "86400")),
        cron_interval_seconds=float(os.getenv("CRON_SCHEDULER_SLEEP_TIME", "5")),
        env_file=env_file,
        auth=config.get("auth") if isinstance(config.get("auth"), dict) else None,
        store=config.get("store") or {},
        http=config.get("http") or {},
        webhooks=config.get("webhooks") or {},
        **_thread_ttl(config),
    )
