"""API objects built from database rows, shared by the API servers and the queue workers."""

# Run kwargs only this server reads: who started the run, and which stream protocol it uses.
INTERNAL_RUN_KWARGS = ("auth_user", "protocol")


def run_out(row: dict) -> dict:
    return {
        "run_id": row["run_id"],
        "thread_id": row["thread_id"],
        "assistant_id": row["assistant_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "status": row["status"],
        "metadata": row["metadata"],
        "kwargs": {k: v for k, v in row["kwargs"].items() if k not in INTERNAL_RUN_KWARGS},
        "multitask_strategy": row["multitask_strategy"],
        "langsmith_session_name": None,
    }
