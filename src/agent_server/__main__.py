"""Entry point: `python -m agent_server`."""

import logging
import os

import uvicorn


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(
        "agent_server.api.app:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        # Scale with more containers (api / queue replicas), not processes per container.
        workers=1,
        # Open SSE connections get a few seconds, then close; clients reconnect
        # (through the load balancer) and resume. The queue worker's drain,
        # GRACEFUL_SHUTDOWN_SECONDS, runs after this in the app's lifespan.
        timeout_graceful_shutdown=5,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()