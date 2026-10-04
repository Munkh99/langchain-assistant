"""Redis connection and key names.

Redis only carries ephemeral coordination data, as in the official Agent Server:
a wake-up list for queue workers, cancellation signals, and short-lived event
streams. Everything durable lives in Postgres.
"""

from uuid import UUID

from redis.asyncio import BlockingConnectionPool, Redis
from redis.asyncio.retry import Retry
from redis.backoff import ExponentialBackoff
from redis.exceptions import ConnectionError as RedisConnectionError

WAKE_KEY = "agent:wake"
CANCEL_CHANNEL = "agent:cancel"


def cancel_key(run_id: UUID | str) -> str:
    return f"agent:cancel:{run_id}"


# Longest server-side block we issue (BLPOP / XREAD BLOCK), in seconds.
MAX_BLOCK_SECONDS = 5
# redis-py >= 8 defaults to a 5 s socket timeout, which would fire during those
# blocking reads. Keep a timeout (so dead connections are still detected), but
# well above the longest block.
SOCKET_TIMEOUT_SECONDS = MAX_BLOCK_SECONDS * 6


def create_redis(uri: str, max_connections: int) -> Redis:
    # Blocking pool: callers wait for a free connection instead of failing when
    # many SSE subscribers are blocked in XREAD at once.
    pool = BlockingConnectionPool.from_url(
        uri,
        max_connections=max_connections,
        timeout=10,
        socket_timeout=SOCKET_TIMEOUT_SECONDS,
        socket_connect_timeout=5,
        socket_keepalive=True,
        health_check_interval=30,
        # After a Redis restart every pooled connection is dead and fails its
        # next command once; reconnect and retry instead of surfacing that.
        retry=Retry(ExponentialBackoff(cap=1, base=0.05), 3),
        retry_on_error=[RedisConnectionError],
    )
    return Redis(connection_pool=pool)
