import time

from agent_server.storage.redis import MAX_BLOCK_SECONDS, WAKE_KEY
from agent_server.storage.streams import RunEvents


async def test_blocking_reads_longer_than_redis_py_default_timeout(redis):
    # redis-py 8 defaults to a 5 s socket timeout; our blocking reads last 5 s.
    started = time.monotonic()
    assert await redis.blpop([WAKE_KEY + ":unused"], timeout=MAX_BLOCK_SECONDS + 0.5) is None
    assert time.monotonic() - started >= MAX_BLOCK_SECONDS


async def test_idle_run_stream_heartbeats_instead_of_failing(redis):
    async def not_done():
        return False

    stream = RunEvents(redis, 60).subscribe("idle-run", None, not_done, block_ms=MAX_BLOCK_SECONDS * 1000 + 500)
    assert await anext(stream) is None  # a heartbeat, not a TimeoutError
    await stream.aclose()


async def test_survives_redis_restart():
    """Pooled connections die when Redis restarts; commands must reconnect, not fail."""
    import asyncio
    import subprocess
    from pathlib import Path

    from agent_server.storage.redis import create_redis
    from conftest import REDIS_URI

    client = create_redis(REDIS_URI, 5)
    await asyncio.gather(*(client.ping() for _ in range(5)))  # fill the pool
    compose = Path(__file__).parent / "compose.yml"
    subprocess.run(["docker", "compose", "-f", str(compose), "restart", "redis"], check=True, capture_output=True)
    try:
        assert all(await asyncio.gather(*(client.ping() for _ in range(5))))
    finally:
        await client.aclose()
