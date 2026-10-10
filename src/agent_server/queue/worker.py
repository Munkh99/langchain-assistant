"""Queue worker: claims runs from Postgres and executes them.

Mirrors the official Agent Server queue:
- Postgres is the queue. A claim atomically moves the oldest runnable run to
  ``running`` under this worker's lease, one run per thread across all workers.
- Redis ``agent:wake`` wakes idle workers when a run is created (sentinel only;
  a 5 s poll covers lost signals). Cancels arrive on the ``agent:cancel``
  channel, with the ``agent:cancel:{run_id}`` key re-checked on every heartbeat.
- Leases are renewed every heartbeat, from a thread with its own connection
  (``LeaseKeeper``), so graph code that blocks the event loop doesn't lose them.
  Any worker's reaper re-queues runs whose lease expired (their worker died);
  the next claim resumes them from their last checkpoint.
- ``stop()`` drains: no new claims, in-flight runs get a grace period, the rest
  are handed back to the queue for another worker to resume immediately.
"""

import asyncio
import logging
import os
import socket
import threading
import time
from uuid import UUID, uuid4

import psycopg
from redis.asyncio import Redis
from redis.exceptions import RedisError

from ..storage.db import RENEW_LEASES, Database
from ..storage.redis import CANCEL_CHANNEL, WAKE_KEY, cancel_key
from .executor import Executor

logger = logging.getLogger("agent_server.queue")

RESTART_ERROR = {"error": "ServerRestart", "message": "The worker running this run stopped"}


class LeaseKeeper:
    """Renews a worker's leases from its own thread and Postgres connection.

    Graphs share the worker's event loop, so sync code in an async node (a blocking
    HTTP client, heavy CPU) stalls every coroutine, the heartbeat included. Renewing
    from a thread keeps such a run's lease, instead of letting another worker resume
    it while it is still executing here (running its tools twice). A run held longer
    than ``max_hold_seconds`` is no longer renewed, so a loop that never unblocks
    can't keep it forever; its own timeout ends a run long before that otherwise.
    """

    def __init__(self, uri: str, worker_id: str, lease_seconds: float, interval: float, max_hold_seconds: float):
        self.uri = uri
        self.worker_id = worker_id
        self.lease_seconds = lease_seconds
        self.interval = interval
        self.max_hold_seconds = max_hold_seconds
        self._held: dict[UUID, float] = {}  # run id -> when it was claimed
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def add(self, run_id: UUID) -> None:
        with self._lock:
            self._held[run_id] = time.monotonic()

    def discard(self, run_id: UUID) -> None:
        with self._lock:
            self._held.pop(run_id, None)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._renew_forever, name="lease-keeper", daemon=True)
        self._thread.start()

    async def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            await asyncio.to_thread(self._thread.join)

    def _due(self) -> list[UUID]:
        now = time.monotonic()
        with self._lock:
            return [run_id for run_id, since in self._held.items() if now - since < self.max_hold_seconds]

    def _renew_forever(self) -> None:
        conn: psycopg.Connection | None = None
        while not self._stop.wait(self.interval):
            run_ids = self._due()
            if not run_ids:
                continue
            try:
                if conn is None or conn.closed:
                    conn = psycopg.connect(self.uri, autocommit=True, prepare_threshold=None, connect_timeout=10)
                conn.execute(RENEW_LEASES, (self.lease_seconds, self.worker_id, run_ids))
            except Exception as exc:  # noqa: BLE001 - retried next interval, with a fresh connection
                logger.warning("Lease renewal failed: %s", exc)
                if conn is not None:
                    conn.close()
                conn = None
        if conn is not None:
            conn.close()


class QueueWorker:
    def __init__(
        self,
        db: Database,
        redis: Redis,
        executor: Executor,
        *,
        concurrency: int = 10,
        lease_seconds: float = 30,
        heartbeat_seconds: float = 10,
        resume_interrupted: bool = True,
        poll_seconds: float = 5,
    ):
        self.db = db
        self.redis = redis
        self.executor = executor
        self.worker_id = f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:6]}"
        self.lease_seconds = lease_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.resume_interrupted = resume_interrupted
        self.poll_seconds = poll_seconds
        self._concurrency = concurrency
        self._slots = asyncio.Semaphore(concurrency)
        self._held: set[UUID] = set()  # claimed by us and not yet finished
        self._tasks: dict[UUID, asyncio.Task] = {}
        self._cancel_actions: dict[UUID, str] = {}
        self._cancelling: set[UUID] = set()
        self._claim_task: asyncio.Task | None = None
        self._loops: list[asyncio.Task] = []
        self._draining = False
        self._leases = LeaseKeeper(
            db.uri,
            self.worker_id,
            lease_seconds,
            heartbeat_seconds,
            max_hold_seconds=executor.run_timeout_seconds + lease_seconds,
        )

    @property
    def max_jobs(self) -> int:
        return self._concurrency

    @property
    def active_jobs(self) -> int:
        return len(self._tasks)

    async def start(self) -> None:
        logger.info("Queue worker %s started", self.worker_id)
        self._leases.start()
        self._loops = [
            asyncio.create_task(self._cancel_listener(), name="queue-cancel-listener"),
            asyncio.create_task(self._heartbeat_loop(), name="queue-heartbeat"),
            asyncio.create_task(self._reaper_loop(), name="queue-reaper"),
        ]
        self._claim_task = asyncio.create_task(self._claim_loop(), name="queue-claim")

    async def stop(self, grace_seconds: float, *, release: bool = True) -> None:
        """Drain: stop claiming, wait up to ``grace_seconds``, hand back the rest."""
        self._draining = True
        if self._claim_task is not None:
            self._claim_task.cancel()
            await asyncio.gather(self._claim_task, return_exceptions=True)
        running = [t for t in self._tasks.values() if not t.done()]
        if running and grace_seconds > 0:
            logger.info("Draining %d run(s) for up to %.0fs", len(running), grace_seconds)
            await asyncio.wait(running, timeout=grace_seconds)
        unfinished = [run_id for run_id, task in self._tasks.items() if not task.done()]
        tasks = list(self._tasks.values())
        for run_id in unfinished:
            self._tasks[run_id].cancel()  # no cancel action: the executor leaves the run 'running'
        await asyncio.gather(*tasks, return_exceptions=True)
        if release and unfinished:
            await self.db.release_runs(self.worker_id, unfinished)
            logger.info("Handed %d unfinished run(s) back to the queue", len(unfinished))
            for _ in unfinished:
                await self._wake()
        for loop in self._loops:
            loop.cancel()
        await asyncio.gather(*self._loops, return_exceptions=True)
        await self._leases.stop()

    # -- claiming -------------------------------------------------------------

    async def _claim_loop(self) -> None:
        while not self._draining:
            await self._slots.acquire()
            try:
                run = await self._next_run()
            except BaseException:
                self._slots.release()
                raise
            if run is None:
                self._slots.release()
                return
            await self._launch(run)

    async def _next_run(self) -> dict | None:
        while not self._draining:
            try:
                run = await self.db.claim_run(self.worker_id, self.lease_seconds)
            except Exception:  # noqa: BLE001 - keep the worker alive through DB blips
                logger.exception("Claiming a run failed")
                await asyncio.sleep(1)
                continue
            if run is not None:
                return run
            await self._wait_for_wake()
        return None

    async def _wait_for_wake(self) -> None:
        try:
            await self.redis.blpop([WAKE_KEY], timeout=self.poll_seconds)
        except RedisError as exc:
            logger.warning("Waiting for runs without Redis: %s", exc)
            await asyncio.sleep(self.poll_seconds)

    async def _wake(self) -> None:
        try:
            async with self.redis.pipeline(transaction=False) as pipe:
                pipe.lpush(WAKE_KEY, 1)
                pipe.ltrim(WAKE_KEY, 0, 999)
                await pipe.execute()
        except RedisError as exc:
            logger.warning("Could not signal workers: %s", exc)

    async def _launch(self, run: dict) -> None:
        run_id = run["run_id"]
        self._held.add(run_id)  # from here on the cancel listener records cancels for this run
        self._leases.add(run_id)
        try:
            action = await self.redis.get(cancel_key(run_id))
        except RedisError:
            action = None
        if action is not None:
            self._cancel_actions.setdefault(run_id, action.decode())
        precancelled = run_id in self._cancel_actions
        self._tasks[run_id] = asyncio.create_task(self._run(run, precancelled), name=f"run-{run_id}")

    async def _run(self, run: dict, precancelled: bool) -> None:
        run_id = run["run_id"]
        try:
            await self.executor.execute(
                run, self.worker_id, lambda: self._cancel_actions.pop(run_id, None), precancelled=precancelled
            )
        except asyncio.CancelledError:
            pass  # shutdown: stop() hands the run back
        except Exception:
            logger.exception("Run %s crashed the executor", run_id)
        finally:
            self._tasks.pop(run_id, None)
            self._held.discard(run_id)
            self._leases.discard(run_id)
            self._cancel_actions.pop(run_id, None)
            self._cancelling.discard(run_id)
            self._slots.release()
            if not self._draining:
                await self._wake()  # the next run on this thread may be runnable now

    # -- cancellation ---------------------------------------------------------

    def _signal_cancel(self, run_id: UUID, action: str) -> None:
        if run_id not in self._held or run_id in self._cancelling:
            return
        self._cancelling.add(run_id)
        self._cancel_actions[run_id] = action
        task = self._tasks.get(run_id)
        if task is not None and not task.done():
            logger.info("Cancelling run %s (%s)", run_id, action)
            task.cancel()
        # No task yet: _launch sees the recorded action and starts it precancelled.

    async def _cancel_listener(self) -> None:
        while True:
            pubsub = self.redis.pubsub()
            try:
                await pubsub.subscribe(CANCEL_CHANNEL)
                async for message in pubsub.listen():
                    if message["type"] != "message":
                        continue
                    try:
                        run_id = UUID(message["data"].decode())
                    except ValueError:
                        continue
                    if run_id in self._held:
                        action = await self.redis.get(cancel_key(run_id))
                        self._signal_cancel(run_id, action.decode() if action else "interrupt")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - heartbeat polling covers the gap
                logger.warning("Cancel listener disconnected: %s", exc)
                await asyncio.sleep(1)
            finally:
                try:
                    await pubsub.aclose()
                except Exception:  # noqa: BLE001
                    pass

    # -- leases ---------------------------------------------------------------

    async def _heartbeat_loop(self) -> None:
        # Leases are renewed by self._leases; this loop only re-checks cancel keys.
        while True:
            await asyncio.sleep(self.heartbeat_seconds)
            held = list(self._held)
            if not held:
                continue
            try:
                # Fallback for cancels published while the listener was reconnecting.
                actions = await self.redis.mget([cancel_key(run_id) for run_id in held])
                for run_id, action in zip(held, actions):
                    if action is not None:
                        self._signal_cancel(run_id, action.decode())
            except RedisError:
                pass

    async def _reaper_loop(self) -> None:
        while True:
            try:
                if self.resume_interrupted:
                    reaped = await self.db.reap_expired()
                    for run in reaped:
                        logger.info("Re-queued run %s: its worker stopped renewing the lease", run["run_id"])
                        await self._wake()
                else:
                    for run in await self.db.fail_expired(RESTART_ERROR):
                        logger.info("Run %s failed: its worker stopped", run["run_id"])
                        await self.executor.resync_thread(run["thread_id"], RESTART_ERROR)
                        try:
                            await self.executor.run_events.close(run["run_id"])
                        except RedisError:
                            pass
            except Exception as exc:  # noqa: BLE001
                logger.warning("Reaper failed: %s", exc)
            await asyncio.sleep(self.heartbeat_seconds)
