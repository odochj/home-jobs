"""The queue client (apps SPEC 5.4), shared by every producer and worker."""

import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from pydantic.dataclasses import dataclass

from home_jobs.config import default_worker_id

FINISHED = frozenset({"done", "failed", "dead"})
DONE_CHANNEL = "core_jobs_done"

# A job may only be changed by the worker that still holds it.
_HELD = "id = %(id)s AND status = 'running' AND locked_by = %(worker)s"
_UNLOCK = "locked_by = NULL, heartbeat_at = NULL"


@dataclass(frozen=True)
class Job:
    id: int
    kind: str
    needs: str
    model_class: str | None
    payload: Any
    dedupe_key: str | None
    priority: int
    run_after: datetime
    attempts: int
    max_attempts: int
    status: str
    locked_by: str | None
    heartbeat_at: datetime | None
    result: Any
    error: str | None

    @property
    def finished(self) -> bool:
        return self.status in FINISHED


class JobClient:
    """Queue operations on one connection.

    On an autocommit connection (what `connect` gives) every call commits at once.
    Inside a caller's transaction, `enqueue` commits or rolls back with it.
    """

    def __init__(
        self,
        conn: psycopg.Connection,
        worker_id: str | None = None,
        *,
        backoff: timedelta = timedelta(seconds=30),
        max_backoff: timedelta = timedelta(hours=1),
    ):
        self.conn = conn
        self.worker_id = worker_id or default_worker_id()
        self.backoff = backoff
        self.max_backoff = max_backoff

    @classmethod
    def connect(cls, url: str, worker_id: str | None = None, **options) -> "JobClient":
        return cls(psycopg.connect(url, autocommit=True), worker_id, **options)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "JobClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _one(self, query: str, params: dict) -> Job | None:
        with (
            self.conn.transaction(),
            self.conn.cursor(row_factory=class_row(Job)) as cur,
        ):
            return cur.execute(query, params).fetchone()

    def _require_idle(self, method: str) -> None:
        if self.conn.info.transaction_status != TransactionStatus.IDLE:
            raise RuntimeError(f"{method} can't run inside an open transaction")

    def enqueue(
        self,
        kind: str,
        needs: str,
        payload: Any,
        *,
        dedupe_key: str | None,
        model_class: str | None = None,
        priority: int = 100,
        run_after: datetime | None = None,
        max_attempts: int = 3,
    ) -> Job:
        """Add a job. If `dedupe_key` is already there, return that job unchanged,
        whatever its status. `dedupe_key=None` always adds a new one."""
        params = {
            "kind": kind,
            "needs": needs,
            "model_class": model_class,
            "payload": Jsonb(payload),
            "dedupe_key": dedupe_key,
            "priority": priority,
            "run_after": run_after,
            "max_attempts": max_attempts,
        }
        with self.conn.transaction():
            job = self._one(
                """INSERT INTO core.jobs (kind, needs, model_class, payload, dedupe_key,
                                          priority, run_after, max_attempts)
                   VALUES (%(kind)s, %(needs)s, %(model_class)s, %(payload)s, %(dedupe_key)s,
                           %(priority)s, coalesce(%(run_after)s, now()), %(max_attempts)s)
                   ON CONFLICT (dedupe_key) DO NOTHING
                   RETURNING *""",
                params,
            )
            return job or self._one(
                "SELECT * FROM core.jobs WHERE dedupe_key = %(dedupe_key)s", params
            )

    def get(self, job_id: int) -> Job | None:
        return self._one("SELECT * FROM core.jobs WHERE id = %(id)s", {"id": job_id})

    def claim(
        self,
        kinds: Sequence[str] | None,
        needs: Sequence[str],
        model_classes: Sequence[str] | None = None,
    ) -> Job | None:
        """Take the most urgent due job, or None. `kinds=None` means any kind.
        `model_classes` limits `llm` jobs only; None means any."""
        self._require_idle("claim")
        return self._one(
            """UPDATE core.jobs
               SET status = 'running', attempts = attempts + 1,
                   locked_by = %(worker)s, heartbeat_at = now()
               WHERE id = (
                   SELECT id FROM core.jobs
                   WHERE status = 'queued' AND run_after <= now()
                     AND needs = ANY(%(needs)s::text[])
                     AND (%(kinds)s::text[] IS NULL OR kind = ANY(%(kinds)s::text[]))
                     AND (model_class IS NULL OR %(classes)s::text[] IS NULL
                          OR model_class = ANY(%(classes)s::text[]))
                   ORDER BY priority, run_after, id
                   FOR UPDATE SKIP LOCKED
                   LIMIT 1)
               RETURNING *""",
            {
                "worker": self.worker_id,
                "needs": list(needs),
                "kinds": None if kinds is None else list(kinds),
                "classes": None if model_classes is None else list(model_classes),
            },
        )

    def _update_held(self, job_id: int, changes: str, **params) -> Job | None:
        return self._one(
            f"UPDATE core.jobs SET {changes} WHERE {_HELD} RETURNING *",
            {"id": job_id, "worker": self.worker_id, **params},
        )

    def heartbeat(self, job_id: int) -> bool:
        """False means this worker no longer holds the job."""
        return self._update_held(job_id, "heartbeat_at = now()") is not None

    def complete(self, job_id: int, result: Any) -> bool:
        """Store the result and notify listeners. False: not ours, nothing written."""
        with self.conn.transaction():
            job = self._update_held(
                job_id,
                f"status = 'done', result = %(result)s, error = NULL, {_UNLOCK}",
                result=Jsonb(result),
            )
            if job:
                self.conn.execute(
                    "SELECT pg_notify(%s, %s)", (DONE_CHANNEL, str(job_id))
                )
        return job is not None

    def fail(self, job_id: int, error: str, *, permanent: bool = False) -> Job | None:
        """Re-queue with exponential backoff, or `dead` once attempts are used up.
        `permanent=True` marks it `failed` with no retry. None: not ours."""
        return self._update_held(
            job_id,
            f"""status = CASE WHEN %(permanent)s THEN 'failed'
                              WHEN attempts >= max_attempts THEN 'dead'
                              ELSE 'queued' END,
                run_after = CASE WHEN %(permanent)s OR attempts >= max_attempts THEN run_after
                                 ELSE now() + least(
                                     %(max_backoff)s,
                                     %(backoff)s * power(2, least(attempts - 1, 20)))
                            END,
                error = %(error)s, {_UNLOCK}""",
            error=error,
            permanent=permanent,
            backoff=self.backoff,
            max_backoff=self.max_backoff,
        )

    def release(self, job_id: int) -> bool:
        """Hand a job back unfinished (shutdown). It doesn't count as an attempt."""
        changes = f"status = 'queued', attempts = greatest(attempts - 1, 0), {_UNLOCK}"
        return self._update_held(job_id, changes) is not None

    def wait(self, job_id: int, timeout: float, poll: float = 0.5) -> Job:
        """Poll until the job is done, failed or dead. Raises TimeoutError."""
        self._require_idle("wait")
        deadline = time.monotonic() + timeout
        while True:
            job = self.get(job_id)
            if job is None:
                raise LookupError(f"no job {job_id}")
            if job.finished:
                return job
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"job {job_id} is still {job.status}")
            time.sleep(min(poll, remaining))
