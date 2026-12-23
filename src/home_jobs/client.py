"""The queue client (apps SPEC 5.4), shared by every producer and worker."""

import hashlib
import json
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from pydantic.dataclasses import dataclass

from home_jobs.config import WorkerSettings

FINISHED = frozenset({"done", "failed", "dead"})
DONE_CHANNEL = "core_jobs_done"

# A job may only be changed by the worker that still holds it.
# `attempts` tells two claims by one worker_id apart (a stale run after a reap).
_HELD = """id = %(id)s AND status = 'running' AND locked_by = %(worker)s
           AND attempts = %(attempts)s"""
_UNLOCK = "locked_by = NULL, heartbeat_at = NULL"


def dedupe_key(
    kind: str, input_sha256: str, prompt_version: str, model_class: str | None = None
) -> str:
    """The key to pass to `enqueue` (code SPEC 1.3). The exact model isn't part of
    it: the worker picks that and records it in `result.model`."""
    parts = json.dumps([kind, input_sha256, prompt_version, model_class])
    return hashlib.sha256(parts.encode()).hexdigest()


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
        self.worker_id = worker_id or WorkerSettings().worker_id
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

    def _notify(self, job: Job) -> None:
        """Tell listeners that a job has finished, and how."""
        if job.finished:
            payload = json.dumps({"id": job.id, "status": job.status})
            self.conn.execute("SELECT pg_notify(%s, %s)", (DONE_CHANNEL, payload))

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
        *,
        last: Sequence[int] = (),
    ) -> Job | None:
        """Take the most urgent due job, or None. `kinds=None` means any kind.
        `model_classes` limits `llm` jobs only; None means any. The ids in `last`
        are taken only when no other job is due."""
        if any(isinstance(arg, str) for arg in (kinds, needs, model_classes)):
            raise TypeError("kinds, needs and model_classes are lists, not strings")
        self._require_idle("claim")
        # Only when needed: the extra term stops Postgres using the claim index.
        avoid = "id = ANY(%(last)s::bigint[]), " if last else ""
        return self._one(
            f"""UPDATE core.jobs
               SET status = 'running', attempts = attempts + 1,
                   locked_by = %(worker)s, heartbeat_at = now()
               WHERE id = (
                   SELECT id FROM core.jobs
                   WHERE status = 'queued' AND run_after <= now()
                     AND needs = ANY(%(needs)s::text[])
                     AND (%(kinds)s::text[] IS NULL OR kind = ANY(%(kinds)s::text[]))
                     AND (model_class IS NULL OR %(classes)s::text[] IS NULL
                          OR model_class = ANY(%(classes)s::text[]))
                   ORDER BY {avoid}priority, run_after, id
                   FOR UPDATE SKIP LOCKED
                   LIMIT 1)
               RETURNING *""",
            {
                "worker": self.worker_id,
                "last": list(last),
                "needs": list(needs),
                "kinds": None if kinds is None else list(kinds),
                "classes": None if model_classes is None else list(model_classes),
            },
        )

    def _update_held(self, job: Job, changes: str, **params) -> Job | None:
        """Change a job this claim still holds, and notify if that finished it."""
        with self.conn.transaction():
            changed = self._one(
                f"UPDATE core.jobs SET {changes} WHERE {_HELD} RETURNING *",
                {
                    "id": job.id,
                    "worker": self.worker_id,
                    "attempts": job.attempts,
                    **params,
                },
            )
            if changed:
                self._notify(changed)
        return changed

    # The four calls below take the Job that `claim` returned. They do nothing
    # if that claim has been lost.

    def heartbeat(self, job: Job) -> bool:
        """False means this claim no longer holds the job. Refuses to run inside a
        transaction, where nobody else would see it."""
        self._require_idle("heartbeat")
        return self._update_held(job, "heartbeat_at = now()") is not None

    def complete(self, job: Job, result: Any) -> bool:
        """Store the result. False: not ours, nothing written. Raises ValueError
        (or TypeError) for a result jsonb can't hold, such as one with \\u0000;
        the job stays running, so `fail` it."""
        changes = f"status = 'done', result = %(result)s, error = NULL, {_UNLOCK}"
        try:
            return self._update_held(job, changes, result=Jsonb(result)) is not None
        except psycopg.DataError as error:
            raise ValueError(f"result can't be stored: {error}") from error

    def fail(self, job: Job, error: str, *, permanent: bool = False) -> Job | None:
        """Re-queue with exponential backoff, or `dead` once attempts are used up.
        `permanent=True` marks it `failed` with no retry. None: not ours."""
        # Text can't hold NUL or lone surrogates, and failing must not fail.
        error = error.replace("\x00", "").encode(errors="replace").decode()
        return self._update_held(
            job,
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

    def release(self, job: Job, delay: timedelta | None = None) -> bool:
        """Hand a job back unfinished. It doesn't count as an attempt. With `delay`,
        it isn't due again until then, so that other jobs go first."""
        changes = f"""status = 'queued', attempts = greatest(attempts - 1, 0),
            run_after = coalesce(now() + %(delay)s::interval, run_after), {_UNLOCK}"""
        return self._update_held(job, changes, delay=delay) is not None

    def requeue(self, job_id: int) -> Job | None:
        """Retry a `failed` or `dead` job from scratch. None: it is neither.
        For the owning app, at most once per run for each job.

        Limit: attempts start again at 0, so a run that was reaped to `dead` and is
        still alive can match a later claim made under the same worker_id."""
        return self._one(
            f"""UPDATE core.jobs
                SET status = 'queued', attempts = 0, run_after = now(),
                    result = NULL, error = NULL, {_UNLOCK}
                WHERE id = %(id)s AND status IN ('failed', 'dead')
                RETURNING *""",
            {"id": job_id},
        )

    def reap(self, older_than: timedelta = timedelta(minutes=10)) -> list[Job]:
        """Re-queue running jobs with no heartbeat for `older_than`, or mark them
        `dead` if their attempts are used up. Safe to run from several places."""
        with self.conn.transaction():
            with self.conn.cursor(row_factory=class_row(Job)) as cur:
                jobs = cur.execute(
                    f"""UPDATE core.jobs
                        SET status = CASE WHEN attempts >= max_attempts THEN 'dead'
                                          ELSE 'queued' END,
                            error = 'reaped: no heartbeat', {_UNLOCK}
                        WHERE id IN (
                            SELECT id FROM core.jobs
                            WHERE status = 'running'
                              AND heartbeat_at < now() - %(older_than)s
                            FOR UPDATE SKIP LOCKED)
                        RETURNING *""",
                    {"older_than": older_than},
                ).fetchall()
            for job in jobs:
                self._notify(job)
        return jobs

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
