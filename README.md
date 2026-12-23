# home-jobs

The shared job queue for the home apps: one Postgres table, `core.jobs`, plus
`core.schedules`. librarian, data-ingestor and home-api depend on it.

## Set up, test, run

Needs uv and a local Postgres 17. The tests create a throwaway database and drop it
afterwards, using `TEST_DATABASE_URL` (default `postgresql://localhost:5432/postgres`,
as a role that may create databases and roles).

```sh
./tasks init                      # uv sync and install the git hook
uv run pytest -q
uv run pre-commit run --all-files
cp .env.example .env              # set POSTGRES_URL
./tasks migrate                   # create whatever is missing in that database
```

As a dependency, for now by path:

```toml
[project]
dependencies = ["home-jobs"]

[tool.uv.sources]
home-jobs = { path = "../home-jobs", editable = true }
```

## Use

```python
from home_jobs import JobClient

with JobClient.connect(url, worker_id="worker-1") as jobs:
    job = jobs.enqueue("example.kind", "cpu", {"batch_id": 1}, dedupe_key="...")

    claimed = jobs.claim(["example.kind"], ["cpu"])
    jobs.heartbeat(claimed.id)  # every 30 s while working
    jobs.complete(claimed.id, {"ok": True})

    finished = jobs.wait(job.id, timeout=60)  # or TimeoutError
```

## Rules

- **Kinds:** no `recipe.*` kind, enforced by a check constraint.
- **Priority:** lower runs first. The default is 100.
- **Dedupe:** `enqueue` with a known `dedupe_key` returns that job, even if it is
  `failed` or `dead`; it isn't queued again.
- **Statuses:** `fail` re-queues with backoff (30 s, doubling, at most 1 h) and ends
  in `dead` after `max_attempts`. `fail(..., permanent=True)` ends in `failed`.
- **Ownership:** `heartbeat`, `complete`, `fail` and `release` work only for the
  `worker_id` holding the job, so each worker process needs its own.
- **Results:** `complete` also sends `NOTIFY core_jobs_done` with the job id.
- **Transactions:** `enqueue` can join the caller's transaction. `claim` and `wait`
  refuse to run inside one.
- **Migration:** it only creates what is missing; it never alters an existing table.
