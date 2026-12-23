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
from home_jobs import JobClient, dedupe_key

with JobClient.connect(url, worker_id="worker-1") as jobs:
    key = dedupe_key("example.kind", input_sha256, "example.kind/1")
    job = jobs.enqueue("example.kind", "cpu", {"batch_id": 1}, dedupe_key=key)

    claimed = jobs.claim(["example.kind"], ["cpu"])
    jobs.heartbeat(claimed)  # every 30 s while working
    jobs.complete(claimed, {"ok": True})  # or jobs.fail(claimed, "why")

    finished = jobs.wait(job.id, timeout=60)  # or TimeoutError
```

## Rules

- **Kinds:** no `recipe.*` kind, enforced by a check constraint.
- **Priority:** lower runs first. The default is 100.
- **Dedupe:** build the key with `dedupe_key(kind, input_sha256, prompt_version,
  model_class)`. `enqueue` with a known key returns that job, whatever its status.
  A `done` job is a cache hit. To retry a `failed` or `dead` one, the owning app
  calls `requeue(id)`, at most once per run for each job. Never vary the key.
- **Statuses:** `fail` re-queues with backoff (30 s, doubling, at most 1 h) and ends
  in `dead` after `max_attempts`. `fail(..., permanent=True)` ends in `failed`.
- **Ownership:** `heartbeat`, `complete`, `fail` and `release` take the job that
  `claim` returned, and work only for that `worker_id` and attempt. Give each worker
  process its own `WORKER_ID` (default `<hostname>:<pid>`).
- **Bad output:** `complete` raises `ValueError` or `TypeError` for a result that
  `jsonb` can't hold (NUL characters included). Then `fail` the job.
- **Reaper:** `reap()` re-queues `running` jobs with no heartbeat for 10 minutes, or
  marks them `dead` if their attempts are used up.
- **Notifications:** a job that becomes `done`, `failed` or `dead` sends
  `NOTIFY core_jobs_done` with `{"id": 1, "status": "done"}`.
- **Transactions:** `enqueue` can join the caller's transaction. `claim` and `wait`
  refuse to run inside one.
- **Migration:** it only creates what is missing; it never alters an existing table.

## Grants

The migration issues none. Every role needs `USAGE` on schema `core`, plus these on
`core.jobs`:

| Role does | Calls | Grants |
|---|---|---|
| Produces | `enqueue`, `get`, `wait` | `SELECT`, `INSERT` |
| Works | `claim`, `heartbeat`, `complete`, `fail`, `release` | `SELECT`, `UPDATE` |
| Retries its jobs | `requeue` | `SELECT`, `UPDATE` |
| Reaps | `reap` | `SELECT`, `UPDATE` |

`enqueue` needs `SELECT` as well as `INSERT` (`ON CONFLICT ... RETURNING`).
