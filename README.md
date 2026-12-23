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
- **Known limit:** `requeue` sets `attempts` back to 0. A run that was reaped to
  `dead`, then requeued and re-claimed under the same `WORKER_ID` while the old run
  is still alive, could complete the new claim. There is no claim-token column.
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

The migration issues none. Every role needs `USAGE` on schema `core`.

| Calls | On `core.jobs` | On `core.schedules` |
|---|---|---|
| `enqueue`, `get`, `wait` | `SELECT`, `INSERT` (`ON CONFLICT ... RETURNING` needs both) | |
| `claim`, `heartbeat`, `complete`, `fail`, `release` | `SELECT`, `UPDATE` | |
| `requeue`, `reap` | `SELECT`, `UPDATE` | |
| Schedule ticker | `SELECT`, `INSERT` | `SELECT`, `UPDATE` |
| Registering a schedule | | `INSERT` |

| Role | Does | `core.jobs` | `core.schedules` |
|---|---|---|---|
| `ingestor` (API, its NAS `cpu`/`ocr` workers) | enqueue, ticker, reaper, work | `SELECT`, `INSERT`, `UPDATE` | `SELECT`, `INSERT`, `UPDATE` |
| `home_api`, `librarian` | enqueue, read, requeue, work their own kinds | `SELECT`, `INSERT`, `UPDATE` | none (`INSERT` if it registers one) |
| `transformer` (and its transform worker) | enqueue `finance.categorise`, read, work | `SELECT`, `INSERT`, `UPDATE` | none |
| `ai_worker` | work `llm` jobs | `SELECT`, `UPDATE` | none |

An app that only enqueues and reads its jobs needs no `UPDATE`; it does as soon as it
requeues or runs a worker. For `ai_worker`, `UPDATE` can be narrowed to the columns
the worker writes: `status, attempts, locked_by, heartbeat_at, run_after, result,
error`. It then can't rewrite a job's kind or payload.

**Grants can't restrict a role to its own kinds.** Any role with `UPDATE` can change
any job, and any role with `SELECT` can read every payload and result. Row-level
security could limit this, but it isn't recommended here: all roles run our own code
for one household, kinds don't map cleanly to roles by prefix (`pantry.*` is consumed
by `home_api`, `finance.*` is enqueued by `transformer`), and every new kind would
need a policy change. Revisit if a role is ever held by code we don't control.

## ai-worker

A generic worker for `llm` jobs against a local OpenAI-compatible server (Ollama or
LM Studio). It holds no app code: the request comes from the job's payload.

```sh
uv run ai-worker   # settings from the environment or .env, see .env.example
```

`OPENAI_BASE_URL` must be an `http` or `https` URL; anything else stops it at once.

It prints the queued `llm` jobs per kind, then asks the server for `GET /models`.
Unless that returns a model list, it exits non-zero before claiming anything. A
`MODEL_*` value counts as listed if an id equals it, with or without `:latest`; an
unlisted class is skipped with a warning, and if none is listed the worker exits
non-zero. Otherwise it works until no job is due, and exits.

- **Result:** `{"output": ..., "model": "<tag>", "duration_ms": ...}`.
- **Output that doesn't match `json_schema`:** asked once more, then `failed`. So is a
  payload it can't use (no messages, a bad schema, images on a non-vision job).
- **Server unavailable** (refused or dropped connection; any status other than 200
  apart from those below, redirects included; a 400, 413, 422 or 500 whose body
  isn't a JSON object with an `error` key; a 200 without a string
  `message.content`): the job is released without using an attempt, isn't due for a
  while, and goes behind other jobs until one completes. The worker also pauses,
  5 s doubling to 60 s. After 5 of these in a row it exits non-zero.
- **404** (model removed, or a wrong `OPENAI_BASE_URL`): the job is released, the
  worker names the `MODEL_*` variable and takes no more of that class in this run.
  It doesn't count towards the 5. If a run gets a 404 and nothing succeeds, or every
  class is skipped, it exits non-zero.
- **Uses an attempt** (`fail`, with the usual backoff and limit): a 400, 413, 422 or
  500 with an `error` body, no reply within 10 minutes, or 3 dropped connections in
  a row on one job by a server that accepts them. A 500 also counts towards the 5,
  and doesn't reset the count, so a server that fails everything costs at most 5
  attempts in a run.
- **Ctrl-C:** the current job is finished if it is expected to need under 30 s more,
  and never waited for longer than that; otherwise it is released. The estimate is
  the median `duration_ms` of the last 20 `done` jobs of the same kind and model
  class, less the time already spent. With no history it is released. A second
  Ctrl-C, or SIGTERM, releases at once.
