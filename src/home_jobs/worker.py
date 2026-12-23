"""`ai-worker`: run `llm` jobs on an OpenAI-compatible server (apps SPEC 5.4.1).

No app code lives here. Payloads and model output are never printed.
"""

import argparse
import contextlib
import http.client
import json
import signal
import socket
import threading
import time
from datetime import timedelta
from urllib.parse import SplitResult, urlsplit

import jsonschema
import psycopg
import referencing

from home_jobs.client import Job, JobClient
from home_jobs.config import AiWorkerSettings

GRACE = 30.0  # seconds a job may still take after Ctrl-C
MAX_DROPS = 3  # dropped connections in a row before a job is failed
MAX_UNAVAILABLE = 5  # in a row, 404s apart, before the worker gives up


class Stop(Exception):
    """The worker can't go on: exit non-zero with this one line."""


class Unavailable(Exception):
    """The server can't be used now. The job is not at fault."""


class ModelMissing(Unavailable):
    """404: the model isn't there (or the base URL is wrong)."""


class Dropped(Unavailable):
    """The server took the connection, then closed it without a full reply."""


class JobError(Exception):
    def __init__(self, message: str, *, permanent: bool = False):
        super().__init__(message)
        self.permanent = permanent


class ServerError(JobError):
    """A 500 in the API's error shape. It uses the job's attempt, but it may just
    as well be the server, so it also counts towards MAX_UNAVAILABLE."""


def build_request(job: Job, model: str) -> tuple[dict, jsonschema.protocols.Validator]:
    """The chat completion body for a job, and the validator for its output."""
    try:
        payload = job.payload
        schema = payload["json_schema"]
        validator_class = jsonschema.validators.validator_for(schema)
        validator_class.check_schema(schema)
        messages = [dict(message) for message in payload["messages"]]
        images = payload.get("images") or []
        if images:
            if job.model_class != "vision":
                raise ValueError("images on a job that isn't vision")
            user = [m for m in messages if m["role"] == "user"][-1]
            content = user["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            user["content"] = content + [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image}"},
                }
                for image in images
            ]
        body = {
            **(payload.get("options") or {}),
            "model": model,
            "messages": messages,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema, "strict": True},
            },
        }
    except Exception as error:
        raise JobError(
            f"unusable payload: {type(error).__name__}", permanent=True
        ) from error
    # An empty registry: a $ref in a payload must never make us fetch a URL.
    return body, validator_class(schema, registry=referencing.Registry())


def _connection(url: SplitResult, timeout: float) -> http.client.HTTPConnection:
    """http.client ignores proxy settings and never follows a redirect."""
    if url.scheme == "https":
        return http.client.HTTPSConnection(
            url.hostname, url.port or 443, timeout=timeout
        )
    return http.client.HTTPConnection(url.hostname, url.port or 80, timeout=timeout)


def list_models(base_url: str, timeout: float = 10) -> set[str]:
    """The model ids from `GET {base}/models`: proof that this is such a server."""
    url = urlsplit(base_url)
    conn = _connection(url, timeout)
    failed = "OPENAI_BASE_URL: GET /models failed"
    try:
        conn.request("GET", f"{url.path.rstrip('/')}/models")
        response = conn.getresponse()
        status, raw = response.status, response.read()
    except (OSError, http.client.HTTPException) as error:
        raise Stop(f"{failed} ({type(error).__name__})") from error
    finally:
        conn.close()
    if status != 200:
        raise Stop(f"{failed} (HTTP {status})")
    try:
        ids = {model["id"] for model in json.loads(raw)["data"]}
        if not all(isinstance(model_id, str) for model_id in ids):
            raise TypeError("an id isn't a string")
    except (ValueError, LookupError, TypeError) as error:
        raise Stop(f"{failed} (the reply isn't a model list)") from error
    return ids


def _is_error_body(raw: bytes) -> bool:
    try:
        body = json.loads(raw)
    except ValueError:
        return False
    return isinstance(body, dict) and "error" in body


class ModelCall:
    """The requests for one job. `cancel`, from another thread, cuts the connection,
    which also tells the server to stop generating."""

    def __init__(self, base_url: str, timeout: float):
        self.url = urlsplit(base_url)
        self.timeout = timeout
        self.cancelled = False
        self.answered = False  # a completion or an API error has come back
        self.sock = None

    def cancel(self) -> None:
        self.cancelled = True
        if self.sock:
            with contextlib.suppress(OSError):
                self.sock.shutdown(socket.SHUT_RDWR)

    def chat(self, body: dict) -> str:
        conn = _connection(self.url, min(self.timeout, 10))
        try:
            try:
                conn.connect()
            except OSError as error:
                raise Unavailable(type(error).__name__) from error
            self.sock = conn.sock
            self.sock.settimeout(self.timeout)
            if self.cancelled:
                raise Unavailable("cancelled")
            path = f"{self.url.path.rstrip('/')}/chat/completions"
            headers = {"Content-Type": "application/json"}
            conn.request("POST", path, json.dumps(body).encode(), headers)
            response = conn.getresponse()
            status, raw = response.status, response.read()
        except TimeoutError as error:  # connected, but no reply in time
            raise JobError("the model server timed out") from error
        except (OSError, http.client.HTTPException) as error:
            raise Dropped(type(error).__name__) from error
        finally:
            conn.close()
        if status == 404:
            raise ModelMissing("HTTP 404")
        # Only the API's own error shape blames the job; a proxy's page doesn't.
        if status in (400, 413, 422, 500) and _is_error_body(raw):
            message = f"HTTP {status} from the model server"
            if status == 500:
                raise ServerError(message)
            self.answered = True
            raise JobError(message)
        if status != 200:
            raise Unavailable(f"HTTP {status}")
        try:
            content = json.loads(raw)["choices"][0]["message"]["content"]
        except (ValueError, LookupError, TypeError):
            content = None
        if not isinstance(content, str):
            raise Unavailable("the reply isn't a chat completion")
        self.answered = True
        return content

    def infer(self, body: dict, validator):
        """The output, matching the schema. One retry, then a permanent error."""
        for _ in range(2):
            content = self.chat(body)
            try:
                output = json.loads(content)
                validator.validate(output)
                return output
            except ValueError:
                problem = "not JSON"
            except jsonschema.ValidationError as error:
                # The path in the schema: the path in the output, and the message,
                # can hold text the model chose.
                where = "/".join(map(str, error.absolute_schema_path))
                problem = f"failed {where}"
            except Exception as error:  # e.g. a $ref that can't be resolved
                raise JobError(
                    f"unusable schema: {type(error).__name__}", permanent=True
                ) from error
        raise JobError(f"output doesn't match the schema: {problem}", permanent=True)


def check_base_url(url: str) -> None:
    """Raise ValueError unless this is a usable http or https URL."""
    try:
        parts = urlsplit(url)
        usable = parts.scheme in ("http", "https") and bool(parts.hostname)
        _ = parts.port  # raises if it isn't a number in range
        usable = usable and "@" not in parts.netloc
    except ValueError:
        usable = False
    if not usable:
        raise ValueError(
            "OPENAI_BASE_URL must be http(s)://host[:port][/path], without a user"
        )


class AiWorker:
    heartbeat_every = 30.0
    request_timeout = 600.0
    outage_pause = 5.0
    max_outage_pause = 60.0
    grace = GRACE
    poll_every = 0.5  # while waiting for released jobs

    def __init__(self, jobs: JobClient, settings: AiWorkerSettings):
        needs = _split(settings.worker_needs)
        if needs != ["llm"]:
            raise ValueError("ai-worker only handles WORKER_NEEDS=llm")
        self.models = {}
        for model_class in _split(settings.worker_model_classes):
            model = getattr(settings, f"model_{model_class}", None)
            if not model:
                raise ValueError(f"set MODEL_{model_class.upper()}")
            self.models[model_class] = model
        check_base_url(settings.openai_base_url)
        self.jobs = jobs
        self.base_url = settings.openai_base_url
        self.interrupts = 0
        self.interrupted_at = 0.0
        self.pause = self.outage_pause
        self.deferred: dict[int, float] = {}  # released jobs to wait for
        self.avoid: set[int] = set()  # released since the server last completed one
        self.drops: dict[int, int] = {}  # job id: drops in a row
        self.missing: set[str] = set()  # model classes the server doesn't have
        self.unavailable = 0  # in a row
        self.answered = False  # a completion or a refusal of one job, this run
        self.not_found = False  # a chat answered 404, this run

    def interrupt(self, signum: int = signal.SIGINT, _frame=None) -> None:
        """Signal handler: only counts, the main loop does the rest. SIGTERM counts
        as two Ctrl-C: release at once."""
        self.interrupts += 2 if signum == signal.SIGTERM else 1
        self.interrupted_at = self.interrupted_at or time.monotonic()

    def queue_depth(self) -> dict[str, int]:
        rows = self.jobs.conn.execute(
            """SELECT kind, count(*) FROM core.jobs
               WHERE status = 'queued' AND needs = 'llm' GROUP BY kind ORDER BY kind"""
        ).fetchall()
        return dict(rows)

    def run(self) -> None:
        depth = self.queue_depth()
        for kind, count in depth.items():
            _say(f"queued {kind}: {count}")
        if not depth:
            _say("no llm jobs queued")
        self.pause = self.outage_pause
        self.deferred, self.drops, self.missing = {}, {}, set()
        self.avoid, self.unavailable = set(), 0
        self.answered = self.not_found = False
        self._probe()
        while not self.interrupts:
            classes = [name for name in self.models if name not in self.missing]
            before = time.monotonic()
            job = self.jobs.claim(None, ["llm"], classes, last=sorted(self.avoid))
            if job is None:
                self._expire_deferred(before)
                if not self.deferred:
                    break
                self._sleep(self.poll_every)
                continue
            self.deferred.pop(job.id, None)
            if self.process(job):
                continue
            _say(f"pausing {self.pause:g} s")
            self._sleep(self.pause)
            self.pause = min(self.pause * 2, self.max_outage_pause)
        _say(f"stopped; {sum(self.queue_depth().values())} llm jobs still queued")
        # Every model the run tried was missing: most likely a wrong address.
        all_missing = self.missing >= set(self.models)
        if self.not_found and (all_missing or not self.answered):
            raise Stop("OPENAI_BASE_URL: chat requests got 404 and none succeeded")

    def _probe(self) -> None:
        """Before any job is claimed: is this a model server, with our models?"""
        listed = list_models(self.base_url)
        for model_class, model in self.models.items():
            if model not in listed and f"{model}:latest" not in listed:
                self.missing.add(model_class)
                _say(
                    f"MODEL_{model_class.upper()}: '{model}' isn't listed by the "
                    f"server; {model_class} jobs stay queued"
                )
        if self.missing >= set(self.models):
            raise Stop("OPENAI_BASE_URL lists none of the MODEL_* models")

    def _sleep(self, seconds: float) -> None:
        until = time.monotonic() + seconds
        while not self.interrupts and (left := until - time.monotonic()) > 0:
            time.sleep(min(0.05, left))

    def _expire_deferred(self, claimed_at: float) -> None:
        """Stop waiting for a released job once its delay had passed at the last
        claim, or someone else has taken it."""
        if not self.deferred:
            return
        queued = self.jobs.conn.execute(
            "SELECT id FROM core.jobs WHERE id = ANY(%s) AND status = 'queued'",
            (list(self.deferred),),
        ).fetchall()
        self.deferred = {
            job_id: self.deferred[job_id]
            for (job_id,) in queued
            if self.deferred[job_id] > claimed_at
        }

    def process(self, job: Job) -> bool:
        """Run one claimed job. False means the server is in trouble: back off."""
        model = self.models[job.model_class]
        _say(f"job {job.id} {job.kind} on {model}")
        started = time.monotonic()
        try:
            body, validator = build_request(job, model)
            done, outcome = self._await(job, body, validator, started)
            if not done:
                return True
            if isinstance(outcome, BaseException):
                raise outcome
            duration_ms = round((time.monotonic() - started) * 1000)
            result = {"output": outcome, "model": model, "duration_ms": duration_ms}
            try:
                stored = self.jobs.complete(job, result)
            except ValueError as error:
                raise JobError("output can't be stored", permanent=True) from error
            _say(f"job {job.id} {'done' if stored else 'was lost to another run'}")
            self.pause = self.outage_pause
            self.avoid.clear()
        except Unavailable as error:
            return self._unavailable(job, error)
        except JobError as error:
            self.drops.pop(job.id, None)
            self._fail(job, error)
            if isinstance(error, ServerError):
                self.unavailable += 1
                self._give_up_if_due(error)
            return error.permanent
        except BaseException:
            # Best effort: the reaper covers a lost database connection.
            with contextlib.suppress(psycopg.Error):
                self.jobs.release(job)
            raise
        self.drops.pop(job.id, None)
        return True

    def _fail(self, job: Job, error: JobError) -> None:
        failed = self.jobs.fail(job, str(error), permanent=error.permanent)
        _say(f"job {job.id} {failed.status if failed else 'lost'}: {error}")

    def _unavailable(self, job: Job, error: Unavailable) -> bool:
        """Release with a delay, so that other jobs go first. False: pause too."""
        if not isinstance(error, ModelMissing):
            self.unavailable += 1
        if isinstance(error, Dropped):
            self.drops[job.id] = self.drops.get(job.id, 0) + 1
            if self.drops[job.id] >= MAX_DROPS:
                del self.drops[job.id]
                reason = f"the model server dropped the connection {MAX_DROPS} times"
                self._fail(job, JobError(reason))
                self._give_up_if_due(error)
                return False
        else:
            self.drops.pop(job.id, None)
        # Longer than the worker's own pause, so the next claim is another job.
        delay = 2 * self.pause
        self.jobs.release(job, timedelta(seconds=delay))
        self.avoid.add(job.id)
        if isinstance(error, ModelMissing):
            self.not_found = True
            self.missing.add(job.model_class)
            _say(
                f"MODEL_{job.model_class.upper()}: 404 for "
                f"'{self.models[job.model_class]}' (not pulled, or OPENAI_BASE_URL "
                f"is wrong); {job.model_class} jobs stay queued"
            )
            return True
        self.deferred[job.id] = time.monotonic() + delay
        _say(f"model server unavailable ({error}); job {job.id} released")
        self._give_up_if_due(error)
        return False

    def _give_up_if_due(self, error: Exception) -> None:
        if self.unavailable >= MAX_UNAVAILABLE:
            raise Stop(
                f"OPENAI_BASE_URL: model server unavailable {MAX_UNAVAILABLE} times "
                f"in a row (last: {error}); stopping"
            )

    def _await(self, job: Job, body: dict, validator, started: float):
        """Call the model on a thread, so this one can heartbeat and watch for
        Ctrl-C. Returns (False, None) if the job was given up."""
        model_call = ModelCall(self.base_url, self.request_timeout)
        outcome = []

        def call():
            try:
                outcome.append(model_call.infer(body, validator))
            except BaseException as error:
                outcome.append(error)

        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        beat = started
        finishing = False
        try:
            while thread.is_alive():
                thread.join(0.1)
                now = time.monotonic()
                if self.interrupts and thread.is_alive():
                    if not finishing and self.interrupts == 1:
                        finishing = self._nearly_done(job, now - started)
                        if finishing:
                            _say("finishing this job; Ctrl-C again to release it")
                    overdue = now - self.interrupted_at >= self.grace
                    if not finishing or overdue or self.interrupts > 1:
                        self.jobs.release(job)
                        _say(f"job {job.id} released")
                        return False, None
                if now - beat >= self.heartbeat_every:
                    beat = now
                    if not self.jobs.heartbeat(job):
                        _say(f"job {job.id} was lost; abandoning it")
                        return False, None
            if model_call.answered:
                self.unavailable = 0
                self.answered = True
            return True, outcome[0]
        finally:
            if thread.is_alive():  # given up: stop the request before the next job
                model_call.cancel()
                thread.join(5)

    def _nearly_done(self, job: Job, elapsed: float) -> bool:
        median_ms = self.jobs.conn.execute(
            """SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY ms) FROM (
                   SELECT (result->>'duration_ms')::float AS ms FROM core.jobs
                   WHERE status = 'done' AND kind = %s AND model_class = %s
                     AND jsonb_typeof(result->'duration_ms') = 'number'
                   ORDER BY id DESC LIMIT 20) AS recent""",
            (job.kind, job.model_class),
        ).fetchone()[0]
        return median_ms is not None and median_ms / 1000 - elapsed < self.grace


def _split(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _say(message: str) -> None:
    print(message, flush=True)


def main() -> None:
    argparse.ArgumentParser(
        prog="ai-worker",
        description="Run queued llm jobs on an OpenAI-compatible server, then exit.",
        epilog="Settings come from the environment or ./.env: POSTGRES_URL, "
        "WORKER_ID, WORKER_NEEDS, WORKER_MODEL_CLASSES, OPENAI_BASE_URL, "
        "MODEL_SMALL, MODEL_LARGE, MODEL_VISION. Ctrl-C finishes a nearly done job "
        "or releases it; twice, or SIGTERM, releases at once.",
    ).parse_args()
    settings = AiWorkerSettings()
    try:
        with JobClient.connect(settings.postgres_url, settings.worker_id) as jobs:
            try:
                worker = AiWorker(jobs, settings)
            except ValueError as error:
                raise SystemExit(str(error)) from None
            signal.signal(signal.SIGINT, worker.interrupt)
            signal.signal(signal.SIGTERM, worker.interrupt)
            try:
                worker.run()
            except Stop as stop:
                raise SystemExit(str(stop)) from None
    except (psycopg.OperationalError, psycopg.InterfaceError) as error:
        reason = type(error).__name__
        raise SystemExit(
            f"database unreachable or connection lost ({reason}); "
            "the reaper re-queues any job left running"
        ) from None
