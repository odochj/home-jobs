"""ai-worker against a scripted OpenAI-compatible server on 127.0.0.1."""

import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from home_jobs.config import AiWorkerSettings
from home_jobs.worker import AiWorker

SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
}
MODELS = {"model_small": "s:1", "model_large": "l:1", "model_vision": "v:1"}
GOOD, BAD = (200, '{"n": 1}'), (200, '{"n": "secret"}')
DROP = (0, "")  # close the connection without replying


class FakeModel(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.replies = []  # (status, content); GOOD when used up
        self.by_model = {}  # model: replies for it alone
        self.requests = []
        self.aborted = threading.Event()  # a client hung up while we held it
        self.release = threading.Event()
        self.release.set()

    def asked(self):
        return [request["model"] for request in self.requests]

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length))
        self.server.requests.append(request)
        while not self.server.release.wait(0.02):
            if select.select([self.connection], [], [], 0)[0]:
                if not self.connection.recv(1, socket.MSG_PEEK):
                    self.server.aborted.set()
                    return
        replies = self.server.by_model.get(request["model"], self.server.replies)
        status, content = replies.pop(0) if replies else GOOD
        if (status, content) == DROP:
            self.close_connection = True
            return
        body = {"choices": [{"message": {"content": content}}]}
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def model():
    server = FakeModel()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.release.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def worker(make_client, model, queue_url):
    settings = AiWorkerSettings(
        postgres_url=queue_url, openai_base_url=model.url, **MODELS
    )
    worker = AiWorker(make_client("ai"), settings)
    worker.outage_pause = 0.05
    return worker


def add(client, model_class="small", **payload):
    payload = {
        "messages": [{"role": "user", "content": "text"}],
        "json_schema": SCHEMA,
        **payload,
    }
    return client.enqueue(
        "a.ask", "llm", payload, dedupe_key=None, model_class=model_class
    )


def test_success(client, worker, model, capsys):
    job = add(client, options={"temperature": 0, "model": "not-this"})
    worker.run()
    done = client.get(job.id)
    assert (done.status, done.result["output"], done.result["model"]) == (
        "done",
        {"n": 1},
        "s:1",
    )
    assert done.result["duration_ms"] >= 0
    (request,) = model.requests
    assert (request["model"], request["temperature"]) == ("s:1", 0)
    assert request["response_format"]["json_schema"]["schema"] == SCHEMA
    assert "queued a.ask: 1" in capsys.readouterr().out


def test_model_per_class_and_images(client, worker, model):
    add(client, "small")
    add(client, "large")
    add(client, "vision", images=["QUJD"])
    wrong = add(client, "small", images=["QUJD"])
    worker.run()
    assert [request["model"] for request in model.requests] == ["s:1", "l:1", "v:1"]
    parts = model.requests[2]["messages"][0]["content"]
    assert parts[1]["image_url"]["url"] == "data:image/jpeg;base64,QUJD"
    assert client.get(wrong.id).status == "failed"


def test_unlisted_class_is_left_alone(client, worker):
    del worker.models["large"]
    job = add(client, "large")
    worker.run()
    assert client.get(job.id).status == "queued"


def test_schema_failure_is_retried_once(client, worker, model):
    model.replies = [BAD]
    job = add(client)
    worker.run()
    assert (client.get(job.id).status, len(model.requests)) == ("done", 2)


@pytest.mark.parametrize("reply", [BAD, (200, "not json"), (200, '{"n": 1')])
def test_second_schema_failure_fails_the_job(client, worker, model, capsys, reply):
    model.replies = [reply, reply]
    job = add(client)
    worker.run()
    failed = client.get(job.id)
    assert (failed.status, len(model.requests)) == ("failed", 2)
    assert "secret" not in failed.error + capsys.readouterr().out


def test_output_that_cant_be_stored_fails_the_job(client, worker, model):
    model.replies = [(200, '{"n": 1, "s": "\\u0000"}')]
    job = add(client)
    worker.run()
    assert client.get(job.id).status == "failed"


def test_remote_ref_is_not_fetched(client, worker, model):
    job = add(client, json_schema={"$ref": f"{model.url}/schema"})
    worker.run()
    assert client.get(job.id).status == "failed"
    assert len(model.requests) == 1  # only the completion, never the $ref


@pytest.mark.parametrize("status", [401, 503])
def test_unavailable_server_releases_then_recovers(client, worker, model, status):
    model.replies = [(status, "")] * 4
    job = add(client)
    worker.run()
    done = client.get(job.id)
    assert (done.status, done.attempts, len(model.requests)) == ("done", 1, 5)


def test_missing_model_does_not_block_others(client, worker, model, capsys):
    model.by_model["v:1"] = [(404, "")] * 9
    bad = [add(client, "vision"), add(client, "vision")]
    good = add(client)
    worker.run()
    assert client.get(good.id).status == "done"
    assert model.asked() == ["v:1", "s:1"]
    for job in bad:
        assert (client.get(job.id).status, client.get(job.id).attempts) == ("queued", 0)
    assert capsys.readouterr().out.count("MODEL_VISION") == 1


def test_unavailable_job_goes_behind_others(client, worker, model):
    model.by_model["v:1"] = [(503, ""), (503, "")]
    bad = client.enqueue(
        "a.ask",
        "llm",
        {"messages": [{"role": "user", "content": "x"}], "json_schema": SCHEMA},
        dedupe_key=None,
        model_class="vision",
        priority=10,  # more urgent, and still not allowed to starve the other
    )
    good = add(client)
    worker.run()
    assert model.asked() == ["v:1", "s:1", "v:1", "v:1"]
    assert client.get(good.id).status == "done"
    assert (client.get(bad.id).status, client.get(bad.id).attempts) == ("done", 1)


def test_repeated_drops_use_an_attempt(client, worker, model):
    model.by_model["v:1"] = [DROP] * 9
    bad = add(client, "vision")
    good = add(client)
    worker.run()
    assert model.asked() == ["v:1", "s:1", "v:1", "v:1"]
    assert client.get(good.id).status == "done"
    failed = client.get(bad.id)
    assert (failed.status, failed.attempts) == ("queued", 1)
    assert "dropped the connection 3 times" in failed.error


def test_slow_reply_fails_the_job(client, worker, model):
    worker.request_timeout = 0.3
    model.release.clear()
    job = add(client)
    worker.run()
    failed = client.get(job.id)
    assert (failed.status, failed.attempts) == ("queued", 1)
    assert "timed out" in failed.error


def test_model_chosen_keys_stay_out_of_errors(client, worker, model, capsys):
    model.replies = [(200, '{"secret": "x"}')] * 2
    job = add(
        client,
        json_schema={"type": "object", "additionalProperties": {"type": "integer"}},
    )
    worker.run()
    assert client.get(job.id).status == "failed"
    assert "secret" not in client.get(job.id).error + capsys.readouterr().out


@pytest.mark.parametrize(
    "signals, grace",
    [
        ([signal.SIGINT], 0.3),  # expected to be quick, but the cap runs out
        ([signal.SIGINT, signal.SIGINT], 30),
        ([signal.SIGTERM], 30),
    ],
)
def test_running_job_is_released(client, worker, model, signals, grace):
    add(client)
    worker.run()  # history: this kind is quick
    worker.grace = grace
    model.release.clear()
    job = add(client)
    for n, signum in enumerate(signals):
        threading.Timer(0.2 * (n + 1), worker.interrupt, (signum,)).start()
    started = time.monotonic()
    worker.run()
    assert time.monotonic() - started < 3
    assert (client.get(job.id).status, client.get(job.id).attempts) == ("queued", 0)
    assert model.aborted.wait(2)


def test_server_error_uses_an_attempt(client, worker, model):
    model.replies = [(500, "")]
    job = add(client)
    worker.run()
    queued = client.get(job.id)
    assert (queued.status, queued.attempts) == ("queued", 1)


def test_endpoint_down_releases(client, worker):
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        worker.base_url = f"http://127.0.0.1:{unused.getsockname()[1]}/v1"
    job = add(client)
    threading.Timer(0.5, worker.interrupt).start()
    worker.run()
    released = client.get(job.id)
    assert (released.status, released.attempts) == ("queued", 0)


def test_interrupt_finishes_a_short_job(client, worker, model):
    add(client)
    worker.run()  # history: this kind is quick
    model.release.clear()
    job = add(client)
    threading.Timer(0.3, worker.interrupt).start()
    threading.Timer(0.8, model.release.set).start()
    worker.run()
    assert client.get(job.id).status == "done"


def test_heartbeat_and_lost_job(client, worker, model):
    worker.heartbeat_every = 0.1
    model.release.clear()
    job = add(client)
    seen = []

    def take_away():
        read = "SELECT heartbeat_at > now() - interval '1 s' FROM core.jobs"
        seen.append(client.conn.execute(read).fetchone()[0])
        client.conn.execute("UPDATE core.jobs SET locked_by = 'other'")

    threading.Timer(0.5, take_away).start()
    worker.run()
    assert seen == [True]
    assert model.aborted.wait(2)  # the request was cut, not left running
    assert client.get(job.id).locked_by == "other"


def start_cli(*args, **env):
    return subprocess.Popen(
        [sys.executable, "-c", "from home_jobs.worker import main; main()", *args],
        env=os.environ | env,
        cwd="/",  # no .env
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def start_working(model, queue_url):
    """The real CLI, once it is waiting on the model."""
    env = {name.upper(): value for name, value in MODELS.items()}
    process = start_cli(POSTGRES_URL=queue_url, OPENAI_BASE_URL=model.url, **env)
    deadline = time.monotonic() + 10
    while not model.requests and time.monotonic() < deadline:
        time.sleep(0.05)
    return process


def test_help_needs_no_settings():
    process = start_cli("--help")
    output, _ = process.communicate(timeout=10)
    assert process.returncode == 0
    assert "usage: ai-worker" in output


def test_lost_database_is_one_line(client, model, queue_url):
    model.release.clear()
    add(client)
    process = start_working(model, queue_url)
    try:
        client.conn.execute(
            """SELECT pg_terminate_backend(pid) FROM pg_stat_activity
               WHERE datname = current_database() AND pid <> pg_backend_pid()"""
        )
        process.send_signal(signal.SIGINT)  # makes it touch the database
        _, errors = process.communicate(timeout=10)
    finally:
        process.kill()
    assert process.returncode == 1
    assert errors.startswith("database unreachable or connection lost")
    assert errors.count("\n") == 1


def test_sigint_releases_the_running_job(client, model, queue_url):
    model.release.clear()
    job = add(client)
    process = start_working(model, queue_url)
    try:
        assert model.requests
        process.send_signal(signal.SIGINT)
        output, _ = process.communicate(timeout=10)
    finally:
        process.kill()
    assert process.returncode == 0
    assert f"job {job.id} released" in output
    released = client.get(job.id)
    assert (released.status, released.attempts) == ("queued", 0)


def test_settings_are_checked(client, queue_url):
    for options in ({"worker_needs": "cpu,llm", **MODELS}, {"model_small": "s:1"}):
        with pytest.raises(ValueError):
            AiWorker(client, AiWorkerSettings(postgres_url=queue_url, **options))
