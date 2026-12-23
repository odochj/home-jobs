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
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from home_jobs.config import AiWorkerSettings
from home_jobs.worker import (
    AiWorker,
    ModelCall,
    Stop,
    Unavailable,
    list_models,
    main,
)

SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
}
MODELS = {"model_small": "s:1", "model_large": "l:1", "model_vision": "v:1"}
GOOD, BAD = (200, '{"n": 1}'), (200, '{"n": "secret"}')
DROP = (0, "")  # close the connection without replying
# Bytes are sent as the whole body.
SERVER_ERROR = (500, b'{"error": {"message": "x"}}')
HTML = (200, b"<html>not an API</html>")


def listing(*ids):
    return 200, json.dumps({"data": [{"id": model_id} for model_id in ids]}).encode()


class FakeModel(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.replies = []  # (status, content); GOOD when used up
        self.by_model = {}  # model: replies for it alone
        self.requests = []
        self.gets = []
        self.listing = listing("s:1", "l:1", "v:1")
        self.aborted = threading.Event()  # a client hung up while we held it
        self.release = threading.Event()
        self.release.set()

    def asked(self):
        return [request["model"] for request in self.requests]

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.gets.append(self.path)
        status, body = self.server.listing
        self.send_response(status)
        self.end_headers()
        self.wfile.write(body)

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
        body = content
        if not isinstance(content, bytes):
            reply = {"choices": [{"message": {"content": content}}]}
            body = json.dumps(reply).encode()
        self.send_response(status)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def model():
    server = FakeModel()
    # A short poll makes shutdown, after every test, quick.
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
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
    worker.outage_pause, worker.max_outage_pause = 0.05, 0.2
    worker.poll_every = 0.05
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
    assert (len(model.requests), model.gets) == (1, ["/v1/models"])  # no $ref fetch


@pytest.mark.parametrize(
    "reply",
    [
        (302, ""),
        (401, ""),
        (413, ""),
        (503, ""),
        (400, b"<html>"),
        (500, b"<html>"),
        (500, b'{"detail": "x"}'),
        (500, b'["error"]'),
        (400, b'"error"'),
        (422, b"<html>"),
        HTML,
    ],
)
def test_unavailable_server_releases_then_recovers(client, worker, model, reply):
    model.replies = [reply] * 4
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


@pytest.mark.parametrize("status", [400, 413, 422, 500])
def test_server_error_uses_an_attempt(client, worker, model, status):
    model.replies = [(status, SERVER_ERROR[1])]
    job = add(client)
    worker.run()
    queued = client.get(job.id)
    assert (queued.status, queued.attempts) == ("queued", 1)


def closed_url():
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{unused.getsockname()[1]}/v1"


def untouched(client, job):
    job = client.get(job.id)
    return (job.status, job.attempts, job.locked_by) == ("queued", 0, None)


def test_endpoint_down_claims_nothing(client, worker):
    worker.base_url = closed_url()
    job = add(client)
    with pytest.raises(Stop, match="OPENAI_BASE_URL"):
        worker.run()
    assert untouched(client, job)


@pytest.mark.parametrize(
    "reply",
    [
        HTML,
        (404, b""),
        (500, listing("s:1", "l:1", "v:1")[1]),  # a model list, but not a 200
        (302, b""),
        (200, b'{"data": "x"}'),
        (200, b'{"data": [{"id": 1}]}'),
        (200, b'{"models": []}'),
        listing("other:1"),
        listing(),
    ],
)
def test_probe_stops_before_claiming(client, worker, model, reply):
    model.listing = reply
    job = add(client)
    with pytest.raises(Stop, match="OPENAI_BASE_URL"):
        worker.run()
    assert untouched(client, job)
    assert not model.requests


def test_unlisted_model_is_skipped(client, worker, model, capsys):
    model.listing = listing("s:1", "l:1")
    skipped, good = add(client, "vision"), add(client)
    worker.run()
    assert client.get(good.id).status == "done"
    assert untouched(client, skipped)
    assert "MODEL_VISION" in capsys.readouterr().out


def test_untagged_name_matches_latest(client, worker, model):
    worker.models = {"small": "s"}
    model.listing = listing("s:latest")
    job = add(client)
    worker.run()
    assert client.get(job.id).status == "done"
    assert model.asked() == ["s"]


@pytest.mark.parametrize("reply", [HTML, (503, ""), DROP])
def test_five_unavailable_in_a_row_exit_non_zero(
    client, model, queue_url, monkeypatch, reply
):
    for name, value in MODELS.items():
        monkeypatch.setenv(name.upper(), value)
    monkeypatch.setenv("POSTGRES_URL", queue_url)
    monkeypatch.setenv("OPENAI_BASE_URL", model.url)
    monkeypatch.setattr(sys, "argv", ["ai-worker"])
    monkeypatch.setattr(AiWorker, "outage_pause", 0.01)
    monkeypatch.setattr(AiWorker, "max_outage_pause", 0.05)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    model.replies = [reply] * 20
    jobs = [add(client) for _ in range(5 if reply == DROP else 3)]
    with pytest.raises(SystemExit, match="5 times in a row"):
        main()
    assert len(model.requests) == 5
    assert all(untouched(client, job) for job in jobs)


def test_completion_resets_the_unavailable_count(client, worker, model):
    down, refused = (503, ""), (400, SERVER_ERROR[1])
    model.replies = [down] * 4 + [GOOD] + [down] * 4 + [refused] + [down] * 4
    worker.jobs.backoff = timedelta(0)
    jobs = [add(client), add(client)]
    worker.run()
    assert [client.get(job.id).status for job in jobs] == ["done", "done"]
    assert len(model.requests) == 15


def test_server_failing_everything_costs_five_attempts(client, worker, model):
    model.replies = [SERVER_ERROR] * 20
    jobs = [add(client) for _ in range(8)]
    with pytest.raises(Stop, match="5 times in a row"):
        worker.run()
    assert len(model.requests) == 5
    assert sum(client.get(job.id).attempts for job in jobs) == 5


def test_third_drop_can_be_the_one_that_stops(client, worker, model):
    model.replies = [(503, ""), (503, ""), DROP, DROP, DROP]
    job = add(client)
    with pytest.raises(Stop, match="5 times in a row"):
        worker.run()
    failed = client.get(job.id)
    assert (failed.status, failed.attempts, len(model.requests)) == ("queued", 1, 5)
    assert "dropped the connection" in failed.error


@pytest.mark.parametrize(
    "classes", [["small"], ["small", "large", "vision"]], ids=["one", "every"]
)
def test_404_for_every_chat_exits_non_zero(client, worker, model, classes):
    model.replies = [(404, "")] * 9
    jobs = [add(client, model_class) for model_class in classes]
    with pytest.raises(Stop, match="404"):
        worker.run()
    assert all(untouched(client, job) for job in jobs)


def test_404_does_not_count_as_unavailable(client, worker, model):
    model.by_model = {"v:1": [(404, "")], "l:1": [(404, "")]}
    model.replies = [(503, "")] * 4
    add(client, "vision")
    add(client, "large")
    job = add(client)
    worker.run()
    assert client.get(job.id).status == "done"


@pytest.mark.parametrize("url, expected", [("http://h/v1", 80), ("https://h/v1", 443)])
def test_default_port(monkeypatch, url, expected):
    ports = []

    def connect(address, *args, **kwargs):
        ports.append(address[1])
        raise OSError("no network in tests")

    monkeypatch.setattr(socket, "create_connection", connect)
    with pytest.raises(Unavailable):
        ModelCall(url, 1).chat({})
    with pytest.raises(Stop):
        list_models(url)
    assert ports == [expected, expected]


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


@pytest.mark.parametrize(
    "url",
    ["127.0.0.1:11434/v1", "localhost:11434", "ftp://h/v1", "http:///v1",
     "http://h:abc/v1", "http://h:99999", "http://[::1", "http://u:p@h/v1"],
)  # fmt: skip
def test_bad_base_url_is_refused(client, queue_url, url):
    settings = AiWorkerSettings(postgres_url=queue_url, openai_base_url=url, **MODELS)
    with pytest.raises(ValueError, match="OPENAI_BASE_URL"):
        AiWorker(client, settings)


def test_bad_base_url_is_one_line(queue_url):
    env = {name.upper(): value for name, value in MODELS.items()}
    process = start_cli(POSTGRES_URL=queue_url, OPENAI_BASE_URL="localhost", **env)
    _, errors = process.communicate(timeout=10)
    assert process.returncode == 1
    assert errors.startswith("OPENAI_BASE_URL")
    assert errors.count("\n") == 1


def test_https_is_never_sent_as_plain_http():
    received = []
    with socket.create_server(("127.0.0.1", 0)) as server:

        def accept():
            connection, _ = server.accept()
            with connection:
                received.append(connection.recv(4096))

        thread = threading.Thread(target=accept, daemon=True)
        thread.start()
        url = f"https://127.0.0.1:{server.getsockname()[1]}/v1"
        with pytest.raises(Unavailable):
            ModelCall(url, 5).chat({"messages": "private-text"})
        thread.join(5)
    assert received[0][0] == 0x16  # a TLS handshake
    assert b"private-text" not in received[0]


@pytest.mark.parametrize(
    "body", [(200, None), (200, ["a"])], ids=["null", "not-a-string"]
)
def test_reply_without_content_releases(client, worker, model, body):
    model.replies = [body]
    job = add(client)
    worker.run()
    done = client.get(job.id)
    assert (done.status, done.attempts, len(model.requests)) == ("done", 1, 2)


def test_two_urgent_unavailable_jobs_dont_hold_back_another(client, worker, model):
    model.by_model = {"v:1": [(503, "")] * 2, "l:1": [(503, "")] * 2}
    payload = {"messages": [{"role": "user", "content": "x"}], "json_schema": SCHEMA}
    for model_class in ("vision", "large"):
        client.enqueue(
            "a.ask",
            "llm",
            payload,
            dedupe_key=None,
            model_class=model_class,
            priority=10,
        )
    good = add(client)
    worker.run()
    assert model.asked()[:3] == ["v:1", "l:1", "s:1"]
    assert client.get(good.id).status == "done"


@pytest.mark.parametrize(
    "change, limit",
    [
        ("status = 'running', locked_by = 'other'", 1.8),  # taken: after the pause
        ("run_after = now() + interval '1 hour'", 3.5),  # once the delay passes
    ],
)
def test_deferred_job_expires(client, worker, model, change, limit):
    worker.outage_pause = 1  # pause 1 s, job deferred 2 s
    worker.max_outage_pause, worker.poll_every = 60, 0.5
    model.replies = [(503, "")]
    job = add(client)
    claims = []
    claim = worker.jobs.claim
    worker.jobs.claim = lambda *a, **kw: claims.append(1) or claim(*a, **kw)
    other = threading.Timer(
        0.3, client.conn.execute, (f"UPDATE core.jobs SET {change}",)
    )
    give_up = threading.Timer(6, worker.interrupt)  # so a failure can't hang
    other.start()
    give_up.start()
    started = time.monotonic()
    worker.run()
    give_up.cancel()
    assert time.monotonic() - started < limit
    assert not worker.interrupts
    assert len(claims) <= 5  # polled every 0.5 s, not spinning
    assert client.get(job.id).attempts == 0


@pytest.mark.parametrize(
    "replies, attempts",
    [([DROP, DROP, (503, ""), DROP], 1), ([DROP, DROP, SERVER_ERROR, DROP], 2)],
    ids=["503", "500"],
)
def test_another_outcome_resets_the_drop_count(
    client, worker, model, replies, attempts
):
    worker.jobs.backoff = timedelta(0)
    model.replies = list(replies)
    job = add(client)
    worker.run()
    done = client.get(job.id)
    assert (done.status, len(model.requests)) == ("done", len(replies) + 1)
    assert done.attempts == attempts


def test_success_resets_the_pause(client, worker, model, capsys):
    model.replies = [(503, ""), GOOD, (503, "")]
    add(client)
    add(client)
    worker.run()
    out = capsys.readouterr().out.splitlines()
    assert [line for line in out if "pausing" in line] == ["pausing 0.05 s"] * 2
