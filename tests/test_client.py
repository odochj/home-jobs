import threading
from datetime import timedelta

import psycopg
import pytest

from home_jobs import JobClient, dedupe_key


def add(client, kind="a.one", key=None, **options):
    return client.enqueue(kind, "cpu", {"n": 1}, dedupe_key=key, **options)


def test_workers_only_take_their_own_kinds(client, make_client):
    for _ in range(20):
        add(client, "a.one")
        add(client, "b.two")
    taken = {"a.one": [], "b.two": []}

    def drain(worker, kind):
        while job := worker.claim([kind], ["cpu"]):
            taken[kind].append(job)
            worker.complete(job, {})

    threads = [threading.Thread(target=drain, args=(make_client(k), k)) for k in taken]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    for kind, jobs in taken.items():
        assert len(jobs) == 20
        assert {(job.kind, job.locked_by) for job in jobs} == {(kind, kind)}


def test_claim_skips_a_locked_row(client, queue_url):
    first, second = add(client), add(client)
    with psycopg.connect(queue_url) as other:
        other.execute("SELECT 1 FROM core.jobs WHERE id = %s FOR UPDATE", (first.id,))
        assert client.claim(None, ["cpu"]).id == second.id


def test_claim_filters_and_order(client):
    client.enqueue("x.llm", "llm", {}, dedupe_key=None, model_class="large")
    first = add(client)
    add(client, run_after=first.run_after + timedelta(hours=1))  # not due
    urgent = add(client, priority=10)
    assert client.claim([], ["cpu"]) is None
    assert client.claim(None, ["llm"], ["small"]) is None
    assert client.claim(None, ["llm"], ["small", "large"]).kind == "x.llm"
    assert [client.claim(None, ["cpu"]).id for _ in range(2)] == [urgent.id, first.id]
    assert client.claim(None, ["cpu"]) is None


def test_dedupe_returns_the_existing_job(client):
    first = add(client, key="same")
    again = client.enqueue("a.other", "cpu", {"n": 2}, dedupe_key="same")
    assert again == first
    assert add(client).id != add(client).id  # no key, no dedupe


def test_enqueue_follows_the_callers_transaction(client):
    with pytest.raises(ZeroDivisionError), client.conn.transaction():
        job = add(client)
        1 / 0
    assert client.get(job.id) is None


def test_fail_backs_off_then_dies(make_client):
    worker = make_client("w", backoff=timedelta(minutes=1))
    job_id = add(worker, max_attempts=3).id
    for attempt, minutes in ((1, 1), (2, 2)):
        claimed = worker.claim(None, ["cpu"])
        assert claimed.attempts == attempt
        job = worker.fail(claimed, "boom")
        assert (job.status, job.locked_by, job.error) == ("queued", None, "boom")
        delay = worker.conn.execute(
            "SELECT run_after - now() FROM core.jobs WHERE id = %s", (job_id,)
        ).fetchone()[0]
        assert (
            timedelta(minutes=minutes, seconds=-5) < delay <= timedelta(minutes=minutes)
        )
        assert worker.claim(None, ["cpu"]) is None
        worker.conn.execute("UPDATE core.jobs SET run_after = now()")
    assert worker.fail(worker.claim(None, ["cpu"]), "boom").status == "dead"
    assert worker.claim(None, ["cpu"]) is None


def test_permanent_failure_is_not_retried(client):
    add(client)
    job = client.claim(None, ["cpu"])
    assert client.fail(job, "bad schema", permanent=True).status == "failed"


def test_release_requeues_without_using_an_attempt(client):
    job_id = add(client).id
    claimed = client.claim(None, ["cpu"])
    assert client.heartbeat(claimed)
    assert client.release(claimed)
    job = client.get(job_id)
    assert (job.status, job.attempts, job.locked_by, job.heartbeat_at) == (
        "queued",
        0,
        None,
        None,
    )


def test_only_the_holder_can_change_a_job(client, make_client):
    other = make_client("other")
    job_id = add(client).id
    claimed = client.claim(None, ["cpu"])
    assert not other.heartbeat(claimed)
    assert not other.complete(claimed, {})
    assert not other.release(claimed)
    assert other.fail(claimed, "x") is None
    assert client.get(job_id).status == "running"


def test_wait_returns_the_finished_job(client, make_client):
    worker = make_client("w")
    job_id = add(client).id
    claimed = worker.claim(None, ["cpu"])
    timer = threading.Timer(0.2, worker.complete, (claimed, {"ok": True}))
    timer.start()
    job = client.wait(job_id, timeout=5, poll=0.05)
    timer.join()
    assert (job.status, job.result) == ("done", {"ok": True})


def test_wait_times_out(client):
    job_id = add(client).id
    with pytest.raises(TimeoutError, match="still queued"):
        client.wait(job_id, timeout=0.1, poll=0.05)
    with pytest.raises(LookupError):
        client.wait(job_id + 1, timeout=0.1)
    with client.conn.transaction(), pytest.raises(RuntimeError):
        client.wait(job_id, timeout=0.1)


@pytest.mark.parametrize(
    "result",
    [{"a": "x\x00"}, {"x\x00": 1}, ["\ud800"], float("nan"), {"a": object()}],
)
def test_unstorable_result_is_refused_and_can_be_failed(client, result):
    add(client)
    job = client.claim(None, ["cpu"])
    with pytest.raises((ValueError, TypeError)):
        client.complete(job, result)
    assert client.get(job.id).status == "running"
    assert client.fail(job, "bad \x00output \ud800").error == "bad output ?"


def test_literal_backslash_u0000_text_is_kept(client):
    add(client)
    job = client.claim(None, ["cpu"])
    assert client.complete(job, "\\u0000")
    assert client.get(job.id).result == "\\u0000"


def test_claim_refuses_bare_strings(client):
    with pytest.raises(TypeError):
        client.claim("a.one", ["cpu"])
    with pytest.raises(TypeError):
        client.claim(None, "cpu")


def test_worker_id_comes_from_the_environment(client, monkeypatch):
    monkeypatch.setenv("WORKER_ID", "from-env")
    assert JobClient(client.conn).worker_id == "from-env"
    assert JobClient(client.conn, "given").worker_id == "given"
    monkeypatch.setenv("WORKER_ID", "")
    assert JobClient(client.conn).worker_id != ""


def test_dedupe_key_depends_on_every_part():
    base = ("a.one", "abc", "a.one/1", "small")
    keys = {dedupe_key(*base)}
    for i in range(4):
        keys.add(dedupe_key(*base[:i], "other", *base[i + 1 :]))
    keys.add(dedupe_key(*base[:3]))
    assert len(keys) == 6
    # Pinned: changing the encoding would re-run every cached job.
    assert dedupe_key(*base) == (
        "30c24e616465321e82cc3f38bb5bb5a8a17d2f05a1fce1b2b306754bb32ff539"
    )
