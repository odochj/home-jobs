"""Races between connections, and recovery: reap and requeue."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest

WORKERS = 8


def add(client, key=None, **options):
    return client.enqueue("a.one", "cpu", {}, dedupe_key=key, **options)


def together(clients, action):
    """Run `action(client)` on every client at once; errors are re-raised."""
    barrier = threading.Barrier(len(clients))

    def run(client):
        barrier.wait(timeout=10)
        return action(client)

    with ThreadPoolExecutor(len(clients)) as pool:
        return list(pool.map(run, clients))


def silence(client, minutes=11):
    client.conn.execute(
        "UPDATE core.jobs SET heartbeat_at = now() - %s WHERE status = 'running'",
        (timedelta(minutes=minutes),),
    )


def test_concurrent_claims_are_unique(client, make_client):
    ids = [add(client).id for _ in range(200)]

    def drain(worker):
        jobs = []
        while job := worker.claim(["a.one"], ["cpu"]):
            jobs.append(job)
        return jobs

    taken = together([make_client(f"w{n}") for n in range(WORKERS)], drain)
    jobs = [job for jobs in taken for job in jobs]
    assert sorted(job.id for job in jobs) == ids
    assert {job.attempts for job in jobs} == {1}


def test_concurrent_enqueue_on_one_key(client, make_client):
    producers = [make_client(f"p{n}") for n in range(WORKERS)]
    for n in range(20):
        jobs = together(producers, lambda producer: add(producer, key=f"k{n}"))
        assert len({job.id for job in jobs}) == 1
    count = client.conn.execute("SELECT count(*) FROM core.jobs").fetchone()[0]
    assert count == 20


def test_reap_requeues_or_kills_only_silent_jobs(client):
    for attempts in (3, 1, 3):
        add(client, max_attempts=attempts)
    retry, last = client.claim(None, ["cpu"]), client.claim(None, ["cpu"])
    silence(client)
    alive = client.claim(None, ["cpu"])
    reaped = {job.id: job.status for job in client.reap()}
    assert reaped == {retry.id: "queued", last.id: "dead"}
    assert client.get(alive.id).status == "running"
    assert client.reap() == []
    assert client.reap(older_than=timedelta(0))[0].id == alive.id


def test_nine_minutes_of_silence_is_not_reaped(client):
    add(client)
    client.claim(None, ["cpu"])
    silence(client, minutes=9)
    assert client.reap() == []


def test_concurrent_reaps_take_each_job_once(client, make_client):
    for _ in range(50):
        add(client)
        client.claim(None, ["cpu"])
    silence(client)
    reaped = together([make_client(f"r{n}") for n in range(4)], lambda r: r.reap())
    assert sorted(job.id for jobs in reaped for job in jobs) == list(range(1, 51))


def test_stale_claim_cannot_touch_the_newer_one(client):
    job_id = add(client).id
    stale = client.claim(None, ["cpu"])
    silence(client)
    client.reap()
    fresh = client.claim(None, ["cpu"])  # same worker_id
    assert not client.heartbeat(stale)
    assert not client.complete(stale, {"old": True})
    assert not client.release(stale)
    assert client.fail(stale, "old") is None
    assert client.get(job_id).status == "running"
    assert client.complete(fresh, {"new": True})


def test_heartbeat_refuses_an_open_transaction(client):
    add(client)
    job = client.claim(None, ["cpu"])
    with client.conn.transaction(), pytest.raises(RuntimeError):
        client.heartbeat(job)


def test_requeue_resets_failed_and_dead_only(client):
    add(client, key="k", max_attempts=1)
    for permanent, status in ((True, "failed"), (False, "dead")):
        claimed = client.claim(None, ["cpu"])
        assert client.fail(claimed, "boom", permanent=permanent).status == status
        assert client.requeue(claimed.id).status == "queued"
        job = add(client, key="k")
        assert (job.id, job.attempts, job.error) == (claimed.id, 0, None)
    assert client.requeue(job.id) is None  # queued
    claimed = client.claim(None, ["cpu"])
    assert client.requeue(job.id) is None  # running
    client.complete(claimed, {})
    assert client.requeue(job.id) is None  # done stays a cache hit


def test_every_finish_notifies(client, make_client):
    listener = make_client("listener")
    listener.conn.execute("LISTEN core_jobs_done")
    for attempts in (3, 3, 1, 1, 3):
        add(client, max_attempts=attempts)
    claimed = [client.claim(None, ["cpu"]) for _ in range(5)]
    client.complete(claimed[0], {})
    client.fail(claimed[1], "bad", permanent=True)
    client.fail(claimed[2], "boom")
    client.fail(claimed[4], "boom")  # re-queued: no notification
    client.reap(older_than=timedelta(0))  # claimed[3] has no attempts left
    notes = listener.conn.notifies(timeout=5, stop_after=4)
    assert [json.loads(note.payload) for note in notes] == [
        {"id": job.id, "status": status}
        for job, status in zip(claimed, ("done", "failed", "dead", "dead"))
    ]
