import uuid
from datetime import timedelta

import psycopg
import pytest
from psycopg import sql

from home_jobs import JobClient, apply_schema


@pytest.mark.parametrize("kind", ["recipe.generate", "Recipe.generate", "recipe."])
def test_recipe_kinds_are_refused(client, kind):
    with pytest.raises(psycopg.errors.CheckViolation, match="no_recipe_kind"):
        client.enqueue(kind, "llm", {}, dedupe_key=None, model_class="small")
    with pytest.raises(psycopg.errors.CheckViolation, match="no_recipe_kind"):
        client.conn.execute(
            "INSERT INTO core.schedules (name, cron, kind, needs) VALUES ('n', '* * * * *', %s, 'cpu')",
            (kind,),
        )


@pytest.mark.parametrize(
    "needs, model_class", [("llm", None), ("cpu", "small"), ("gpu", None)]
)
def test_needs_and_model_class_must_agree(client, needs, model_class):
    with pytest.raises(psycopg.errors.CheckViolation):
        client.enqueue("a.b", needs, {}, dedupe_key=None, model_class=model_class)


def test_reapplying_keeps_rows(client):
    job = client.enqueue("a.b", "cpu", {}, dedupe_key="k")
    apply_schema(client.conn)
    assert client.get(job.id) == job


def test_no_database_create_needed_when_schema_exists(database_url):
    role = sql.Identifier(f"home_jobs_test_{uuid.uuid4().hex[:12]}")
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS core CASCADE")
        conn.execute(sql.SQL("CREATE ROLE {} NOLOGIN").format(role))
        try:
            conn.execute("CREATE SCHEMA core")
            conn.execute(
                sql.SQL("GRANT USAGE, CREATE ON SCHEMA core TO {}").format(role)
            )
            conn.execute(sql.SQL("SET ROLE {}").format(role))
            apply_schema(conn)  # creates the tables
            conn.execute("RESET ROLE")
            conn.execute(sql.SQL("REVOKE CREATE ON SCHEMA core FROM {}").format(role))
            conn.execute(sql.SQL("SET ROLE {}").format(role))
            apply_schema(conn)  # nothing to create, so no privilege needed
        finally:
            conn.execute("RESET ROLE")
            conn.execute(sql.SQL("DROP OWNED BY {} CASCADE").format(role))
            conn.execute(sql.SQL("DROP ROLE {}").format(role))


AI_WORKER_UPDATE = (
    "UPDATE (status, attempts, locked_by, heartbeat_at, run_after, result, error)"
)


def test_documented_grants_are_enough(queue_url):
    name = f"home_jobs_test_{uuid.uuid4().hex[:12]}"
    role = sql.Identifier(name)
    with JobClient.connect(queue_url, "w") as jobs:
        run = jobs.conn.execute

        def grant(privileges):
            run(
                sql.SQL("GRANT {} ON core.jobs TO {}").format(sql.SQL(privileges), role)
            )

        run(sql.SQL("CREATE ROLE {} NOLOGIN").format(role))
        try:
            run(sql.SQL("GRANT USAGE ON SCHEMA core TO {}").format(role))
            grant("INSERT")
            run(sql.SQL("SET ROLE {}").format(role))
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                jobs.enqueue("a.b", "cpu", {}, dedupe_key="k")
            run("RESET ROLE")
            grant("SELECT")  # producer: SELECT, INSERT
            run(sql.SQL("SET ROLE {}").format(role))
            job = jobs.enqueue("a.b", "cpu", {}, dedupe_key="k")
            assert jobs.enqueue("a.b", "cpu", {}, dedupe_key="k") == job
            other = jobs.enqueue("a.b", "cpu", {}, dedupe_key=None)
            run("RESET ROLE")
            run(sql.SQL("REVOKE INSERT ON core.jobs FROM {}").format(role))
            grant(AI_WORKER_UPDATE)  # ai_worker: SELECT and these columns
            run(sql.SQL("SET ROLE {}").format(role))
            claimed = jobs.claim(None, ["cpu"])
            assert jobs.heartbeat(claimed)
            assert jobs.release(claimed)
            assert jobs.complete(jobs.claim(None, ["cpu"]), {})
            claimed = jobs.claim(None, ["cpu"])
            assert claimed.id == other.id
            assert jobs.release(claimed, timedelta(0))
            assert jobs.fail(jobs.claim(None, ["cpu"]), "x", permanent=True)
            assert jobs.requeue(other.id) is not None  # these columns suffice
            claimed = jobs.claim(None, ["cpu"])
            run("RESET ROLE")
            grant("UPDATE")  # reaper and requeue
            run(sql.SQL("SET ROLE {}").format(role))
            assert jobs.reap(older_than=timedelta(0))
            assert jobs.fail(jobs.claim(None, ["cpu"]), "x", permanent=True)
            assert jobs.requeue(other.id)
            assert jobs.complete(jobs.claim(None, ["cpu"]), {})
        finally:
            run("RESET ROLE")
            run(sql.SQL("DROP OWNED BY {}").format(role))
            run(sql.SQL("DROP ROLE {}").format(role))
