import uuid

import psycopg
import pytest
from psycopg import sql

from home_jobs import apply_schema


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
