"""A throwaway database per session. No .env or developer setting is ever used."""

import os
import uuid

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from home_jobs import JobClient, apply_schema
from home_jobs.config import AiWorkerSettings, Settings, WorkerSettings

for name in list(os.environ):
    if name.startswith(("WORKER_", "MODEL_")) or name in (
        "POSTGRES_URL",
        "OPENAI_BASE_URL",
    ):
        del os.environ[name]
for settings in (AiWorkerSettings, Settings, WorkerSettings):
    settings.model_config["env_file"] = None

ADMIN_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://localhost:5432/postgres")


@pytest.fixture(scope="session")
def database_url():
    name = f"home_jobs_test_{uuid.uuid4().hex[:12]}"
    database = sql.Identifier(name)
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(database))
    try:
        yield make_conninfo(ADMIN_URL, dbname=name)
    finally:
        with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(database))


@pytest.fixture
def queue_url(database_url):
    """The session database with empty queue tables."""
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS core CASCADE")
        apply_schema(conn)
    return database_url


@pytest.fixture
def make_client(queue_url):
    clients = []

    def make(worker_id="producer", **options):
        clients.append(JobClient.connect(queue_url, worker_id, **options))
        # A claim that waits on a lock instead of skipping it fails, not hangs.
        clients[-1].conn.execute("SET lock_timeout = '2s'")
        return clients[-1]

    yield make
    for client in clients:
        client.close()


@pytest.fixture
def client(make_client):
    return make_client()
