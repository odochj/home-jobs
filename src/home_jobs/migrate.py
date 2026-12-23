"""`python -m home_jobs.migrate` applies the DDL to POSTGRES_URL."""

import psycopg

from home_jobs.config import Settings
from home_jobs.schema import apply_schema

if __name__ == "__main__":
    with psycopg.connect(Settings().postgres_url, autocommit=True) as connection:
        apply_schema(connection)
