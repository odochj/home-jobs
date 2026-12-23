"""Apply the DDL in schema.sql."""

from importlib.resources import files

import psycopg


def apply_schema(conn: psycopg.Connection) -> None:
    """Create whatever is missing. Run it as the role that should own the tables."""
    with conn.transaction():
        conn.execute(files("home_jobs").joinpath("schema.sql").read_text())
