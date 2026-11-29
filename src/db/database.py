"""Load the Chinook sample database into an in-memory SQLite database.

Source: https://github.com/lerocha/chinook-database
"""

import json
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.pool import StaticPool

# Pinned to a release so the data stays the same between runs.
CHINOOK_VERSION = "v1.4.5"
CHINOOK_SQL_URL = (
    "https://github.com/lerocha/chinook-database/releases/download/"
    f"{CHINOOK_VERSION}/Chinook_Sqlite.sql"
)
# The version is in the file name, so changing it triggers a fresh download.
CHINOOK_SQL_PATH = (
    Path(__file__).resolve().parents[2] / "data" / f"Chinook_Sqlite_{CHINOOK_VERSION}.sql"
)


def load_chinook_sql() -> str:
    """Return the Chinook SQLite script, downloading it only if not cached."""
    if not CHINOOK_SQL_PATH.exists():
        with urlopen(CHINOOK_SQL_URL, timeout=30) as response:
            data = response.read()
        CHINOOK_SQL_PATH.parent.mkdir(exist_ok=True)
        # Write to a temporary file and rename it, so an interrupted write never
        # leaves a partial script in the cache.
        partial = CHINOOK_SQL_PATH.with_suffix(".part")
        partial.write_bytes(data)
        partial.replace(CHINOOK_SQL_PATH)

    # utf-8-sig strips the byte order mark if there is one.
    return CHINOOK_SQL_PATH.read_text(encoding="utf-8-sig")


def create_chinook_engine() -> Engine:
    """Return a SQLAlchemy engine backed by an in-memory copy of Chinook."""
    script = load_chinook_sql()

    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.executescript(script)
    connection.commit()

    # An in-memory database lives only as long as its connection, so StaticPool
    # makes every checkout reuse this one. Threads share it, including its
    # transaction state, so it suits read-mostly use.
    return create_engine("sqlite://", creator=lambda: connection, poolclass=StaticPool)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return the shared Chinook engine, creating it on first use."""
    return create_chinook_engine()


def execute_query(sql: str, params: dict[str, Any] | None = None) -> str:
    """Run a query and return its rows as a JSON array of objects.

    Pass values through `params` and refer to them as `:name` in `sql`. Never
    format them into the SQL string, which would allow SQL injection.

    Nothing is committed. This does not make it safe for untrusted SQL.

    Raises ValueError if the statement returns no rows to read (such as an
    UPDATE) or returns two columns with the same name.
    """
    with get_engine().connect() as conn:
        result = conn.execute(text(sql), params or {})
        if not result.returns_rows:
            raise ValueError("Only statements that return rows are supported.")

        columns = list(result.keys())
        if len(columns) != len(set(columns)):
            raise ValueError(f"Duplicate column names, use AS aliases: {columns}")

        rows = [dict(row) for row in result.mappings()]

    # default=str covers values JSON has no type for, such as BLOBs.
    return json.dumps(rows, ensure_ascii=False, default=str)


if __name__ == "__main__":
    engine = create_chinook_engine()
    with engine.connect() as conn:
        for table in inspect(conn).get_table_names():
            count = conn.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar_one()
            print(f"{table:<15}{count:>6}")

        # SQLite keeps each table's CREATE statement in sqlite_master.
        schema_query = text(
            "SELECT sql FROM sqlite_master WHERE type = 'table' ORDER BY name"
        )
        for create_statement in conn.execute(schema_query).scalars():
            print(f"\n{create_statement};")

        employee_phone_query = text(
            "SELECT phone FROM employee"
        )
        for phone in conn.execute(employee_phone_query).scalars():
            print(f"{phone}")