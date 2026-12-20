"""Load the Chinook sample database into an in-memory SQLite database.

Source: https://github.com/lerocha/chinook-database
"""

import json
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.pool import StaticPool

from src.resilience import resilient
from src.utils.phone import normalize_phone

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


# Row counts for Chinook v1.4.5. Update these if CHINOOK_VERSION changes.
EXPECTED_ROW_COUNTS = {
    "Album": 347,
    "Artist": 275,
    "Customer": 59,
    "Employee": 8,
    "Genre": 25,
    "Invoice": 412,
    "InvoiceLine": 2240,
    "MediaType": 5,
    "Playlist": 18,
    "PlaylistTrack": 8715,
    "Track": 3503,
}


@dataclass(frozen=True)
class DatabaseHealth:
    """Result of verify_database."""

    ok: bool
    table_count: int
    missing_tables: tuple[str, ...] = ()
    # (table, expected rows, actual rows) for each table with the wrong count.
    count_mismatches: tuple[tuple[str, int, int], ...] = ()
    error: str | None = None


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


def _normalize_employee_phones(connection: sqlite3.Connection) -> None:
    """Rewrite Employee.Phone in the +15551234567 format."""
    rows = connection.execute(
        "SELECT EmployeeId, Phone FROM Employee WHERE Phone IS NOT NULL"
    ).fetchall()
    connection.executemany(
        "UPDATE Employee SET Phone = ? WHERE EmployeeId = ?",
        [(normalize_phone(phone), employee_id) for employee_id, phone in rows],
    )


def create_chinook_engine() -> Engine:
    """Return a SQLAlchemy engine backed by an in-memory copy of Chinook."""
    script = load_chinook_sql()

    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.executescript(script)
    _normalize_employee_phones(connection)
    connection.commit()

    # An in-memory database lives only as long as its connection, so StaticPool
    # makes every checkout reuse this one. Threads share it, including its
    # transaction state, so it suits read-mostly use.
    return create_engine("sqlite://", creator=lambda: connection, poolclass=StaticPool)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return the shared Chinook engine, creating it on first use."""
    return create_chinook_engine()


@resilient("database")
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


def verify_database() -> DatabaseHealth:
    """Startup check that the shared database has its tables and row counts.

    Reports failures, including a failed load, in the result and does not raise,
    so the caller decides whether to stop.
    """
    table_count = 0
    try:
        tables = set(inspect(get_engine()).get_table_names())
        table_count = len(tables)

        missing = tuple(sorted(EXPECTED_ROW_COUNTS.keys() - tables))
        if missing:
            return DatabaseHealth(
                ok=False,
                table_count=table_count,
                missing_tables=missing,
                error=f"Missing tables: {', '.join(missing)}",
            )

        # The tables can exist and still be empty or only partly loaded.
        mismatches = []
        for table, expected in EXPECTED_ROW_COUNTS.items():
            # Table names cannot be bound parameters. These are our constants.
            rows = json.loads(execute_query(f'SELECT COUNT(*) AS n FROM "{table}"'))
            actual = rows[0]["n"]
            if actual != expected:
                mismatches.append((table, expected, actual))
        if mismatches:
            details = ", ".join(
                f"{table} (expected {expected}, got {actual})"
                for table, expected, actual in mismatches
            )
            return DatabaseHealth(
                ok=False,
                table_count=table_count,
                count_mismatches=tuple(mismatches),
                error=f"Wrong row counts: {details}",
            )
    except Exception as exc:  # a health check must report any failure
        return DatabaseHealth(
            ok=False, table_count=table_count, error=f"{type(exc).__name__}: {exc}"
        )

    return DatabaseHealth(ok=True, table_count=table_count)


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