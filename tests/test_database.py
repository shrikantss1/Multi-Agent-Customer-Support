"""Tests for execute_query and verify_database.

They use the real Chinook script, which is downloaded on the first run if it is
not already cached in data/.
"""

import json

import pytest
from sqlalchemy.exc import StatementError

from src.db import database


@pytest.fixture(autouse=True)
def fresh_database():
    """Give every test its own database, so none can affect another."""
    database.get_engine.cache_clear()
    yield
    database.get_engine.cache_clear()


@pytest.fixture
def break_load(monkeypatch):
    """Make the database load with extra SQL run after the real script."""

    def apply(extra_sql):
        script = database.load_chinook_sql()
        monkeypatch.setattr(
            database, "load_chinook_sql", lambda: f"{script}\n;{extra_sql}"
        )

    return apply


# --- execute_query ---------------------------------------------------------


def test_basic_select():
    result = database.execute_query(
        "SELECT ArtistId, Name FROM Artist ORDER BY ArtistId LIMIT 2"
    )

    assert json.loads(result) == [
        {"ArtistId": 1, "Name": "AC/DC"},
        {"ArtistId": 2, "Name": "Accept"},
    ]


def test_count_query():
    result = database.execute_query("SELECT COUNT(*) FROM Customer")

    assert json.loads(result) == [{"COUNT(*)": 59}]


def test_parameter_filters_rows():
    result = database.execute_query(
        "SELECT CustomerId FROM Customer WHERE CustomerId = :cid", {"cid": 1}
    )

    assert json.loads(result) == [{"CustomerId": 1}]


def test_no_matching_rows_returns_empty_array():
    result = database.execute_query(
        "SELECT CustomerId FROM Customer WHERE CustomerId = :cid", {"cid": -1}
    )

    assert result == "[]"


def test_parameterized_query():
    result = database.execute_query(
        "SELECT Name FROM Artist WHERE ArtistId = :artist_id", {"artist_id": 2}
    )

    assert json.loads(result) == [{"Name": "Accept"}]


def test_parameter_is_not_run_as_sql():
    result = database.execute_query(
        "SELECT Name FROM Artist WHERE Name = :name", {"name": "x' OR '1'='1"}
    )

    assert json.loads(result) == []


def test_missing_parameter_raises():
    with pytest.raises(StatementError):
        database.execute_query("SELECT Name FROM Artist WHERE ArtistId = :artist_id")


def test_empty_result():
    result = database.execute_query(
        "SELECT Name FROM Artist WHERE ArtistId = :artist_id", {"artist_id": -1}
    )

    assert result == "[]"


def test_output_is_valid_json_with_expected_types():
    result = database.execute_query(
        "SELECT InvoiceId, InvoiceDate, Total, BillingState FROM Invoice "
        "WHERE InvoiceId = 1"
    )

    assert isinstance(result, str)
    [row] = json.loads(result)
    assert row == {
        "InvoiceId": 1,
        "InvoiceDate": "2021-01-01 00:00:00",
        "Total": 1.98,
        "BillingState": None,
    }


def test_non_ascii_text_is_not_escaped():
    result = database.execute_query("SELECT 'Antônio' AS Name")

    assert "Antônio" in result
    assert json.loads(result) == [{"Name": "Antônio"}]


def test_duplicate_column_names_raise():
    with pytest.raises(ValueError, match="Duplicate column names"):
        database.execute_query("SELECT 1 AS a, 2 AS a")


def test_update_raises_and_is_not_committed():
    with pytest.raises(ValueError, match="return rows"):
        database.execute_query("UPDATE Artist SET Name = 'x' WHERE ArtistId = 1")

    result = database.execute_query("SELECT Name FROM Artist WHERE ArtistId = 1")
    assert json.loads(result) == [{"Name": "AC/DC"}]


# --- verify_database -------------------------------------------------------


def test_health_check_passes():
    assert database.verify_database() == database.DatabaseHealth(
        ok=True, table_count=11
    )


def test_health_check_reports_missing_table(break_load):
    break_load("DROP TABLE Track;")

    health = database.verify_database()

    assert not health.ok
    assert health.table_count == 10
    assert health.missing_tables == ("Track",)


@pytest.mark.parametrize(
    ("extra_sql", "mismatch"),
    [
        ("DELETE FROM Genre;", ("Genre", 25, 0)),
        ("DELETE FROM InvoiceLine WHERE InvoiceLineId = 1;", ("InvoiceLine", 2240, 2239)),
        ("INSERT INTO Genre VALUES (999, 'x');", ("Genre", 25, 26)),
    ],
    ids=["empty", "one-row-short", "one-row-extra"],
)
def test_health_check_reports_wrong_row_count(break_load, extra_sql, mismatch):
    break_load(extra_sql)

    health = database.verify_database()

    assert not health.ok
    assert health.count_mismatches == (mismatch,)


def test_health_check_reports_load_failure_without_raising(monkeypatch):
    def fail():
        raise OSError("download failed")

    monkeypatch.setattr(database, "load_chinook_sql", fail)

    health = database.verify_database()

    assert health == database.DatabaseHealth(
        ok=False, table_count=0, error="OSError: download failed"
    )
