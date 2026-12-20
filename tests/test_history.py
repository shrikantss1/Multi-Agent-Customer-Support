"""Tests for conversation history, on both the in-memory and Postgres stores.

The Postgres run needs TEST_DATABASE_URL (it creates the chat_* tables there).
"""

import os
import uuid

import pytest

from src.history import InMemoryHistory, PostgresHistory


def _postgres():
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        os.environ["TEST_DATABASE_URL"],
        kwargs={"autocommit": True, "row_factory": dict_row},
        open=True,
    )
    history = PostgresHistory(pool)
    history.setup()
    return history


@pytest.fixture(
    params=[
        "memory",
        pytest.param(
            "postgres",
            marks=pytest.mark.skipif(
                "TEST_DATABASE_URL" not in os.environ, reason="TEST_DATABASE_URL not set"
            ),
        ),
    ]
)
def history(request):
    return InMemoryHistory() if request.param == "memory" else _postgres()


@pytest.fixture
def ids():
    # Fresh IDs and a fresh customer number, so runs never collide in a shared database.
    return uuid.uuid4().hex, int(uuid.uuid4().int % 10**9)


def test_messages_are_stored_in_order_and_redacted(history, ids):
    conv, customer = ids
    session = history.start_session("ui")
    history.record_message(session, conv, "customer", "hi, I am a@b.com")
    history.record_message(session, conv, "assistant", "Thanks! Call 555-123-4567?")
    history.link_customer(session, conv, customer)
    messages = history.get_messages(conv, customer)
    assert [(m.role, m.content) for m in messages] == [
        ("customer", "hi, I am [email]"),
        ("assistant", "Thanks! Call [phone]?"),
    ]


def test_messages_before_verification_are_attached_on_link(history, ids):
    conv, customer = ids
    session = history.start_session("cli")
    history.record_message(session, conv, "customer", "hello")
    assert history.get_messages(conv, customer) == []
    history.link_customer(session, conv, customer)
    assert len(history.get_messages(conv, customer)) == 1


def test_a_customer_cannot_read_another_customers_conversation(history, ids):
    conv, customer = ids
    session = history.start_session("ui")
    history.record_message(session, conv, "customer", "secret")
    history.link_customer(session, conv, customer)
    assert history.get_messages(conv, customer + 1) == []
    assert all(c.id != conv for c in history.list_conversations(customer + 1))


def test_link_does_not_reassign_a_conversation(history, ids):
    conv, customer = ids
    session = history.start_session("ui")
    history.record_message(session, conv, "customer", "hello")
    history.link_customer(session, conv, customer)
    history.link_customer(session, conv, customer + 1)
    assert len(history.get_messages(conv, customer)) == 1
    assert history.get_messages(conv, customer + 1) == []


def test_conversations_are_listed_newest_first_with_a_redacted_title(history, ids):
    first, customer = ids
    second = uuid.uuid4().hex
    session = history.start_session("ui")
    history.record_message(session, first, "customer", "mail me at a@b.com about rock")
    history.record_message(session, second, "customer", "Show me jazz")
    for conv in (first, second):
        history.link_customer(session, conv, customer)
    history.record_message(session, first, "assistant", "ok")  # first is now the latest
    listed = history.list_conversations(customer)
    assert [c.id for c in listed] == [first, second]
    assert listed[0].title == "mail me at [email] about rock"


def test_a_long_first_message_gives_a_short_title(history, ids):
    conv, customer = ids
    session = history.start_session("ui")
    history.record_message(session, conv, "customer", "x" * 500)
    history.link_customer(session, conv, customer)
    assert len(history.list_conversations(customer)[0].title) <= 60
