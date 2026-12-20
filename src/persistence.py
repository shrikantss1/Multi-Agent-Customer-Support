"""Persistence: Postgres-backed checkpoints, long-term memory and history.

`open_persistence(database_url)` returns what the app persists:
- a checkpointer, which snapshots each conversation thread after every step,
- a store, which holds each customer's saved preferences,
- a history, the readable record of every conversation (src/history.py).

With no URL all three are in-memory and vanish when the program stops, which is
what the tests and a quick local run want.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from src.history import History, InMemoryHistory

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Persistence:
    checkpointer: BaseCheckpointSaver
    store: BaseStore
    history: History


@contextmanager
def open_persistence(database_url: str | None) -> Iterator[Persistence]:
    """Yield the checkpointer, store and history. Postgres when `database_url` is set.

    The connection pool is closed when the block exits. Raises if Postgres
    cannot be reached, so a wrong URL fails at startup rather than silently
    losing data to memory.
    """
    if not database_url:
        logger.warning("DATABASE_URL is not set: snapshots and memory are in-memory only")
        yield Persistence(InMemorySaver(), InMemoryStore(), InMemoryHistory())
        return

    # Imported here so the in-memory path works without the Postgres packages.
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.store.postgres import PostgresStore
    from src.history import PostgresHistory
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    # autocommit and dict_row are what the LangGraph Postgres classes require.
    # A pool, not one connection, because Gradio serves requests on threads.
    with ConnectionPool(
        database_url,
        max_size=10,
        kwargs={"autocommit": True, "row_factory": dict_row},
        open=False,
    ) as pool:
        pool.wait(timeout=10)  # fail fast if the database is down
        checkpointer = PostgresSaver(pool)
        store = PostgresStore(pool)
        checkpointer.setup()  # creates the tables; safe to repeat
        store.setup()
        history = PostgresHistory(pool)
        history.setup()
        yield Persistence(checkpointer, store, history)
