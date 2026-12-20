"""Tests for src/persistence.py (the in-memory path; Postgres needs a running database)."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from src.persistence import open_persistence


def test_without_a_url_persistence_is_in_memory():
    with open_persistence(None) as p:
        assert isinstance(p.checkpointer, InMemorySaver)
        assert isinstance(p.store, InMemoryStore)
