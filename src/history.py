"""Conversation history: every customer message and assistant answer, kept for good.

Shape: a customer has many sessions (one visit or terminal run), a session has
many conversations (one LangGraph thread), a conversation has many messages.

This is separate from the checkpointer. Checkpoints are LangGraph's own state,
keyed by thread and not queryable by customer. History is a plain record meant
to be read back. Only the customer's messages and the final answers are kept,
never tool results, and emails and phone numbers are redacted before saving.

A customer is unknown until verified, so `customer_id` starts empty and is set
with `link_customer`. Reading is always by verified customer ID: nobody can
list or open a conversation that is not theirs.

Two implementations share one interface: `PostgresHistory` and `InMemoryHistory`
(for tests and for running without a database).
"""

import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, Protocol

from src.redaction import redact

Role = Literal["customer", "assistant"]
TITLE_CHARS = 60


@dataclass(frozen=True)
class ConversationSummary:
    id: str
    title: str
    started_at: datetime
    last_active_at: datetime


@dataclass(frozen=True)
class StoredMessage:
    role: Role
    content: str
    created_at: datetime


class History(Protocol):
    def start_session(self, channel: str) -> str:
        """Open a session and return its ID."""

    def record_message(
        self, session_id: str, conversation_id: str, role: Role, content: str
    ) -> None:
        """Append a message (redacted) to a conversation, creating it if new."""

    def link_customer(self, session_id: str, conversation_id: str, customer_id: int) -> None:
        """Say the customer has verified. Sets the conversation's customer, and the session's if it has none."""

    def list_conversations(self, customer_id: int, limit: int = 50) -> list[ConversationSummary]:
        """The customer's conversations, most recent first."""

    def get_messages(self, conversation_id: str, customer_id: int) -> list[StoredMessage]:
        """The messages of one conversation, oldest first. Empty unless it is this customer's."""


def _title(content: str) -> str:
    text = " ".join(redact(content).split())
    return text if len(text) <= TITLE_CHARS else text[: TITLE_CHARS - 1] + "…"


class InMemoryHistory:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, dict] = {}
        self._conversations: dict[str, dict] = {}

    def start_session(self, channel: str) -> str:
        session_id = uuid.uuid4().hex
        with self._lock:
            self._sessions[session_id] = {"customer_id": None, "channel": channel}
        return session_id

    def record_message(self, session_id, conversation_id, role, content) -> None:
        now = datetime.now(timezone.utc)
        with self._lock:
            conv = self._conversations.setdefault(
                conversation_id,
                {"session_id": session_id, "customer_id": None, "title": None,
                 "started_at": now, "last_active_at": now, "messages": []},
            )
            if conv["title"] is None and role == "customer":
                conv["title"] = _title(content)
            conv["last_active_at"] = now
            conv["messages"].append(StoredMessage(role, redact(content), now))

    def link_customer(self, session_id, conversation_id, customer_id) -> None:
        with self._lock:
            if self._sessions[session_id]["customer_id"] is None:
                self._sessions[session_id]["customer_id"] = customer_id
            conv = self._conversations.get(conversation_id)
            if conv is not None and conv["customer_id"] is None:
                conv["customer_id"] = customer_id

    def list_conversations(self, customer_id, limit=50):
        with self._lock:
            found = [
                ConversationSummary(cid, c["title"] or "(no title)", c["started_at"], c["last_active_at"])
                for cid, c in self._conversations.items()
                if c["customer_id"] == customer_id
            ]
        return sorted(found, key=lambda c: c.last_active_at, reverse=True)[:limit]

    def get_messages(self, conversation_id, customer_id):
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is None or conv["customer_id"] != customer_id:
                return []
            return list(conv["messages"])


_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    id          TEXT PRIMARY KEY,
    customer_id INTEGER,
    channel     TEXT NOT NULL,
    started_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chat_sessions_customer
    ON chat_sessions (customer_id, started_at DESC);

CREATE TABLE IF NOT EXISTS chat_conversations (
    id              TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES chat_sessions (id),
    customer_id     INTEGER,
    title           TEXT,
    message_count   INTEGER NOT NULL DEFAULT 0,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_active_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chat_conversations_customer
    ON chat_conversations (customer_id, last_active_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    conversation_id TEXT NOT NULL REFERENCES chat_conversations (id),
    seq             INTEGER NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('customer', 'assistant')),
    content         TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (conversation_id, seq)
);
"""


class PostgresHistory:
    """History in Postgres. `pool` must give autocommit connections with dict rows."""

    def __init__(self, pool) -> None:
        self._pool = pool

    def setup(self) -> None:
        """Create the tables. Safe to repeat."""
        with self._pool.connection() as conn:
            conn.execute(_SCHEMA)

    def start_session(self, channel: str) -> str:
        session_id = uuid.uuid4().hex
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO chat_sessions (id, channel) VALUES (%s, %s)", (session_id, channel)
            )
        return session_id

    def record_message(self, session_id, conversation_id, role, content) -> None:
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO chat_conversations (id, session_id) VALUES (%s, %s) "
                "ON CONFLICT (id) DO NOTHING",
                (conversation_id, session_id),
            )
            # Bumping the counter takes a row lock, so two writers get different seq numbers.
            row = conn.execute(
                "UPDATE chat_conversations SET message_count = message_count + 1, "
                "last_active_at = now(), "
                "title = CASE WHEN title IS NULL AND %s = 'customer' THEN %s ELSE title END "
                "WHERE id = %s RETURNING message_count",
                (role, _title(content), conversation_id),
            ).fetchone()
            conn.execute(
                "INSERT INTO chat_messages (conversation_id, seq, role, content) "
                "VALUES (%s, %s, %s, %s)",
                (conversation_id, row["message_count"], role, redact(content)),
            )

    def link_customer(self, session_id, conversation_id, customer_id) -> None:
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "UPDATE chat_sessions SET customer_id = %s WHERE id = %s AND customer_id IS NULL",
                (customer_id, session_id),
            )
            conn.execute(
                "UPDATE chat_conversations SET customer_id = %s "
                "WHERE id = %s AND customer_id IS NULL",
                (customer_id, conversation_id),
            )

    def list_conversations(self, customer_id, limit=50):
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT id, title, started_at, last_active_at FROM chat_conversations "
                "WHERE customer_id = %s ORDER BY last_active_at DESC LIMIT %s",
                (customer_id, limit),
            ).fetchall()
        return [
            ConversationSummary(r["id"], r["title"] or "(no title)", r["started_at"], r["last_active_at"])
            for r in rows
        ]

    def get_messages(self, conversation_id, customer_id):
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT m.role, m.content, m.created_at FROM chat_messages m "
                "JOIN chat_conversations c ON c.id = m.conversation_id "
                "WHERE m.conversation_id = %s AND c.customer_id = %s ORDER BY m.seq",
                (conversation_id, customer_id),
            ).fetchall()
        return [StoredMessage(r["role"], r["content"], r["created_at"]) for r in rows]
