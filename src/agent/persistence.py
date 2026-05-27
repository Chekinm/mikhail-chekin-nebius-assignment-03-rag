"""Persistent storage for user profiles.

Defines a backend-agnostic `ProfileStore` protocol and a concrete
SQLite implementation. A `get_profile_store()` factory picks the
implementation based on application settings.

This module does NOT manage LangGraph's conversation checkpointer.
The checkpointer (e.g. `SqliteSaver`, `PostgresSaver`) is provided by
LangGraph itself and is wired in `main.py` as a context manager around
the graph's lifecycle. The two persistence layers are intentionally
separated:

- Checkpointer: thread-level conversation state (LangGraph's concern).
- ProfileStore: user-level distilled facts (our concern).

A future Postgres-backed `PostgresProfileStore` can be added without
touching graph nodes — they only depend on the `ProfileStore` protocol.
"""

import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from src.common.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class ProfileStore(Protocol):
    """Backend-agnostic interface for user-profile persistence.

    Implementations may be backed by SQLite, Postgres, a flat file, or
    any other storage. Graph nodes depend only on this protocol.
    """

    def get(self, user_id: str) -> str:
        """Return the stored profile text for `user_id`.

        Returns an empty string if no profile exists yet. Implementations
        must never return None — the caller should be able to drop the
        result straight into a system prompt.
        """
        ...

    def upsert(self, user_id: str, profile: str) -> None:
        """Insert or overwrite the entire profile for `user_id`.

        The store treats the profile as an opaque text blob. Merge logic
        (combining old + new facts) is the caller's responsibility.
        """
        ...


# ---------------------------------------------------------------------------
# SQLite implementation
# ---------------------------------------------------------------------------


class SqliteProfileStore:
    """SQLite-backed `ProfileStore`.

    Holds a single persistent connection for the lifetime of the
    process. SQLite connections are not thread-safe by default, so this
    implementation assumes single-threaded use (CLI / Streamlit /
    single-process MCP server). For multi-threaded scenarios, swap to a
    per-call connection pattern or a connection pool.
    """

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS user_profiles (
        user_id    TEXT PRIMARY KEY,
        profile    TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """

    def __init__(self, db_path: Path) -> None:
        """Open the SQLite database and ensure the schema exists."""
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute(self._SCHEMA)
        self._conn.commit()
        logger.debug("SqliteProfileStore opened at %s", db_path)

    def get(self, user_id: str) -> str:
        """Return the profile for `user_id`, or an empty string if absent."""
        row = self._conn.execute(
            "SELECT profile FROM user_profiles WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        return row[0] if row is not None else ""

    def upsert(self, user_id: str, profile: str) -> None:
        """Insert or replace the profile for `user_id`."""
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT INTO user_profiles (user_id, profile, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                profile = excluded.profile,
                updated_at = excluded.updated_at
            """,
            (user_id, profile, now),
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying connection. Safe to call multiple times."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


_store: ProfileStore | None = None


def get_profile_store() -> ProfileStore:
    """Return the process-wide `ProfileStore` instance, creating it on first call.

    The backend is currently fixed to SQLite. When a Postgres backend is
    added, this factory will dispatch on `settings` (e.g. a
    `profile_store_backend` field) to pick the implementation.
    """
    global _store
    if _store is None:
        _store = SqliteProfileStore(db_path=settings.sqlite_db_path)
    return _store
