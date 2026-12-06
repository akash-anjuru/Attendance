"""Thread-safe SQLite database connection and query helper."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

import config


class DatabaseManager:
    """Manages SQLite connections, transactions, settings, and audit logging."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else config.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection with foreign keys and WAL enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    @contextmanager
    def transaction(self) -> Iterable[sqlite3.Connection]:
        """Yield a SQLite connection wrapped in an atomic commit/rollback block."""
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        """Execute a single write statement and return lastrowid."""
        with self.transaction() as conn:
            cur = conn.execute(sql, params)
            return int(cur.lastrowid or 0)

    def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[dict[str, Any]]:
        """Execute a read query and return one row as a dict, or None."""
        conn = self.connect()
        try:
            row = conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute a read query and return all rows as dicts."""
        conn = self.connect()
        try:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_setting(self, key: str, default: str = "") -> str:
        """Retrieve an application setting value by key."""
        row = self.fetchone("SELECT value FROM app_settings WHERE key = ?", (key,))
        return row["value"] if row is not None else default

    def set_setting(self, key: str, value: str) -> None:
        """Insert or update an application setting."""
        now = datetime.now().isoformat(timespec="seconds")
        self.execute(
            """
            INSERT INTO app_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, str(value), now),
        )

    def get_all_settings(self) -> dict[str, str]:
        """Return all application settings as a dictionary."""
        rows = self.fetchall("SELECT key, value FROM app_settings ORDER BY key")
        return {r["key"]: r["value"] for r in rows}

    def log_audit(
        self,
        username: str,
        action: str,
        target_type: str,
        target_id: str = "",
        details: str = "",
        admin_id: Optional[int] = None,
    ) -> None:
        """Record an administrative or security event in the audit log."""
        now = datetime.now().isoformat(timespec="seconds")
        self.execute(
            """
            INSERT INTO audit_logs (timestamp, admin_id, username, action, target_type, target_id, details)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (now, admin_id, username, action, target_type, str(target_id), details),
        )


def get_db(db_path: Path | str | None = None) -> DatabaseManager:
    """Factory returning a DatabaseManager instance."""
    return DatabaseManager(db_path=db_path)
