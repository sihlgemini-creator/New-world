"""Minimal SQLite storage helpers required by hawkes_intensity_model.py.

Provides the same interface as the live pipeline's storage layer:
    connect(db_path)            -> context manager yielding a sqlite3 connection
                                   (row_factory = sqlite3.Row, commits on exit)
    read_state(db, key, default)-> str | default
    write_state(db, key, value) -> None
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

_STATE_DDL = "CREATE TABLE IF NOT EXISTS kv_state(key TEXT PRIMARY KEY, value TEXT)"


@contextmanager
def connect(db_path):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def read_state(db_path, key, default=None):
    with connect(db_path) as conn:
        conn.execute(_STATE_DDL)
        row = conn.execute("SELECT value FROM kv_state WHERE key = ?", (str(key),)).fetchone()
    return row["value"] if row else default


def write_state(db_path, key, value):
    with connect(db_path) as conn:
        conn.execute(_STATE_DDL)
        conn.execute(
            "INSERT OR REPLACE INTO kv_state(key, value) VALUES(?, ?)",
            (str(key), str(value)),
        )
