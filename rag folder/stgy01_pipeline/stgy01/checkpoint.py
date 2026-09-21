"""Checkpointer factory: PostgresSaver for durability, MemorySaver fallback.

Postgres is the production checkpointer so every monitoring cycle is auditable
and state survives restarts. If Postgres is unreachable (e.g. docker compose
not running), we degrade loudly to in-memory state so the demo always works.
"""

from __future__ import annotations

import logging
import warnings

from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger(__name__)


def build_checkpointer(database_url: str):
    """Return (checkpointer, is_persistent). Raises nothing — falls back loudly."""
    try:
        from langgraph.checkpoint.postgres import PostgresSaver

        saver = PostgresSaver.from_conn_string(database_url)
        # from_conn_string returns a context manager; entering yields the saver.
        cm = saver.__enter__()
        cm.setup()
        logger.info("Postgres checkpointer connected: %s", database_url)
        return cm, True
    except Exception as exc:
        warnings.warn(
            "\n"
            + "=" * 72
            + "\n[WARNING] Postgres checkpointer UNREACHABLE ("
            + str(exc).splitlines()[0][:200]
            + ").\nFalling back to MemorySaver: state will NOT survive restarts.\n"
            "Start Postgres with: docker compose up -d\n"
            + "=" * 72
        )
        print(
            "[WARNING] Postgres unreachable — falling back to MemorySaver "
            "(no durability). Start it with: docker compose up -d"
        )
        return MemorySaver(), False
