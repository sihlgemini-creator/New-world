"""Simple DuckDB wrapper for persistence."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


class DuckDBStore:
    """Lightweight DuckDB storage for strategy artifacts."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.path))

    def register(self, name: str, df: pd.DataFrame) -> None:
        """Create or replace a table named ``name`` from ``df``."""
        self.conn.execute(f"DROP TABLE IF EXISTS {name}")
        self.conn.execute(f"CREATE TABLE {name} AS SELECT * FROM df")

    def query(self, sql: str) -> pd.DataFrame:
        """Run a SQL query and return a DataFrame."""
        return self.conn.execute(sql).fetchdf()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "DuckDBStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
