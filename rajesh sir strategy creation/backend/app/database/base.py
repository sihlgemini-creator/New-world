"""Database setup.

DATABASE_URL is read from the environment on every access (so tests can
point the app at a fresh file). Default: sqlite:///./backend/data/platform.db
PostgreSQL: set DATABASE_URL=postgresql+psycopg2://user:pass@host/dbname —
see backend/README.md.
"""

from __future__ import annotations

import os
from typing import Dict, Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

DEFAULT_DATABASE_URL = "sqlite:///./backend/data/platform.db"

Base = declarative_base()

_engines: Dict[str, Engine] = {}


def get_database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def get_engine() -> Engine:
    url = get_database_url()
    if url not in _engines:
        connect_args = (
            {"check_same_thread": False} if url.startswith("sqlite") else {}
        )
        _engines[url] = create_engine(url, connect_args=connect_args)
    return _engines[url]


def get_session_factory() -> sessionmaker:
    return sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)


def init_db() -> None:
    """Create tables if they do not exist (alembic manages real migrations)."""
    from backend.app.database import models  # noqa: F401  (register tables)

    url = get_database_url()
    if url.startswith("sqlite"):
        path = url.replace("sqlite:///", "", 1)
        if path and path != ":memory:":
            directory = os.path.dirname(os.path.abspath(path))
            if directory:
                os.makedirs(directory, exist_ok=True)
    Base.metadata.create_all(bind=get_engine())


def get_db() -> Iterator[Session]:
    db = get_session_factory()()
    try:
        yield db
    finally:
        db.close()
