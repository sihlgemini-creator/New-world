"""initial schema

Revision ID: 0001_initial
Revises:
Create Date: 2026-03-03

Creates every table from the SQLAlchemy metadata so the ORM models remain
the single source of truth.
"""

from __future__ import annotations

import os
import sys

from alembic import op

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from backend.app.database.base import Base  # noqa: E402
from backend.app.database import models  # noqa: E402,F401

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    Base.metadata.create_all(bind=op.get_bind())


def downgrade() -> None:
    Base.metadata.drop_all(bind=op.get_bind())
