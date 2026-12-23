"""add users.phone (optional, unverified)

Revision ID: c8d1e2f3a4b5
Revises: b7c2d9e1f3a4
Create Date: 2026-12-22 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'c8d1e2f3a4b5'
down_revision: Union[str, Sequence[str], None] = 'b7c2d9e1f3a4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('users', sa.Column('phone', sa.String(length=20), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('users', 'phone')
