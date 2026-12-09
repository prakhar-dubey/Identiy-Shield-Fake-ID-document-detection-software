"""Add watchlist_entries and ledger_blocks for border screening extensions.

Revision ID: 0002_border_screening
Revises: 0001_initial_schema
Create Date: 2026-12-08
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_border_screening"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "watchlist_entries",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("document_type", sa.String(length=32), nullable=False),
        sa.Column("id_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("masked_number", sa.String(length=64), nullable=False),
        sa.Column("reason", sa.String(length=255), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("is_demo", sa.Boolean(), nullable=False),
        sa.Column("created_by_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_watchlist_entries_document_type", "watchlist_entries", ["document_type"])
    op.create_index("ix_watchlist_entries_id_fingerprint", "watchlist_entries", ["id_fingerprint"])
    op.create_index("ix_watchlist_entries_is_active", "watchlist_entries", ["is_active"])

    op.create_table(
        "ledger_blocks",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("block_index", sa.Integer(), nullable=False, unique=True),
        sa.Column("case_id", sa.Uuid(as_uuid=True), sa.ForeignKey("cases.id", ondelete="SET NULL"), nullable=True),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("checkpoint_name", sa.String(length=128), nullable=False),
        sa.Column("payload_hash", sa.String(length=64), nullable=False),
        sa.Column("prev_hash", sa.String(length=64), nullable=False),
        sa.Column("block_hash", sa.String(length=64), nullable=False, unique=True),
        sa.Column("payload_summary_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_ledger_blocks_block_index", "ledger_blocks", ["block_index"], unique=True)
    op.create_index("ix_ledger_blocks_case_id", "ledger_blocks", ["case_id"])
    op.create_index("ix_ledger_blocks_block_hash", "ledger_blocks", ["block_hash"], unique=True)


def downgrade() -> None:
    op.drop_table("ledger_blocks")
    op.drop_table("watchlist_entries")
