# -*- coding: utf-8 -*-
"""Preserve knowledge base reindex dispatch state."""
from alembic import op
import sqlalchemy as sa


revision = "0007_knowledge_reindex"
down_revision = "0006_session_list_index"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create durable storage for dispatch state."""
    op.create_table(
        "knowledge_reindex_batches",
        sa.Column(
            "knowledge_base_id",
            sa.String(255),
            sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("batch_id", sa.String(255), nullable=False),
        sa.Column("pending", sa.Boolean(), nullable=False),
    )
    op.create_index(
        "ix_knowledge_reindex_batches_pending",
        "knowledge_reindex_batches",
        ["pending"],
    )


def downgrade() -> None:
    """Remove the dispatch table."""
    op.drop_table("knowledge_reindex_batches")
