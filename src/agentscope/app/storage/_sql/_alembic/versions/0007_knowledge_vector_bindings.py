# -*- coding: utf-8 -*-
"""Preserve knowledge base collection bindings and reindex dispatch state."""
from alembic import op
import sqlalchemy as sa


revision = "0007_knowledge_vector_bindings"
down_revision = "0006_session_list_index"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create durable storage for vector bindings and dispatch state."""
    op.create_table(
        "knowledge_vector_bindings",
        sa.Column(
            "knowledge_base_id",
            sa.String(255),
            sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("collection_name", sa.String(255), nullable=True),
        sa.Column("deletion_pending", sa.Boolean(), nullable=False),
    )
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
        sa.Column("chunker_config", sa.JSON()),
    )
    op.create_table(
        "knowledge_cleanup",
        sa.Column("knowledge_base_id", sa.String(255), primary_key=True),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
    )
    op.create_index(
        "ix_knowledge_reindex_batches_pending",
        "knowledge_reindex_batches",
        ["pending"],
    )


def downgrade() -> None:
    """Remove the dispatch and collection binding tables."""
    op.drop_table("knowledge_cleanup")
    op.drop_table("knowledge_reindex_batches")
    op.drop_table("knowledge_vector_bindings")
