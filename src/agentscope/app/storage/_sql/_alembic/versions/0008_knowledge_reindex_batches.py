# -*- coding: utf-8 -*-
"""Keep unfinished reindex batches recoverable across mixed API versions."""
from alembic import op
import sqlalchemy as sa


revision = "0008_knowledge_reindex_batches"
down_revision = "0007_knowledge_vector_bindings"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Preserve existing batches and index the pending ones."""
    batches = op.create_table(
        "knowledge_reindex_batches",
        sa.Column(
            "knowledge_base_id",
            sa.String(255),
            sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("batch_id", sa.String(255)),
        sa.Column("pending", sa.Boolean(), nullable=False),
        sa.Column("chunker_config", sa.JSON()),
    )
    op.create_index(
        "ix_knowledge_reindex_batches_pending",
        "knowledge_reindex_batches",
        ["pending"],
    )
    bases = sa.table(
        "knowledge_bases",
        sa.column("id", sa.String()),
        sa.column("payload", sa.JSON()),
    )
    data = bases.c.payload["data"]
    batch = data["reindex_id"].as_string()
    pending = data["reindex_pending"].as_boolean()
    op.execute(
        batches.insert().from_select(
            ["knowledge_base_id", "batch_id", "pending", "chunker_config"],
            sa.select(
                bases.c.id,
                batch,
                sa.func.coalesce(pending, sa.false()),
                data["chunker_config"],
            ).where(batch.is_not(None) | pending.is_(True)),
        ),
    )


def downgrade() -> None:
    """Remove the dispatch table."""
    op.drop_table("knowledge_reindex_batches")
