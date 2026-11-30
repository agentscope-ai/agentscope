# -*- coding: utf-8 -*-
"""Preserve knowledge base collection bindings and reindex dispatch state."""
from alembic import op
import sqlalchemy as sa


revision = "0007_knowledge_vector_bindings"
down_revision = "0006_session_list_index"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create and backfill both tables before older APIs can overwrite KBs."""
    bindings = op.create_table(
        "knowledge_vector_bindings",
        sa.Column(
            "knowledge_base_id",
            sa.String(255),
            sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("collection_name", sa.String(255), nullable=False),
        sa.Column("owned", sa.Boolean(), nullable=False),
    )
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
    name = data["version_collection_name"].as_string()
    op.execute(
        bindings.insert().from_select(
            ["knowledge_base_id", "collection_name", "owned"],
            sa.select(
                bases.c.id,
                name,
                sa.func.coalesce(
                    data["owns_version_collection"].as_boolean(),
                    sa.false(),
                ),
            ).where(name.is_not(None)),
        ),
    )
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
    """Remove the dispatch and companion ownership tables."""
    op.drop_table("knowledge_reindex_batches")
    op.drop_table("knowledge_vector_bindings")
