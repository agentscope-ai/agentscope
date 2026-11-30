# -*- coding: utf-8 -*-
"""Preserve managed vector collection addresses across mixed API versions."""
from alembic import op
import sqlalchemy as sa


revision = "0007_knowledge_vector_bindings"
down_revision = "0006_session_list_index"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create the ownership table and copy existing companion addresses."""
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


def downgrade() -> None:
    """Remove the companion ownership table."""
    op.drop_table("knowledge_vector_bindings")
