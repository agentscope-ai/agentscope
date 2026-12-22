# -*- coding: utf-8 -*-
"""Join the independent message order and knowledge reindex migrations."""

revision = "0008_merge_message_order"
down_revision = ("0007_knowledge_reindex", "0007_message_order")
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Both parent revisions already applied their schema changes."""


def downgrade() -> None:
    """Leave each schema change to its parent revision."""
