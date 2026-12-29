# -*- coding: utf-8 -*-
"""Persist message insertion order for equal creation timestamps.

Run with message writers stopped. The old table is kept until the
replacement has been populated, indexed and renamed into place.
"""
from alembic import op
import sqlalchemy as sa


revision = "0007_message_order"
down_revision = "0006_session_list_index"
branch_labels = None
depends_on = None

_COLUMNS = ("session_id", "msg_id", "created_at", "payload")


def _replace_messages(*, with_sequence: bool) -> None:
    """Copy message data into the requested schema before swapping tables."""
    constraints: list[sa.SchemaItem]
    if with_sequence:
        constraints = [
            sa.Column(
                "sequence_id",
                sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
                primary_key=True,
                autoincrement=True,
            ),
            sa.UniqueConstraint(
                "session_id",
                "msg_id",
                name="uq_messages_session_msg",
            ),
        ]
    else:
        constraints = [sa.PrimaryKeyConstraint("session_id", "msg_id")]

    replacement = op.create_table(
        "messages_with_order" if with_sequence else "messages_without_order",
        sa.Column("session_id", sa.String(length=255), nullable=False),
        sa.Column("msg_id", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        *constraints,
    )
    messages = sa.table("messages", *(sa.column(name) for name in _COLUMNS))
    rows = sa.select(*messages.c)
    if with_sequence:
        # Existing rows have no insertion sequence. Preserve their old order.
        rows = rows.order_by(messages.c.created_at, messages.c.msg_id)
    op.execute(replacement.insert().from_select(_COLUMNS, rows))

    if with_sequence:
        op.create_index(
            "ix_messages_session_created_sequence",
            replacement.name,
            ["session_id", "created_at", "sequence_id"],
        )
    else:
        op.create_index(
            "ix_messages_session_created",
            replacement.name,
            ["session_id", "created_at"],
        )

    if op.get_context().dialect.name in ("mysql", "mariadb"):
        # DDL commits in these dialects. Swap the names in one statement.
        op.execute(
            "RENAME TABLE messages TO messages_order_old, "
            f"{replacement.name} TO messages",
        )
    else:
        op.rename_table("messages", "messages_order_old")
        op.rename_table(replacement.name, "messages")
    op.drop_table("messages_order_old")


def upgrade() -> None:
    """Publish the sequence-backed message table."""
    _replace_messages(with_sequence=True)


def downgrade() -> None:
    """Restore the previous key and index while keeping message data."""
    _replace_messages(with_sequence=False)
