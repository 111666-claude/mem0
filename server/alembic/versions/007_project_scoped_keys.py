"""Project-scoped API keys and irreversible request-log identity

Revision ID: 007
Revises: 006
Create Date: 2026-12-06

Adds the project/scope authorization model for API keys:

* ``projects`` table;
* ``api_keys`` gains key version, project binding, JSON scopes, migration
  status, expiry, and a rotation grace window (``rotated_at``/``grace_until``/
  ``rotated_to_id``) plus a SHA-256 ``key_fingerprint`` for safe logging;
* ``request_logs`` gains only irreversible identity columns
  (``api_key_id``, ``key_fingerprint``, ``project_id``, ``degraded``).

The data backfill itself (binding legacy keys to projects and assigning the
bounded legacy scope bundle) is deliberately *not* done in DDL: it requires
validation against ``users`` and runs through ``key_migration.run_migration``
in one transaction, after which the runtime auth mode is switched. This keeps
the schema migration safe to apply before the migration window and makes
rollback a runtime setting flip rather than a downgrade.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "007"
down_revision: Union[str, None] = "006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "projects",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("slug", sa.String(128), nullable=False),
        sa.Column("created_by", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_projects_slug", "projects", ["slug"], unique=True)

    op.add_column("api_keys", sa.Column("key_fingerprint", sa.String(64), nullable=True))
    op.add_column(
        "api_keys",
        sa.Column("key_version", sa.String(8), nullable=False, server_default="v1"),
    )
    op.add_column("api_keys", sa.Column("project_id", sa.Uuid(), nullable=True))
    op.add_column("api_keys", sa.Column("scopes", sa.Text(), nullable=True))
    op.add_column("api_keys", sa.Column("migration_status", sa.String(20), nullable=True))
    op.add_column("api_keys", sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("api_keys", sa.Column("rotated_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("api_keys", sa.Column("grace_until", sa.DateTime(timezone=True), nullable=True))
    op.add_column("api_keys", sa.Column("rotated_to_id", sa.Uuid(), nullable=True))

    op.create_index("ix_api_keys_key_fingerprint", "api_keys", ["key_fingerprint"])
    op.create_index("ix_api_keys_project_id", "api_keys", ["project_id"])
    op.create_foreign_key(
        "fk_api_keys_project_id_projects",
        "api_keys",
        "projects",
        ["project_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_foreign_key(
        "fk_api_keys_rotated_to_id_api_keys",
        "api_keys",
        "api_keys",
        ["rotated_to_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.add_column("request_logs", sa.Column("api_key_id", sa.Uuid(), nullable=True))
    op.add_column("request_logs", sa.Column("key_fingerprint", sa.String(64), nullable=True))
    op.add_column("request_logs", sa.Column("project_id", sa.Uuid(), nullable=True))
    op.add_column(
        "request_logs",
        sa.Column("degraded", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.create_index("ix_request_logs_key_fingerprint", "request_logs", ["key_fingerprint"])
    op.create_foreign_key(
        "fk_request_logs_api_key_id_api_keys",
        "request_logs",
        "api_keys",
        ["api_key_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_foreign_key(
        "fk_request_logs_project_id_projects",
        "request_logs",
        "projects",
        ["project_id"],
        ["id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.drop_constraint("fk_request_logs_project_id_projects", "request_logs", type_="foreignkey")
    op.drop_constraint("fk_request_logs_api_key_id_api_keys", "request_logs", type_="foreignkey")
    op.drop_index("ix_request_logs_key_fingerprint", table_name="request_logs")
    op.drop_column("request_logs", "degraded")
    op.drop_column("request_logs", "project_id")
    op.drop_column("request_logs", "key_fingerprint")
    op.drop_column("request_logs", "api_key_id")

    op.drop_constraint("fk_api_keys_rotated_to_id_api_keys", "api_keys", type_="foreignkey")
    op.drop_constraint("fk_api_keys_project_id_projects", "api_keys", type_="foreignkey")
    op.drop_index("ix_api_keys_project_id", table_name="api_keys")
    op.drop_index("ix_api_keys_key_fingerprint", table_name="api_keys")
    op.drop_column("api_keys", "rotated_to_id")
    op.drop_column("api_keys", "grace_until")
    op.drop_column("api_keys", "rotated_at")
    op.drop_column("api_keys", "expires_at")
    op.drop_column("api_keys", "migration_status")
    op.drop_column("api_keys", "scopes")
    op.drop_column("api_keys", "project_id")
    op.drop_column("api_keys", "key_version")
    op.drop_column("api_keys", "key_fingerprint")

    op.drop_index("ix_projects_slug", table_name="projects")
    op.drop_table("projects")
