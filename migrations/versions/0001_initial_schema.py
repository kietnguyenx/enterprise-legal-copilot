"""Initial SecureDoc AI enterprise schema (users, documents, audit_sessions, hitl_feedback, user_api_keys, user_agent_skills).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-27
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("username", sa.String(64), nullable=False, unique=True, index=True),
        sa.Column("email", sa.String(128), nullable=False, unique=True),
        sa.Column("role", sa.String(32), server_default="lawyer"),
        sa.Column("avatar_url", sa.String(512), nullable=True),
        sa.Column("is_active", sa.Boolean(), server_default=sa.true()),
        sa.Column("created_at", sa.Float(), nullable=True),
    )
    op.create_table(
        "documents",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("file_name", sa.String(256), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), server_default="0"),
        sa.Column("sha256_hash", sa.String(64), index=True),
        sa.Column("content_snippet", sa.Text(), nullable=True),
        sa.Column("pii_summary", sa.JSON(), nullable=True),
        sa.Column("uploaded_at", sa.Float(), nullable=True),
    )
    op.create_table(
        "audit_sessions",
        sa.Column("id", sa.String(32), primary_key=True, index=True),
        sa.Column("owner_id", sa.String(128), nullable=True, index=True),
        sa.Column("title", sa.String(256), nullable=False),
        sa.Column("file_name", sa.String(256), nullable=True),
        sa.Column("file_size", sa.String(32), nullable=True),
        sa.Column("risk_score", sa.Integer(), server_default="0"),
        sa.Column("risk_level", sa.String(32), server_default="LOW RISK"),
        sa.Column("doc_context", sa.Text(), nullable=True),
        sa.Column("pinned", sa.Boolean(), server_default=sa.false()),
        sa.Column("project", sa.String(80), server_default=""),
        sa.Column("audit_data", sa.JSON(), nullable=True),
        sa.Column("pii_vault", sa.JSON(), nullable=True),
        sa.Column("messages", sa.JSON(), nullable=True),
        sa.Column("updated_at", sa.Float(), index=True),
        sa.Column("created_at", sa.Float(), nullable=True),
    )
    op.create_table(
        "hitl_feedback",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.String(32), sa.ForeignKey("audit_sessions.id"), nullable=False, index=True),
        sa.Column("message_index", sa.Integer(), server_default="-1"),
        sa.Column("rating", sa.String(16), nullable=False),
        sa.Column("user_correction", sa.Text(), nullable=True),
        sa.Column("ai_original_text", sa.Text(), nullable=True),
        sa.Column("created_at", sa.Float(), nullable=True),
    )
    op.create_table(
        "user_api_keys",
        sa.Column("id", sa.String(32), primary_key=True, index=True),
        sa.Column("owner_id", sa.String(128), nullable=False, index=True),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("model_id", sa.String(128), nullable=False),
        sa.Column("base_url", sa.String(256), server_default=""),
        sa.Column("encrypted_key", sa.Text(), nullable=False),
        sa.Column("key_masked", sa.String(64), nullable=False),
        sa.Column("created_at", sa.Float(), index=True),
    )
    op.create_table(
        "user_agent_skills",
        sa.Column("id", sa.String(32), primary_key=True, index=True),
        sa.Column("owner_id", sa.String(128), nullable=False, index=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("file_ext", sa.String(16), nullable=False, server_default="MD"),
        sa.Column("size_bytes", sa.Integer(), server_default="0"),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default=sa.true()),
        sa.Column("created_at", sa.Float(), index=True),
    )


def downgrade() -> None:
    op.drop_table("user_agent_skills")
    op.drop_table("user_api_keys")
    op.drop_table("hitl_feedback")
    op.drop_table("audit_sessions")
    op.drop_table("documents")
    op.drop_table("users")
