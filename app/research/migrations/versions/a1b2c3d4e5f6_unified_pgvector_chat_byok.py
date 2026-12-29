"""unified pgvector chat byok

Revision ID: a1b2c3d4e5f6
Revises: 7ee2346c2dce
Create Date: 2026-12-29 05:25:00.000000

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from app.research.store import EmbeddingVector, UTCDateTime

# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: str | Sequence[str] | None = "7ee2346c2dce"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    with op.batch_alter_table("research_workspaces", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "is_default_library",
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            )
        )

    with op.batch_alter_table("research_sources", schema=None) as batch_op:
        batch_op.add_column(sa.Column("storage_key", sa.String(length=1000), nullable=True))
        batch_op.add_column(
            sa.Column(
                "ingestion_status",
                sa.String(length=40),
                nullable=False,
                server_default="completed",
            )
        )
        batch_op.add_column(
            sa.Column(
                "chunk_count",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )
        batch_op.add_column(sa.Column("error_detail", sa.Text(), nullable=True))

    with op.batch_alter_table("research_evidence", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "chunk_index",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )
        batch_op.add_column(
            sa.Column("embedding", EmbeddingVector(dimension=768), nullable=True)
        )

    with op.batch_alter_table("research_runs", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "sub_questions",
                sa.JSON(),
                nullable=False,
                server_default="[]",
            )
        )
        batch_op.add_column(
            sa.Column(
                "reflection_rounds",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )
        batch_op.add_column(sa.Column("encrypted_byok", sa.Text(), nullable=True))

    with op.batch_alter_table("research_paper_drafts", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "version",
                sa.Integer(),
                nullable=False,
                server_default="1",
            )
        )
        batch_op.add_column(
            sa.Column("updated_at", UTCDateTime(timezone=True), nullable=True)
        )

    op.execute(
        "UPDATE research_paper_drafts SET updated_at = created_at WHERE updated_at IS NULL"
    )
    with op.batch_alter_table("research_paper_drafts", schema=None) as batch_op:
        batch_op.alter_column(
            "updated_at",
            existing_type=UTCDateTime(timezone=True),
            nullable=False,
        )

    op.create_table(
        "research_embedding_cache",
        sa.Column("text_sha256", sa.String(length=64), nullable=False),
        sa.Column("model_name", sa.String(length=200), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("embedding", EmbeddingVector(dimension=768), nullable=False),
        sa.Column("created_at", UTCDateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("text_sha256"),
    )

    op.create_table(
        "research_pdf_jobs",
        sa.Column("job_id", sa.String(length=36), nullable=False),
        sa.Column("owner_sub", sa.String(length=255), nullable=False),
        sa.Column("workspace_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("filename", sa.String(length=1000), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("chunks", sa.Integer(), nullable=True),
        sa.Column("error_detail", sa.Text(), nullable=True),
        sa.Column("semantic_chunking", sa.Boolean(), nullable=True),
        sa.Column("analyze_visuals", sa.Boolean(), nullable=False),
        sa.Column("encrypted_byok", sa.Text(), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("available_at", UTCDateTime(timezone=True), nullable=False),
        sa.Column("lease_owner", sa.String(length=200), nullable=True),
        sa.Column("lease_expires_at", UTCDateTime(timezone=True), nullable=True),
        sa.Column("created_at", UTCDateTime(timezone=True), nullable=False),
        sa.Column("updated_at", UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["research_sources.source_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["research_workspaces.workspace_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("job_id"),
    )
    with op.batch_alter_table("research_pdf_jobs", schema=None) as batch_op:
        batch_op.create_index(
            "ix_research_pdf_job_claim",
            ["status", "available_at", "lease_expires_at"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_research_pdf_jobs_owner_sub"),
            ["owner_sub"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_research_pdf_jobs_source_id"),
            ["source_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_research_pdf_jobs_workspace_id"),
            ["workspace_id"],
            unique=False,
        )

    op.create_table(
        "research_chat_threads",
        sa.Column("thread_id", sa.String(length=36), nullable=False),
        sa.Column("workspace_id", sa.String(length=36), nullable=False),
        sa.Column("owner_sub", sa.String(length=255), nullable=False),
        sa.Column("title", sa.String(length=300), nullable=False),
        sa.Column("source_ids", sa.JSON(), nullable=False),
        sa.Column("message_count", sa.Integer(), nullable=False),
        sa.Column("created_at", UTCDateTime(timezone=True), nullable=False),
        sa.Column("updated_at", UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["research_workspaces.workspace_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("thread_id"),
    )
    with op.batch_alter_table("research_chat_threads", schema=None) as batch_op:
        batch_op.create_index(
            "ix_research_chat_thread_workspace",
            ["workspace_id", "updated_at"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_research_chat_threads_owner_sub"),
            ["owner_sub"],
            unique=False,
        )

    op.create_table(
        "research_chat_messages",
        sa.Column("message_id", sa.String(length=36), nullable=False),
        sa.Column("thread_id", sa.String(length=36), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("role", sa.String(length=20), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("citations", sa.JSON(), nullable=False),
        sa.Column("evidence_ids", sa.JSON(), nullable=False),
        sa.Column("provider_used", sa.String(length=100), nullable=True),
        sa.Column("model_used", sa.String(length=200), nullable=True),
        sa.Column("created_at", UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["thread_id"],
            ["research_chat_threads.thread_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("message_id"),
    )
    with op.batch_alter_table("research_chat_messages", schema=None) as batch_op:
        batch_op.create_index(
            "ix_research_chat_msg_thread_seq",
            ["thread_id", "seq"],
            unique=False,
        )

    op.create_table(
        "research_user_api_keys",
        sa.Column("key_id", sa.String(length=36), nullable=False),
        sa.Column("owner_sub", sa.String(length=255), nullable=False),
        sa.Column("provider", sa.String(length=40), nullable=False),
        sa.Column("key_sha256", sa.String(length=64), nullable=False),
        sa.Column("encrypted_key", sa.Text(), nullable=False),
        sa.Column("masked_key", sa.String(length=64), nullable=False),
        sa.Column("label", sa.String(length=120), nullable=True),
        sa.Column("base_url", sa.String(length=500), nullable=True),
        sa.Column("default_model", sa.String(length=200), nullable=True),
        sa.Column("rpm_limit", sa.Integer(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", UTCDateTime(timezone=True), nullable=False),
        sa.Column("last_used_at", UTCDateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("key_id"),
        sa.UniqueConstraint(
            "owner_sub",
            "provider",
            "key_sha256",
            name="uq_research_user_api_key_digest",
        ),
    )
    with op.batch_alter_table("research_user_api_keys", schema=None) as batch_op:
        batch_op.create_index(
            "ix_research_user_api_keys_owner_provider",
            ["owner_sub", "provider"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_research_user_api_keys_owner_sub"),
            ["owner_sub"],
            unique=False,
        )

    op.create_table(
        "research_user_byok_settings",
        sa.Column("owner_sub", sa.String(length=255), nullable=False),
        sa.Column("strict_byok", sa.Boolean(), nullable=False),
        sa.Column("preferred_provider", sa.String(length=40), nullable=True),
        sa.Column("updated_at", UTCDateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("owner_sub"),
    )

    if bind.dialect.name == "postgresql":
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_research_evidence_embedding_hnsw "
            "ON research_evidence USING hnsw (embedding vector_cosine_ops)"
        )
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_research_evidence_fts_gin "
            "ON research_evidence USING gin "
            "(to_tsvector('english', coalesce(section, '') || ' ' || text))"
        )


def downgrade() -> None:
    """Downgrade schema."""
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS ix_research_evidence_fts_gin")
        op.execute("DROP INDEX IF EXISTS ix_research_evidence_embedding_hnsw")

    op.drop_table("research_user_byok_settings")

    with op.batch_alter_table("research_user_api_keys", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_research_user_api_keys_owner_sub"))
        batch_op.drop_index("ix_research_user_api_keys_owner_provider")
    op.drop_table("research_user_api_keys")

    with op.batch_alter_table("research_chat_messages", schema=None) as batch_op:
        batch_op.drop_index("ix_research_chat_msg_thread_seq")
    op.drop_table("research_chat_messages")

    with op.batch_alter_table("research_chat_threads", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_research_chat_threads_owner_sub"))
        batch_op.drop_index("ix_research_chat_thread_workspace")
    op.drop_table("research_chat_threads")

    with op.batch_alter_table("research_pdf_jobs", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_research_pdf_jobs_workspace_id"))
        batch_op.drop_index(batch_op.f("ix_research_pdf_jobs_source_id"))
        batch_op.drop_index(batch_op.f("ix_research_pdf_jobs_owner_sub"))
        batch_op.drop_index("ix_research_pdf_job_claim")
    op.drop_table("research_pdf_jobs")

    op.drop_table("research_embedding_cache")

    with op.batch_alter_table("research_paper_drafts", schema=None) as batch_op:
        batch_op.drop_column("updated_at")
        batch_op.drop_column("version")

    with op.batch_alter_table("research_runs", schema=None) as batch_op:
        batch_op.drop_column("encrypted_byok")
        batch_op.drop_column("reflection_rounds")
        batch_op.drop_column("sub_questions")

    with op.batch_alter_table("research_evidence", schema=None) as batch_op:
        batch_op.drop_column("embedding")
        batch_op.drop_column("chunk_index")

    with op.batch_alter_table("research_sources", schema=None) as batch_op:
        batch_op.drop_column("error_detail")
        batch_op.drop_column("chunk_count")
        batch_op.drop_column("ingestion_status")
        batch_op.drop_column("storage_key")

    with op.batch_alter_table("research_workspaces", schema=None) as batch_op:
        batch_op.drop_column("is_default_library")
