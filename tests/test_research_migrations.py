from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from app.core.config import get_settings
from app.operations import bootstrap_postgres


def test_research_migrations_upgrade_check_and_downgrade_sqlite(
    tmp_path: Path,
    monkeypatch,
):
    database_url = f"sqlite:///{tmp_path / 'migration-test.db'}"
    monkeypatch.setenv("RESEARCH_DATABASE_URL", database_url)
    get_settings.cache_clear()
    alembic_config = Config("alembic.ini")

    try:
        # Step 1: Migrate up to 7ee2346c2dce and seed pre-existing rows to test data backfill
        command.upgrade(alembic_config, "7ee2346c2dce")
        engine = create_engine(database_url)
        ws_id = str(uuid4())
        run_id = str(uuid4())
        draft_id = str(uuid4())
        now_iso = datetime.now(UTC).isoformat()
        try:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO research_workspaces (workspace_id, owner_sub, title, created_at) "
                        "VALUES (:wid, 'u1', 'Legacy WS', :ts)"
                    ),
                    {"wid": ws_id, "ts": now_iso},
                )
                conn.execute(
                    text(
                        "INSERT INTO research_runs "
                        "(run_id, workspace_id, owner_sub, question, max_sources, max_tool_calls, "
                        "max_runtime_seconds, status, created_at, updated_at) "
                        "VALUES (:rid, :wid, 'u1', 'Legacy question?', 10, 10, 300, 'completed', :ts, :ts)"
                    ),
                    {"rid": run_id, "wid": ws_id, "ts": now_iso},
                )
                conn.execute(
                    text(
                        "INSERT INTO research_paper_drafts "
                        "(draft_id, workspace_id, run_id, title, output_format, sections, claims, "
                        "review_status, created_at) "
                        "VALUES (:did, :wid, :rid, 'Legacy Draft', 'markdown', '[]', '[]', 'needs_review', :ts)"
                    ),
                    {"did": draft_id, "wid": ws_id, "rid": run_id, "ts": now_iso},
                )
        finally:
            engine.dispose()

        # Step 2: Upgrade to head (a1b2c3d4e5f6) and verify idempotency + alembic check
        command.upgrade(alembic_config, "head")
        command.upgrade(alembic_config, "head")
        command.check(alembic_config)

        engine = create_engine(database_url)
        try:
            tables = set(inspect(engine).get_table_names())
            assert {
                "research_workspaces",
                "research_sources",
                "research_evidence",
                "research_embedding_cache",
                "research_pdf_jobs",
                "research_runs",
                "research_run_events",
                "research_run_evidence",
                "research_jobs",
                "research_paper_drafts",
                "research_chat_threads",
                "research_chat_messages",
                "research_user_api_keys",
                "research_user_byok_settings",
                "alembic_version",
            }.issubset(tables)

            source_columns = {
                column["name"] for column in inspect(engine).get_columns("research_sources")
            }
            assert {
                "provider",
                "external_id",
                "open_access_url",
                "storage_key",
                "ingestion_status",
                "chunk_count",
                "error_detail",
            }.issubset(source_columns)

            evidence_columns = {
                column["name"] for column in inspect(engine).get_columns("research_evidence")
            }
            assert {"chunk_index", "embedding"}.issubset(evidence_columns)

            unique_source_indexes = {
                index["name"]
                for index in inspect(engine).get_indexes("research_sources")
                if index["unique"]
            }
            assert {
                "uq_research_source_workspace_doi",
                "uq_research_source_workspace_url",
                "uq_research_source_workspace_hash",
            }.issubset(unique_source_indexes)

            with engine.connect() as conn:
                draft_row = conn.execute(
                    text(
                        "SELECT version, updated_at FROM research_paper_drafts WHERE draft_id = :did"
                    ),
                    {"did": draft_id},
                ).one()
                assert draft_row[0] == 1
                assert draft_row[1] is not None
        finally:
            engine.dispose()

        command.downgrade(alembic_config, "base")
        engine = create_engine(database_url)
        try:
            assert inspect(engine).get_table_names() == ["alembic_version"]
        finally:
            engine.dispose()
    finally:
        get_settings.cache_clear()


def test_postgresql_offline_migration_emits_pgvector_and_gin_ddl(monkeypatch, capsys):
    monkeypatch.setenv(
        "RESEARCH_DATABASE_URL",
        "postgresql+psycopg://migrator:secret@db.synqra.internal:5432/synqra",
    )
    get_settings.cache_clear()
    alembic_config = Config("alembic.ini")

    try:
        command.upgrade(alembic_config, "7ee2346c2dce:a1b2c3d4e5f6", sql=True)
        sql_output = capsys.readouterr().out
        assert "CREATE EXTENSION IF NOT EXISTS vector" in sql_output
        assert "VECTOR(768)" in sql_output
        assert "ix_research_evidence_embedding_hnsw" in sql_output
        assert "USING hnsw (embedding vector_cosine_ops)" in sql_output
        assert "ix_research_evidence_fts_gin" in sql_output
        assert "USING gin (to_tsvector('english'" in sql_output
    finally:
        get_settings.cache_clear()


def test_bootstrap_postgres_enables_pgvector_extension(monkeypatch):
    executed_statements: list[str] = []
    upgraded_revisions: list[str] = []

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, statement, params=None):
            executed_statements.append(str(statement))

        def fetchone(self):
            return None

    class _FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _FakeCursor()

    monkeypatch.setenv(
        "POSTGRES_ADMIN_URL",
        "postgresql://postgres:adminpass@db.example:5432/research",
    )
    monkeypatch.setenv(
        "MIGRATION_DATABASE_URL",
        "postgresql://migrator:migpass@db.example:5432/research",
    )
    monkeypatch.setenv(
        "RESEARCH_DATABASE_URL",
        "postgresql://appuser:apppass@db.example:5432/research",
    )
    monkeypatch.setattr(
        bootstrap_postgres.psycopg,
        "connect",
        lambda *_args, **_kwargs: _FakeConnection(),
    )
    monkeypatch.setattr(
        bootstrap_postgres.command,
        "upgrade",
        lambda _cfg, rev: upgraded_revisions.append(rev),
    )

    bootstrap_postgres.bootstrap()
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in stmt for stmt in executed_statements)
    assert upgraded_revisions == ["head"]
