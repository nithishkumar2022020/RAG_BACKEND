from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from app.core.config import get_settings


def test_research_migrations_upgrade_and_downgrade_sqlite(tmp_path: Path, monkeypatch):
    database_url = f"sqlite:///{tmp_path / 'migration-test.db'}"
    monkeypatch.setenv("RESEARCH_DATABASE_URL", database_url)
    get_settings.cache_clear()
    alembic_config = Config("alembic.ini")

    try:
        command.upgrade(alembic_config, "head")
        command.upgrade(alembic_config, "head")
        engine = create_engine(database_url)
        try:
            tables = set(inspect(engine).get_table_names())
            assert {
                "research_workspaces",
                "research_sources",
                "research_evidence",
                "research_runs",
                "research_run_events",
                "research_run_evidence",
                "research_jobs",
                "research_paper_drafts",
                "alembic_version",
            }.issubset(tables)
            source_columns = {
                column["name"] for column in inspect(engine).get_columns("research_sources")
            }
            assert {"provider", "external_id", "open_access_url"}.issubset(source_columns)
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
