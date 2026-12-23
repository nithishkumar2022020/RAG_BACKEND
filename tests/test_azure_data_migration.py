import os
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from uuid import UUID

import pytest
from sqlalchemy import Column, Integer, MetaData, String, Table, create_engine, select

from app.operations.bootstrap_postgres import bootstrap
from app.operations.migrate_r2_to_azure_blob import migrate
from app.operations.migrate_research_database import _copy_batch
from app.operations.migrate_vector_indexes import _migrate_documents, _migrate_research
from app.operations.owner_mapping import map_owner


def _settings():
    return SimpleNamespace(
        r2_account_id="account",
        r2_bucket="source-bucket",
        r2_access_key_id="source-key",
        r2_secret_access_key="source-secret",
        r2_prefix="legacy",
        azure_storage_account_url="https://storage.example.test",
        azure_storage_container="documents",
        azure_storage_connection_string="connection",
        azure_storage_use_managed_identity=False,
        azure_storage_prefix="documents",
    )


def test_r2_migration_dry_run_counts_objects_without_copying():
    source = Mock()
    source.client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "legacy/a.pdf"}, {"Key": "legacy/b.pdf"}]}
    ]
    destination = Mock()
    destination.container.get_blob_client.side_effect = AssertionError("dry run must not write")

    with (
        patch("app.operations.migrate_r2_to_azure_blob.get_settings", return_value=_settings()),
        patch("app.operations.migrate_r2_to_azure_blob.R2DocumentStorage", return_value=source),
        patch(
            "app.operations.migrate_r2_to_azure_blob.AzureBlobDocumentStorage",
            return_value=destination,
        ),
    ):
        totals = migrate(max_objects=None, execute=False)

    assert totals == {"found": 2, "copied": 0, "skipped": 0}
    source.client.get_object.assert_not_called()


def test_r2_migration_is_idempotent_and_keeps_source_objects():
    body = Mock()
    source = Mock()
    source.client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "legacy/a.pdf"}, {"Key": "legacy/b.pdf"}]}
    ]
    source.client.get_object.return_value = {"Body": body}
    destination = Mock()
    first_blob = Mock()
    first_blob.exists.return_value = False
    second_blob = Mock()
    second_blob.exists.return_value = True
    destination.container.get_blob_client.side_effect = [first_blob, second_blob]

    with (
        patch("app.operations.migrate_r2_to_azure_blob.get_settings", return_value=_settings()),
        patch("app.operations.migrate_r2_to_azure_blob.R2DocumentStorage", return_value=source),
        patch(
            "app.operations.migrate_r2_to_azure_blob.AzureBlobDocumentStorage",
            return_value=destination,
        ),
    ):
        totals = migrate(max_objects=None, execute=True)

    assert totals == {"found": 2, "copied": 1, "skipped": 1}
    destination.container.get_blob_client.assert_any_call("documents/a.pdf")
    destination.container.get_blob_client.assert_any_call("documents/b.pdf")
    first_blob.upload_blob.assert_called_once()
    body.close.assert_called_once()
    source.client.delete_object.assert_not_called()


def test_research_database_copy_is_idempotent():
    engine = create_engine("sqlite://")
    metadata = MetaData()
    table = Table(
        "research_documents",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("title", String, nullable=False),
    )
    metadata.create_all(engine)
    rows = [{"id": 1, "title": "Research"}]

    assert _copy_batch(engine, table, rows) == 1
    assert _copy_batch(engine, table, rows) == 0
    with engine.connect() as connection:
        assert connection.execute(select(table)).mappings().all() == [
            {"id": 1, "title": "Research"}
        ]
    engine.dispose()


def test_research_vector_migration_reembeds_and_preserves_workspace_ids():
    rows = [
        {
            "id": "evidence-1",
            "workspace_id": "00000000-0000-0000-0000-000000000001",
            "source_id": "source-1",
            "text": "Evidence one",
        },
        {
            "id": "evidence-2",
            "workspace_id": "00000000-0000-0000-0000-000000000002",
            "source_id": "source-2",
            "text": "Evidence two",
        },
    ]
    iterator = Mock()
    iterator.next.side_effect = [rows, []]
    client = Mock()
    client.query_iterator.return_value = iterator
    settings = SimpleNamespace(
        research_milvus_collection="research-evidence",
        embedding_batch_size=2,
    )
    model = Mock()
    model.embed_texts.return_value = [[0.1], [0.2]]
    target = Mock()

    count = _migrate_research(
        client,
        settings,
        model,
        target,
        max_chunks=None,
        already_found=0,
    )

    assert count == 2
    assert model.embed_texts.call_args.args[0] == ["Evidence one", "Evidence two"]
    assert target.upsert_evidence.call_count == 2
    target.upsert_evidence.assert_any_call(
        workspace_id=UUID(rows[0]["workspace_id"]),
        spans=[{"id": "evidence-1", "source_id": "source-1", "text": "Evidence one"}],
        vectors=[[0.1]],
    )
    iterator.close.assert_called_once()


def test_document_vector_migration_maps_owners_before_indexing():
    rows = [
        {
            "id": "chunk-1",
            "document_id": "document-1",
            "filename": "paper.pdf",
            "page": 1,
            "chunk_index": 0,
            "text": "Chunk text",
            "owner_id": "cognito-user",
        }
    ]
    iterator = Mock()
    iterator.next.side_effect = [rows, []]
    client = Mock()
    client.query_iterator.return_value = iterator
    settings = SimpleNamespace(milvus_collection="pdf-chunks", embedding_batch_size=10)
    model = Mock()
    model.embed_texts.return_value = [[0.1]]
    target = Mock()

    count = _migrate_documents(
        client,
        settings,
        model,
        target,
        max_chunks=None,
        already_found=0,
        owner_mapping={"cognito-user": "entra-user"},
        require_owner_mapping=True,
    )

    assert count == 1
    assert rows[0]["owner_id"] == "entra-user"
    target.insert.assert_called_once_with(rows, [[0.1]])


def test_owner_mapping_requires_every_legacy_identity_during_entra_migration():
    assert map_owner("cognito-user", {"cognito-user": "entra-user"}, True) == "entra-user"
    assert map_owner(None, {}, True) is None
    with pytest.raises(ValueError, match="migration stopped safely"):
        map_owner("unmapped-user", {}, True)


def test_postgres_bootstrap_creates_app_role_then_runs_alembic(monkeypatch):
    monkeypatch.setenv(
        "POSTGRES_ADMIN_URL",
        "postgresql://admin:admin-secret@db.example.test/research",
    )
    monkeypatch.setenv(
        "RESEARCH_DATABASE_URL",
        "postgresql+psycopg://rag_app:app-secret@db.example.test/research?sslmode=require",
    )
    monkeypatch.setenv(
        "MIGRATION_DATABASE_URL",
        "postgresql+psycopg://rag_migrator:migration-secret@db.example.test/research?sslmode=require",
    )
    connection = MagicMock()
    cursor = MagicMock()
    connection.cursor.return_value.__enter__.return_value = cursor
    connection.__enter__.return_value = connection
    cursor.fetchone.return_value = None

    with (
        patch("app.operations.bootstrap_postgres.psycopg.connect", return_value=connection),
        patch("app.operations.bootstrap_postgres.command.upgrade") as upgrade,
    ):
        bootstrap()

    assert cursor.execute.call_count == 12
    upgrade.assert_called_once()
    assert (
        os.environ["RESEARCH_DATABASE_URL"]
        == "postgresql+psycopg://rag_migrator:migration-secret@db.example.test/research?sslmode=require"
    )
