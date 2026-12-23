from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from azure.core.exceptions import ResourceNotFoundError

from app.core.config import Settings
from app.stores.azure_search import AzureAIResearchStore, AzureAISearchStore


def _settings(**overrides):
    return Settings(
        azure_ai_search_endpoint="https://search.example.test",
        azure_ai_search_api_key="test-key",
        embedding_dimension=3,
        _env_file=None,
        **overrides,
    )


def test_azure_search_creates_vector_index_and_uploads_chunks():
    with (
        patch("app.stores.azure_search.SearchIndexClient") as index_client_factory,
        patch("app.stores.azure_search.SearchClient") as search_client_factory,
    ):
        store = AzureAISearchStore(_settings(), "rag-index")
        index_client_factory.return_value.get_index.side_effect = ResourceNotFoundError()
        index_client_factory.return_value.create_index.side_effect = lambda index: index
        search_client_factory.return_value.upload_documents.return_value = [
            SimpleNamespace(succeeded=True, key="chunk-1")
        ]

        store.ensure_collection()
        store.insert(
            [{"id": "chunk-1", "document_id": "doc-1", "text": "Evidence"}],
            [[0.1, 0.2, 0.3]],
        )

    index = index_client_factory.return_value.create_index.call_args.args[0]
    vector = next(field for field in index.fields if field.name == "vector")
    assert vector.vector_search_dimensions == 3
    assert any(field.name == "owner_id" for field in index.fields)
    search_client_factory.return_value.upload_documents.assert_called_once()


def test_azure_search_document_queries_scope_owner_and_escape_filter_values():
    with (
        patch("app.stores.azure_search.SearchIndexClient"),
        patch("app.stores.azure_search.SearchClient") as search_client_factory,
    ):
        store = AzureAISearchStore(_settings(), "rag-index")
        store.ready = True
        search_client_factory.return_value.search.return_value = [
            {"id": "chunk-1", "text": "Evidence"}
        ]

        result = store.search(
            [0.1, 0.2, 0.3],
            limit=1,
            document_ids=["doc-1", "doc'2"],
            owner_id="owner'1",
        )

    assert result == [{"id": "chunk-1", "text": "Evidence"}]
    search_options = search_client_factory.return_value.search.call_args.kwargs
    assert search_options["filter"] == (
        "document_id in ('doc-1', 'doc''2') and owner_id eq 'owner''1'"
    )
    assert search_options["vector_filter_mode"] == "preFilter"


def test_azure_research_search_filters_to_workspace():
    workspace_id = uuid4()
    with (
        patch("app.stores.azure_search.SearchIndexClient"),
        patch("app.stores.azure_search.SearchClient") as search_client_factory,
    ):
        store = AzureAIResearchStore(_settings())
        store.ready = True
        search_client_factory.return_value.search.return_value = [{"id": str(uuid4())}]

        store.search(workspace_id, [0.1, 0.2, 0.3], limit=4)

    assert search_client_factory.return_value.search.call_args.kwargs["filter"] == (
        f"workspace_id eq '{workspace_id}'"
    )


def test_azure_search_rejects_an_existing_index_with_wrong_embedding_dimension():
    wrong_index = SimpleNamespace(
        fields=[SimpleNamespace(name="vector", vector_search_dimensions=1536)]
    )
    with (
        patch("app.stores.azure_search.SearchIndexClient") as index_client_factory,
        patch("app.stores.azure_search.SearchClient"),
    ):
        index_client_factory.return_value.get_index.return_value = wrong_index
        store = AzureAISearchStore(_settings(), "rag-index")

        try:
            store.ensure_collection()
        except RuntimeError as error:
            assert "incompatible vector schema" in str(error)
        else:
            raise AssertionError("Expected incompatible vector index schema to fail")
