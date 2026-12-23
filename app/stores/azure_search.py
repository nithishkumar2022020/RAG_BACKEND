from uuid import UUID

from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    HnswParameters,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
    VectorSearch,
    VectorSearchAlgorithmMetric,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery

from app.core.config import Settings

VECTOR_PROFILE = "vector-profile"
VECTOR_FIELD = "vector"


class AzureAISearchStore:
    def __init__(self, settings: Settings, index_name: str, research: bool = False) -> None:
        self.settings = settings
        self.index_name = index_name
        self.research = research
        if not settings.azure_ai_search_endpoint:
            raise ValueError("AZURE_AI_SEARCH_ENDPOINT is required")
        if settings.azure_ai_search_use_managed_identity:
            from azure.identity import DefaultAzureCredential

            self.credential = DefaultAzureCredential()
        else:
            if not settings.azure_ai_search_api_key:
                raise ValueError("AZURE_AI_SEARCH_API_KEY is required")
            self.credential = AzureKeyCredential(settings.azure_ai_search_api_key)
        self.index_client = SearchIndexClient(
            endpoint=settings.azure_ai_search_endpoint,
            credential=self.credential,
        )
        self.client = SearchClient(
            endpoint=settings.azure_ai_search_endpoint,
            index_name=index_name,
            credential=self.credential,
        )
        self.ready = False

    def ensure_collection(self) -> None:
        if self.ready:
            return
        try:
            index = self.index_client.get_index(self.index_name)
        except ResourceNotFoundError:
            if not self.settings.azure_ai_search_create_indexes:
                raise RuntimeError(
                    f"Azure AI Search index '{self.index_name}' does not exist"
                )
            try:
                index = self.index_client.create_index(self._build_index())
            except ResourceExistsError:
                index = self.index_client.get_index(self.index_name)
        vector = next((field for field in index.fields if field.name == VECTOR_FIELD), None)
        if vector is None or vector.vector_search_dimensions != self.settings.embedding_dimension:
            raise RuntimeError(
                f"Azure AI Search index '{self.index_name}' has an incompatible vector schema; "
                "configure a fresh index and re-index documents."
            )
        self.ready = True

    def insert(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Chunk and vector counts must match")
        if not chunks:
            return
        self.ensure_collection()
        documents = [
            {**chunk, VECTOR_FIELD: vector}
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._upload(documents)

    def search(
        self,
        vector: list[float],
        limit: int,
        document_id: str | None = None,
        document_ids: list[str] | None = None,
        owner_id: str | None = None,
    ) -> list[dict]:
        self.ensure_collection()
        result = self.client.search(
            search_text=None,
            vector_queries=[
                VectorizedQuery(
                    vector=vector,
                    k_nearest_neighbors=limit,
                    fields=VECTOR_FIELD,
                )
            ],
            vector_filter_mode="preFilter",
            filter=self._document_filter(document_id, document_ids, owner_id),
            select=["id", "document_id", "filename", "page", "chunk_index", "text"],
            top=limit,
        )
        return [dict(item) for item in result]

    def all_chunks(
        self,
        document_id: str | None = None,
        document_ids: list[str] | None = None,
        owner_id: str | None = None,
    ) -> list[dict]:
        self.ensure_collection()
        filters = self._document_filter(document_id, document_ids, owner_id)
        output = []
        for skip in range(0, 10_000, 1000):
            page = list(
                self.client.search(
                    search_text="*",
                    filter=filters,
                    select=["id", "document_id", "filename", "page", "chunk_index", "text"],
                    top=1000,
                    skip=skip,
                )
            )
            output.extend(dict(item) for item in page)
            if len(page) < 1000:
                break
        return output

    def get_all_chunks(self, document_id: str, owner_id: str | None = None) -> list[dict]:
        return self.all_chunks(document_id=document_id, owner_id=owner_id)

    def upsert_evidence(
        self,
        workspace_id: UUID,
        spans: list[dict[str, str]],
        vectors: list[list[float]],
    ) -> None:
        if len(spans) != len(vectors):
            raise ValueError("Evidence and vector counts must match")
        if not spans:
            return
        self.ensure_collection()
        self._upload(
            [
                {
                    **span,
                    "workspace_id": str(workspace_id),
                    VECTOR_FIELD: vector,
                }
                for span, vector in zip(spans, vectors, strict=True)
            ]
        )

    def missing_evidence_ids(self, evidence_ids: list[UUID]) -> set[UUID]:
        if not evidence_ids:
            return set()
        self.ensure_collection()
        found = set()
        for evidence_id in evidence_ids:
            try:
                self.client.get_document(key=str(evidence_id), selected_fields=["id"])
                found.add(evidence_id)
            except ResourceNotFoundError:
                continue
        return set(evidence_ids) - found

    def search_evidence(
        self,
        workspace_id: UUID,
        vector: list[float],
        limit: int,
    ) -> list[UUID]:
        if limit <= 0:
            raise ValueError("Research vector search limit must be positive")
        self.ensure_collection()
        result = self.client.search(
            search_text=None,
            vector_queries=[
                VectorizedQuery(
                    vector=vector,
                    k_nearest_neighbors=limit,
                    fields=VECTOR_FIELD,
                )
            ],
            vector_filter_mode="preFilter",
            filter=f"workspace_id eq '{workspace_id}'",
            select=["id"],
            top=limit,
        )
        return [UUID(item["id"]) for item in result]

    def close(self) -> None:
        self.client.close()
        self.index_client.close()
        if self.settings.azure_ai_search_use_managed_identity:
            self.credential.close()

    def _upload(self, documents: list[dict]) -> None:
        results = self.client.upload_documents(documents)
        failures = [result.key for result in results if not result.succeeded]
        if failures:
            raise RuntimeError(
                f"Azure AI Search failed to index {len(failures)} document(s)"
            )

    def _build_index(self) -> SearchIndex:
        fields = [
            SimpleField(
                name="id",
                type=SearchFieldDataType.String,
                key=True,
                filterable=True,
            ),
            SearchableField(name="text", type=SearchFieldDataType.String),
            SearchField(
                name=VECTOR_FIELD,
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=self.settings.embedding_dimension,
                vector_search_profile_name=VECTOR_PROFILE,
            ),
        ]
        if self.research:
            fields.extend(
                [
                    SimpleField(
                        name="workspace_id",
                        type=SearchFieldDataType.String,
                        filterable=True,
                    ),
                    SimpleField(
                        name="source_id",
                        type=SearchFieldDataType.String,
                        filterable=True,
                    ),
                ]
            )
        else:
            fields.extend(
                [
                    SimpleField(
                        name="document_id",
                        type=SearchFieldDataType.String,
                        filterable=True,
                    ),
                    SimpleField(
                        name="filename",
                        type=SearchFieldDataType.String,
                        filterable=True,
                    ),
                    SimpleField(
                        name="page",
                        type=SearchFieldDataType.Int32,
                        filterable=True,
                        sortable=True,
                    ),
                    SimpleField(
                        name="chunk_index",
                        type=SearchFieldDataType.Int32,
                        filterable=True,
                        sortable=True,
                    ),
                    SimpleField(
                        name="owner_id",
                        type=SearchFieldDataType.String,
                        filterable=True,
                    ),
                ]
            )
        return SearchIndex(
            name=self.index_name,
            fields=fields,
            vector_search=VectorSearch(
                algorithms=[
                    HnswAlgorithmConfiguration(
                        name="hnsw-config",
                        parameters=HnswParameters(
                            metric=VectorSearchAlgorithmMetric.COSINE,
                        ),
                    )
                ],
                profiles=[
                    VectorSearchProfile(
                        name=VECTOR_PROFILE,
                        algorithm_configuration_name="hnsw-config",
                    )
                ],
            ),
        )

    @staticmethod
    def _document_filter(
        document_id: str | None,
        document_ids: list[str] | None,
        owner_id: str | None,
    ) -> str | None:
        ids = []
        if document_id:
            ids.append(document_id)
        if document_ids:
            ids.extend(item for item in document_ids if item and item not in ids)
        filters = []
        if ids:
            values = ", ".join(f"'{AzureAISearchStore._odata_quote(item)}'" for item in ids)
            filters.append(f"document_id in ({values})")
        if owner_id is not None:
            safe_owner = AzureAISearchStore._odata_quote(owner_id)
            filters.append(f"owner_id eq '{safe_owner}'")
        return " and ".join(filters) or None

    @staticmethod
    def _odata_quote(value: str) -> str:
        return value.replace("'", "''")


class AzureAIResearchStore(AzureAISearchStore):
    def __init__(self, settings: Settings) -> None:
        super().__init__(
            settings,
            index_name=settings.azure_ai_search_research_index,
            research=True,
        )

    def search(
        self,
        workspace_id: UUID,
        vector: list[float],
        limit: int,
    ) -> list[UUID]:
        return self.search_evidence(workspace_id, vector, limit)
