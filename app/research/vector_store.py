from uuid import UUID

from pymilvus import MilvusClient

from app.core.config import Settings


class ResearchMilvusStore:
    def __init__(self, settings: Settings) -> None:
        client_options = {"uri": settings.milvus_uri}
        if settings.milvus_token:
            client_options["token"] = settings.milvus_token
        self.client = MilvusClient(**client_options)
        self.collection = settings.research_milvus_collection
        self.dimension = settings.embedding_dimension
        self.ready = False

    def ensure_collection(self) -> None:
        if self.ready:
            return
        if not self.client.has_collection(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                dimension=self.dimension,
                primary_field_name="id",
                id_type="string",
                max_length=36,
                vector_field_name="vector",
                metric_type="COSINE",
                enable_dynamic_field=True,
            )
        description = self.client.describe_collection(self.collection)
        field_names = {field["name"] for field in description.get("fields", [])}
        if not {"id", "vector"}.issubset(field_names):
            raise RuntimeError(
                f"Research Milvus collection '{self.collection}' is incompatible; "
                "configure a new collection and re-index research evidence."
            )
        self.client.load_collection(self.collection)
        self.ready = True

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
        self.client.upsert(
            collection_name=self.collection,
            data=[
                {
                    **span,
                    "workspace_id": str(workspace_id),
                    "vector": vector,
                }
                for span, vector in zip(spans, vectors, strict=True)
            ],
        )

    def missing_evidence_ids(self, evidence_ids: list[UUID]) -> set[UUID]:
        if not evidence_ids:
            return set()
        self.ensure_collection()
        found: set[UUID] = set()
        for start in range(0, len(evidence_ids), 500):
            ids = [str(evidence_id) for evidence_id in evidence_ids[start : start + 500]]
            rows = self.client.get(
                collection_name=self.collection,
                ids=ids,
                output_fields=["workspace_id"],
            )
            found.update(UUID(row["id"]) for row in rows)
        return set(evidence_ids) - found

    def search(
        self,
        workspace_id: UUID,
        vector: list[float],
        limit: int,
    ) -> list[UUID]:
        if limit <= 0:
            raise ValueError("Research vector search limit must be positive")
        self.ensure_collection()
        workspace = str(workspace_id).replace("\\", "\\\\").replace('"', '\\"')
        results = self.client.search(
            collection_name=self.collection,
            data=[vector],
            limit=limit,
            filter=f'workspace_id == "{workspace}"',
            output_fields=["workspace_id"],
        )[0]
        return [UUID(hit["id"]) for hit in results]
