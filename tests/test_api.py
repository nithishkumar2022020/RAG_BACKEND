from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

import pytest
from botocore.exceptions import ClientError as BotocoreClientError
from fastapi.testclient import TestClient
from google.genai.errors import ClientError
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from app.core.config import Settings, get_settings
from app.main import app, get_rag_service
from app.research.dependencies import get_research_repository, get_worker_dispatcher
from app.research.store import ResearchRepository
from app.services.job_trigger import WorkerJobDispatcher
from app.services.llm_orchestrator import (
    LLMOrchestrator,
    LLMQuotaExhaustedError,
    RawProviderResult,
)
from app.services.pdf_ingestion import validate_pdf_upload
from app.services.rag import RagService
from app.stores.document_storage import R2DocumentStorage, create_document_storage


def _make_pdf_bytes(
    text: str | None = "searchable text",
    *,
    embed_image: bool = False,
) -> bytes:
    """Generate valid PDF bytes using pypdf.PdfWriter + optional PIL raster image."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)

    if text:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    if embed_image:
        image = Image.new("RGB", (64, 48), color=(24, 112, 196))
        img_pdf = BytesIO()
        image.save(img_pdf, format="PDF")
        img_page = PdfReader(BytesIO(img_pdf.getvalue())).pages[0]
        page.merge_page(img_page)

    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def wait_for_ingestion(client: TestClient, job_id: str) -> dict:
    deadline = monotonic() + 5
    while monotonic() < deadline:
        response = client.get(f"/documents/{job_id}")
        assert response.status_code == 200
        job = response.json()
        if job["status"] in {"completed", "failed"}:
            return job
        sleep(0.01)
    raise AssertionError(f"Ingestion job {job_id} did not finish in time")


def test_health_endpoint_returns_ok():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_question_response_has_stable_citation_shape():
    class FakeRagService:
        def answer(
            self,
            question: str,
            document_id: str | None = None,
            document_ids: list[str] | None = None,
        ) -> dict:
            return {
                "answer": "A grounded answer [notes.pdf, p. 2].",
                "citations": [
                    {"document_id": "doc-1", "filename": "notes.pdf", "page": 2}
                ],
            }

    app.dependency_overrides[get_rag_service] = FakeRagService
    try:
        response = TestClient(app).post("/questions", json={"question": "What happened?"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["citations"] == [
        {"document_id": "doc-1", "filename": "notes.pdf", "page": 2}
    ]


def test_streaming_question_emits_answer_chunks_then_citations():
    class FakeRagService:
        def stream_answer(
            self,
            question: str,
            document_id: str | None = None,
            document_ids: list[str] | None = None,
        ):
            assert question == "What happened?"
            assert document_id == "doc-1"
            yield "answer_chunk", {"text": "A grounded "}
            yield "answer_chunk", {"text": "answer."}
            yield "citations", {
                "citations": [
                    {"document_id": "doc-1", "filename": "notes.pdf", "page": 2}
                ]
            }

    app.dependency_overrides[get_rag_service] = FakeRagService
    try:
        response = TestClient(app).post(
            "/questions/stream",
            json={"question": "What happened?", "document_id": "doc-1"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert 'event: answer_chunk\ndata: {"text": "A grounded "}' in response.text
    assert 'event: answer_chunk\ndata: {"text": "answer."}' in response.text
    assert 'event: citations\ndata: {"citations": [{"document_id": "doc-1"' in response.text


def test_question_and_stream_failure_shield_internal_secrets_with_503():
    secret_leak = "sk-live-super-secret-provider-token-999"

    class FailingRagService:
        def answer(self, question: str, **kwargs) -> dict:
            raise RuntimeError(f"upstream crashed using {secret_leak}")

        def stream_answer(self, question: str, **kwargs):
            raise RuntimeError(f"stream crashed using {secret_leak}")

    app.dependency_overrides[get_rag_service] = FailingRagService
    try:
        client = TestClient(app)
        with patch("app.main.logger.exception") as log_exception:
            q_resp = client.post("/questions", json={"question": "What happened?"})
            s_resp = client.post("/questions/stream", json={"question": "What happened?"})
    finally:
        app.dependency_overrides.clear()

    for resp in (q_resp, s_resp):
        assert resp.status_code == 503
        assert resp.json()["detail"] == (
            "Question answering failed; check AI provider and database connectivity"
        )
        assert secret_leak not in resp.text
    assert log_exception.call_count == 2


@pytest.mark.parametrize(
    ("raised_error", "expected_retry_after"),
    [
        (
            LLMQuotaExhaustedError(
                "slot gemini:key-secret-123 exhausted",
                retry_after_seconds=14.2,
            ),
            "14",
        ),
        (
            ClientError(429, {"error": {"message": "provider quota secret details"}}),
            None,
        ),
    ],
)
def test_question_and_stream_quota_errors_return_429_without_provider_details(
    raised_error: Exception,
    expected_retry_after: str | None,
):
    class QuotaLimitedRagService:
        def answer(self, question: str, **kwargs) -> dict:
            raise raised_error

        def stream_answer(self, question: str, **kwargs):
            raise raised_error

    app.dependency_overrides[get_rag_service] = QuotaLimitedRagService
    try:
        client = TestClient(app)
        q_resp = client.post("/questions", json={"question": "What happened?"})
        s_resp = client.post("/questions/stream", json={"question": "What happened?"})
    finally:
        app.dependency_overrides.clear()

    for resp in (q_resp, s_resp):
        assert resp.status_code == 429
        assert "quota exhausted" in resp.json()["detail"]
        assert "secret" not in resp.text
        if expected_retry_after is not None:
            assert resp.headers.get("retry-after") == expected_retry_after


def test_streaming_mid_flight_errors_emit_sanitized_sse_error_event():
    class MidStreamFailureRag:
        def stream_answer(self, question: str, **kwargs):
            def _gen():
                yield "answer_chunk", {"text": "Partial "}
                raise RuntimeError("mid-stream secret AIzaLeak999")

            return _gen()

    app.dependency_overrides[get_rag_service] = MidStreamFailureRag
    try:
        resp = TestClient(app).post("/questions/stream", json={"question": "Explain"})
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert 'event: answer_chunk\ndata: {"text": "Partial "}' in resp.text
    assert 'event: error\ndata: {"detail": "Question answering failed"}' in resp.text
    assert "AIzaLeak999" not in resp.text


def test_pdf_upload_rejects_invalid_extension_and_oversized_payload():
    settings = Settings(
        max_upload_bytes=64,
        document_storage_backend="local",
        _env_file=None,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        bad_ext = client.post(
            "/documents",
            files={"file": ("notes.txt", b"plain text", "text/plain")},
        )
        assert bad_ext.status_code == 422
        assert bad_ext.json()["detail"] == "Only PDF files are supported"

        too_large = client.post(
            "/documents",
            files={"file": ("large.pdf", b"%PDF-" + (b"0" * 100), "application/pdf")},
        )
        assert too_large.status_code == 422
        assert "64-byte upload limit" in too_large.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_durable_pdf_upload_queued_to_completed_via_unified_repository(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'legacy-durable.db'}"
    repository = ResearchRepository(db_url)
    repository.create_schema()
    settings = Settings(
        _env_file=None,
        research_database_url=db_url,
        data_dir=tmp_path / "data",
        document_storage_backend="local",
        worker_dispatch_mode="manual_only",
        gemini_api_key="AIzaSyTestIngestKey00000000001",
        embedding_dimension=4,
    )
    orchestrator = LLMOrchestrator(
        settings,
        provider_invoker=lambda slot, req: RawProviderResult(text="Grounded answer."),
        embedding_invoker=lambda slot, texts, task, dim: [
            [0.25, 0.25, 0.25, 0.25] for _ in texts
        ],
    )
    rag = RagService(settings, repository, orchestrator=orchestrator)
    dispatcher = WorkerJobDispatcher(settings)

    content = _make_pdf_bytes("Durable repository PDF ingestion text.")

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_repository] = lambda: repository
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[get_worker_dispatcher] = lambda: dispatcher
    try:
        with TestClient(app) as client:
            upload_resp = client.post(
                "/documents",
                files={"file": ("durable.pdf", content, "application/pdf")},
            )
            assert upload_resp.status_code == 202
            queued = upload_resp.json()
            assert queued["status"] == "queued"
            job_id = queued["job_id"]
            document_id = queued["document_id"]

            # Claim and complete queued PDF job via unified ResearchRepository + RagService
            claimed = repository.claim_next_pdf_job("test-worker-1")
            assert claimed is not None
            assert claimed["job_id"] == job_id
            stored_pdf = (tmp_path / "data" / "documents" / f"{document_id}.pdf").read_bytes()
            pages = validate_pdf_upload(
                queued["filename"],
                stored_pdf,
                settings.max_upload_bytes,
            )
            chunk_count = rag.ingest(
                document_id,
                queued["filename"],
                pages,
                owner_id=claimed["owner_sub"],
                workspace_id=claimed["workspace_id"],
            )
            repository.complete_pdf_job(
                job_id,
                "test-worker-1",
                chunks=chunk_count,
            )

            status_resp = client.get(f"/documents/{job_id}")
            assert status_resp.status_code == 200
            completed = status_resp.json()
            assert completed["status"] == "completed"
            assert completed["document_id"] == document_id
            assert completed["chunks"] >= 1
            assert (tmp_path / "data" / "documents" / f"{document_id}.pdf").is_file()

            # Verify POST /questions answers from the newly ingested unified repository source
            qa_resp = client.post(
                "/questions",
                json={"question": "What does the durable PDF say?", "document_id": document_id},
            )
            assert qa_resp.status_code == 200
            assert qa_resp.json()["answer"] == "Grounded answer."
            assert len(qa_resp.json()["citations"]) == 1
    finally:
        app.dependency_overrides.clear()
        repository.close()


def test_pdf_upload_extracts_and_stores_original_with_test_double():
    class FakeRagService:
        def ingest(
            self,
            document_id: str,
            filename: str,
            pages: list[tuple[int, str]],
            semantic_chunking: bool | None = None,
        ) -> int:
            assert filename == "notes.pdf"
            assert pages == [(1, "searchable text")]
            assert semantic_chunking is False
            return 1

    content = _make_pdf_bytes("searchable text")

    with TemporaryDirectory() as directory:
        app.dependency_overrides[get_rag_service] = FakeRagService
        app.dependency_overrides[get_settings] = lambda: Settings(
            data_dir=Path(directory),
            document_storage_backend="local",
            _env_file=None,
        )
        try:
            client = TestClient(app)
            response = client.post(
                "/documents",
                files={"file": ("notes.pdf", content, "application/pdf")},
                data={"semantic_chunking": "false"},
            )
            assert response.status_code == 202
            assert response.json()["status"] == "queued"
            job = wait_for_ingestion(client, response.json()["job_id"])
        finally:
            app.dependency_overrides.clear()

        assert job["status"] == "completed"
        assert job["chunks"] == 1
        assert len(list((Path(directory) / "documents").glob("*.pdf"))) == 1


def test_pdf_upload_accepts_semantic_chunking_and_visual_analysis():
    class VisualSemanticRagService:
        def analyze_pdf_visuals(self, content: bytes) -> list[tuple[int, str]]:
            assert content.startswith(b"%PDF-")
            return [(1, "The diagram shows a three-stage workflow.")]

        def ingest(
            self,
            document_id: str,
            filename: str,
            pages: list[tuple[int, str]],
            semantic_chunking: bool | None = None,
        ) -> int:
            assert semantic_chunking is True
            assert pages == [
                (1, "[Visual analysis]\nThe diagram shows a three-stage workflow.")
            ]
            return 1

    content = _make_pdf_bytes(text=None, embed_image=True)

    with TemporaryDirectory() as directory:
        app.dependency_overrides[get_rag_service] = VisualSemanticRagService
        app.dependency_overrides[get_settings] = lambda: Settings(
            data_dir=Path(directory),
            document_storage_backend="local",
            _env_file=None,
        )
        try:
            client = TestClient(app)
            response = client.post(
                "/documents",
                files={"file": ("scanned.pdf", content, "application/pdf")},
                data={"analyze_visuals": "true", "semantic_chunking": "true"},
            )
            assert response.status_code == 202
            job = wait_for_ingestion(client, response.json()["job_id"])
        finally:
            app.dependency_overrides.clear()

    assert job["status"] == "completed"


def test_upload_quota_and_character_limit_errors_mark_job_failed():
    class QuotaLimitedRagService:
        def ingest(
            self,
            document_id: str,
            filename: str,
            pages: list[tuple[int, str]],
            semantic_chunking: bool | None = None,
        ) -> int:
            raise LLMQuotaExhaustedError("provider quota details", retry_after_seconds=20)

    content = _make_pdf_bytes("This text exceeds four characters.")

    with TemporaryDirectory() as directory:
        app.dependency_overrides[get_rag_service] = QuotaLimitedRagService
        app.dependency_overrides[get_settings] = lambda: Settings(
            data_dir=Path(directory),
            document_storage_backend="local",
            _env_file=None,
        )
        try:
            client = TestClient(app)
            quota_resp = client.post(
                "/documents",
                files={"file": ("notes.pdf", content, "application/pdf")},
            )
            quota_job = wait_for_ingestion(client, quota_resp.json()["job_id"])
        finally:
            app.dependency_overrides.clear()

        assert quota_job["status"] == "failed"
        assert "quota exhausted" in quota_job["detail"]
        assert "provider quota details" not in quota_job["detail"]

        app.dependency_overrides[get_rag_service] = QuotaLimitedRagService
        app.dependency_overrides[get_settings] = lambda: Settings(
            data_dir=Path(directory),
            document_storage_backend="local",
            max_extracted_characters=4,
            _env_file=None,
        )
        try:
            client = TestClient(app)
            limit_resp = client.post(
                "/documents",
                files={"file": ("notes.pdf", content, "application/pdf")},
            )
            limit_job = wait_for_ingestion(client, limit_resp.json()["job_id"])
        finally:
            app.dependency_overrides.clear()

        assert limit_job["status"] == "failed"
        assert "4-character extracted-text limit" in limit_job["detail"]


def test_document_ingestion_status_returns_404_for_unknown_job():
    response = TestClient(app).get("/documents/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404
    assert response.json()["detail"] == "Document ingestion job not found"


# =========================================================================
# Cloudflare R2 Document Storage Unit Tests
# =========================================================================


def test_r2_storage_save_load_delete_and_presign_download_url():
    class FakeBody:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.closed = False

        def read(self) -> bytes:
            return self._data

        def close(self) -> None:
            self.closed = True

    class FakeS3Client:
        def __init__(self) -> None:
            self.objects: dict[tuple[str, str], bytes] = {}
            self.last_put: dict | None = None
            self.deleted: list[tuple[str, str]] = []
            self.last_presign: tuple[str, dict, int] | None = None
            self.last_body: FakeBody | None = None

        def put_object(self, **kwargs):
            self.last_put = kwargs
            self.objects[(kwargs["Bucket"], kwargs["Key"])] = kwargs["Body"]

        def get_object(self, *, Bucket: str, Key: str):
            if (Bucket, Key) not in self.objects:
                raise BotocoreClientError(
                    {"Error": {"Code": "NoSuchKey", "Message": "Not found"}},
                    "GetObject",
                )
            self.last_body = FakeBody(self.objects[(Bucket, Key)])
            return {"Body": self.last_body}

        def delete_object(self, *, Bucket: str, Key: str):
            self.deleted.append((Bucket, Key))
            self.objects.pop((Bucket, Key), None)

        def generate_presigned_url(
            self,
            ClientMethod: str,
            *,
            Params: dict,
            ExpiresIn: int,
        ) -> str:
            self.last_presign = (ClientMethod, Params, ExpiresIn)
            return f"https://r2.example.test/{Params['Key']}?expires={ExpiresIn}"

    storage = R2DocumentStorage.__new__(R2DocumentStorage)
    storage.bucket = "pdf-bucket"
    storage.prefix = "uploads"
    storage.client = FakeS3Client()

    # save
    key = storage.save("document-1", b"%PDF-1.7-content")
    assert key == "uploads/document-1.pdf"
    assert storage.client.last_put == {
        "Bucket": "pdf-bucket",
        "Key": "uploads/document-1.pdf",
        "Body": b"%PDF-1.7-content",
        "ContentType": "application/pdf",
    }

    # load
    loaded = storage.load("document-1")
    assert loaded == b"%PDF-1.7-content"
    assert storage.client.last_body is not None and storage.client.last_body.closed

    # presign_download_url
    url = storage.presign_download_url(
        "document-1",
        filename='paper"quote\n.pdf',
        expires_seconds=600,
    )
    assert url == "https://r2.example.test/uploads/document-1.pdf?expires=600"
    assert storage.client.last_presign == (
        "get_object",
        {
            "Bucket": "pdf-bucket",
            "Key": "uploads/document-1.pdf",
            "ResponseContentDisposition": 'inline; filename="paperquote.pdf"',
            "ResponseContentType": "application/pdf",
        },
        600,
    )

    # delete + load missing raises FileNotFoundError
    storage.delete("document-1")
    assert storage.client.deleted == [("pdf-bucket", "uploads/document-1.pdf")]
    with pytest.raises(FileNotFoundError, match="document-1"):
        storage.load("document-1")


def test_r2_storage_uses_cloudflare_s3_endpoint_and_requires_credentials():
    with patch("boto3.client") as client_factory:
        R2DocumentStorage(
            "account-123",
            "pdf-bucket",
            "access-key",
            "secret-key",
            prefix="",
        )

    client_factory.assert_called_once()
    args, kwargs = client_factory.call_args
    assert args == ("s3",)
    assert kwargs["endpoint_url"] == "https://account-123.r2.cloudflarestorage.com"
    assert kwargs["region_name"] == "auto"
    assert kwargs["aws_access_key_id"] == "access-key"
    assert kwargs["aws_secret_access_key"] == "secret-key"
    assert kwargs["config"].signature_version == "s3v4"
    assert kwargs["config"].s3 == {"addressing_style": "path"}

    incomplete_settings = Settings(
        document_storage_backend="r2",
        r2_account_id="account",
        r2_bucket="bucket",
        r2_access_key_id="access",
        r2_secret_access_key="",
        _env_file=None,
    )
    with pytest.raises(ValueError, match="R2_SECRET_ACCESS_KEY"):
        create_document_storage(incomplete_settings)
