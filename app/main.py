from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Annotated, Any
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from google.genai.errors import APIError, ClientError
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse

from app.core.auth import get_request_byok, require_authenticated_client
from app.core.azure_monitor import configure_azure_monitor
from app.core.config import Settings, get_settings
from app.core.crypto import encrypt_secret
from app.research.dependencies import (
    get_rag_service,
    get_research_repository,
    get_worker_dispatcher,
    notify_if_configured,
)
from app.research.models import (
    ResearchSource,
    ResearchSourceKind,
    SourceAccessLevel,
)
from app.research.routes import public_router, research_router
from app.research.store import ResearchRepository
from app.services.job_trigger import WorkerJobDispatcher
from app.services.llm_orchestrator import (
    BYOKContext,
    LLMProviderError,
    LLMQuotaExhaustedError,
)
from app.services.pdf_ingestion import validate_pdf_upload
from app.services.rag import RagService
from app.stores.document_storage import create_document_storage

logger = logging.getLogger(__name__)

# Bounded fallback executor used strictly when tests override `get_rag_service`
# with an in-memory FakeRagService test double instead of the durable RagService.
_override_executor = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="override-document-ingestion",
)
_override_jobs: dict[str, dict[str, Any]] = {}
_override_jobs_lock = Lock()


class IngestJobResponse(BaseModel):
    job_id: str
    document_id: str
    filename: str
    status: str
    chunks: int | None = None
    detail: str | None = None


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_id: str | None = None
    document_ids: list[str] | None = None


class Citation(BaseModel):
    document_id: str
    filename: str
    page: int


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]


settings = get_settings()
configure_azure_monitor(settings)
is_production = settings.app_environment == "production"

app = FastAPI(
    title="SYNQRA Scholar API",
    version="1.0.0",
    docs_url=None if is_production else "/docs",
    redoc_url=None if is_production else "/redoc",
    openapi_url=None if is_production else "/openapi.json",
)
app.include_router(public_router)
app.include_router(research_router)

LOCAL_DEV_CORS_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"
ALLOWED_CORS_HEADERS = [
    "Authorization",
    "Content-Type",
    "Accept",
    "Idempotency-Key",
    "X-SYNQRA-BYOK",
    "traceparent",
    "tracestate",
]
EXPOSED_CORS_HEADERS = [
    "Retry-After",
    "traceparent",
    "tracestate",
]

if settings.cors_allowed_origins or not is_production:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allowed_origins,
        allow_origin_regex=None if is_production else LOCAL_DEV_CORS_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=ALLOWED_CORS_HEADERS,
        expose_headers=EXPOSED_CORS_HEADERS,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _is_quota_error(error: Exception) -> bool:
    if isinstance(error, LLMQuotaExhaustedError):
        return True
    if isinstance(error, (LLMProviderError, ClientError, APIError)):
        return getattr(error, "code", None) == 429
    return False


def _resolve_legacy_byok(
    principal: dict[str, Any] | None,
    settings: Settings,
    repository: ResearchRepository,
    request_byok: dict[str, Any],
    rag: Any,
) -> BYOKContext | None:
    if not isinstance(rag, RagService):
        if request_byok and (request_byok.get("keys") or request_byok.get("strict_byok")):
            return BYOKContext(
                keys=dict(request_byok.get("keys") or {}),
                strict_byok=bool(request_byok.get("strict_byok", False)),
            )
        return None

    owner_sub = (
        str(principal["sub"]).strip()
        if principal and principal.get("sub")
        else "local-development"
    )
    resolve_fn = getattr(repository, "resolve_byok_context", None)
    if callable(resolve_fn):
        return resolve_fn(
            owner_sub,
            settings.byok_master_key,
            header_byok=request_byok,
        )
    return None


def _call_rag_qa(
    fn: Any,
    question: str,
    *,
    document_id: str | None,
    document_ids: list[str] | None,
    principal: dict[str, Any] | None,
    byok_ctx: BYOKContext | None,
) -> Any:
    kwargs: dict[str, Any] = {
        "document_id": document_id,
        "document_ids": document_ids,
    }
    sig = inspect.signature(fn)
    has_var_kw = any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )
    if principal is not None and ("owner_id" in sig.parameters or has_var_kw):
        kwargs["owner_id"] = principal["sub"]
    if byok_ctx is not None and ("byok" in sig.parameters or has_var_kw):
        kwargs["byok"] = byok_ctx
    return fn(question, **kwargs)


def _run_override_document_ingestion(
    job_id: str,
    document_id: str,
    filename: str,
    content: bytes,
    settings: Settings,
    rag: Any,
    semantic_chunking: bool | None,
    analyze_visuals: bool,
    owner_id: str | None,
) -> None:
    with _override_jobs_lock:
        if job_id in _override_jobs:
            _override_jobs[job_id]["status"] = "processing"
    try:
        pages = validate_pdf_upload(
            filename,
            content,
            settings.max_upload_bytes,
            max_pages=settings.max_pdf_pages,
            max_extracted_characters=settings.max_extracted_characters,
        )
        if analyze_visuals:
            visual_descriptions = dict(rag.analyze_pdf_visuals(content))
            pages = [
                (
                    page_number,
                    "\n\n".join(
                        part
                        for part in (
                            text,
                            f"[Visual analysis]\n{visual_descriptions[page_number]}"
                            if page_number in visual_descriptions
                            else "",
                        )
                        if part
                    ),
                )
                for page_number, text in pages
            ]
            if (
                sum(len(text) for _, text in pages)
                > settings.max_extracted_characters
            ):
                raise ValueError(
                    "PDF exceeds the "
                    f"{settings.max_extracted_characters}-character combined text and "
                    "visual-analysis limit"
                )

        if not any(text for _, text in pages):
            raise ValueError("PDF contains no extractable text or visual content")

        storage = create_document_storage(settings)
        try:
            storage.save(document_id, content)
        finally:
            storage.close()

        ingest_kwargs: dict[str, Any] = {"semantic_chunking": semantic_chunking}
        sig = inspect.signature(rag.ingest)
        has_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in sig.parameters.values()
        )
        if owner_id is not None and ("owner_id" in sig.parameters or has_var_kw):
            ingest_kwargs["owner_id"] = owner_id
        chunk_count = rag.ingest(document_id, filename, pages, **ingest_kwargs)
    except ValueError as error:
        with _override_jobs_lock:
            _override_jobs[job_id].update(status="failed", detail=str(error))
    except Exception as error:
        if _is_quota_error(error):
            detail = (
                "Gemini API quota exhausted during ingestion; wait for "
                "quota reset or review rate limits and billing"
            )
        else:
            logger.exception("Document ingestion job %s failed", job_id)
            detail = "Document ingestion failed; check AI provider and database connectivity"
        with _override_jobs_lock:
            _override_jobs[job_id].update(status="failed", detail=detail)
    else:
        with _override_jobs_lock:
            _override_jobs[job_id].update(status="completed", chunks=chunk_count)


@app.post("/documents", response_model=IngestJobResponse, status_code=202)
def upload_document(
    file: Annotated[UploadFile, File()],
    settings: Annotated[Settings, Depends(get_settings)],
    principal: Annotated[dict[str, Any] | None, Depends(require_authenticated_client)],
    rag: Annotated[Any, Depends(get_rag_service)],
    repository: Annotated[ResearchRepository, Depends(get_research_repository)],
    request_byok: Annotated[dict[str, Any], Depends(get_request_byok)],
    dispatcher: Annotated[WorkerJobDispatcher, Depends(get_worker_dispatcher)],
    semantic_chunking: Annotated[bool | None, Form()] = None,
    analyze_visuals: Annotated[bool, Form()] = False,
) -> IngestJobResponse:
    filename = Path(file.filename or "").name
    content = file.file.read(settings.max_upload_bytes + 1)
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(422, "Only PDF files are supported")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            422,
            f"PDF exceeds the {settings.max_upload_bytes}-byte upload limit",
        )

    # Test-double compatibility path when tests override `get_rag_service`
    if not isinstance(rag, RagService):
        job_id = uuid4().hex
        document_id = uuid4().hex
        owner_id = principal["sub"] if principal else None
        with _override_jobs_lock:
            _override_jobs[job_id] = {
                "job_id": job_id,
                "document_id": document_id,
                "filename": filename,
                "status": "queued",
                "chunks": None,
                "detail": None,
                "owner_id": owner_id,
            }
        _override_executor.submit(
            _run_override_document_ingestion,
            job_id,
            document_id,
            filename,
            content,
            settings,
            rag,
            semantic_chunking,
            analyze_visuals,
            owner_id,
        )
        return IngestJobResponse(
            job_id=job_id,
            document_id=document_id,
            filename=filename,
            status="queued",
        )

    owner_sub = (
        str(principal["sub"]).strip()
        if principal and principal.get("sub")
        else "local-development"
    )
    workspace = repository.get_or_create_default_workspace(owner_sub)
    requested_source_id = uuid4()
    source = ResearchSource(
        source_id=requested_source_id,
        workspace_id=workspace.workspace_id,
        kind=ResearchSourceKind.UPLOADED_PDF,
        title=filename[:1000],
        access_level=SourceAccessLevel.USER_PROVIDED,
        content_sha256=sha256(content).hexdigest(),
        ingestion_status="queued",
    )
    stored_source = repository.add_source(source, owner_sub)

    storage = create_document_storage(settings)
    try:
        storage_key = storage.save(str(stored_source.source_id), content)
    finally:
        storage.close()

    repository.update_source_ingestion(
        stored_source.source_id,
        owner_sub,
        status="queued",
        storage_key=storage_key,
    )

    encrypted_byok = (
        encrypt_secret(
            json.dumps(request_byok),
            settings.byok_master_key,
            aad=owner_sub,
        )
        if request_byok and request_byok.get("keys")
        else None
    )
    job_dict = repository.enqueue_pdf_job(
        owner_sub,
        workspace.workspace_id,
        stored_source.source_id,
        filename,
        semantic_chunking=semantic_chunking,
        analyze_visuals=analyze_visuals,
        encrypted_byok=encrypted_byok,
    )
    byok_ctx = _resolve_legacy_byok(
        principal,
        settings,
        repository,
        request_byok,
        rag,
    )
    notify_if_configured(settings, byok_ctx, dispatcher)

    return IngestJobResponse(
        job_id=str(job_dict["job_id"]),
        document_id=str(job_dict["document_id"]),
        filename=str(job_dict["filename"]),
        status=str(job_dict["status"]),
        chunks=job_dict.get("chunks"),
        detail=job_dict.get("detail"),
    )


@app.get("/documents/{job_id}", response_model=IngestJobResponse)
def get_document_ingestion_status(
    job_id: str,
    principal: Annotated[dict[str, Any] | None, Depends(require_authenticated_client)],
    repository: Annotated[ResearchRepository, Depends(get_research_repository)],
) -> IngestJobResponse:
    with _override_jobs_lock:
        override_job = _override_jobs.get(job_id)
        if override_job is not None:
            if principal is not None and override_job.get("owner_id") != principal["sub"]:
                raise HTTPException(404, "Document ingestion job not found")
            return IngestJobResponse(
                job_id=override_job["job_id"],
                document_id=override_job["document_id"],
                filename=override_job["filename"],
                status=override_job["status"],
                chunks=override_job["chunks"],
                detail=override_job["detail"],
            )

    owner_filter = str(principal["sub"]) if principal is not None else None
    job = repository.get_pdf_job(job_id, owner_sub=owner_filter)
    if job is None:
        raise HTTPException(404, "Document ingestion job not found")
    return IngestJobResponse(
        job_id=str(job["job_id"]),
        document_id=str(job["document_id"]),
        filename=str(job["filename"]),
        status=str(job["status"]),
        chunks=job.get("chunks"),
        detail=job.get("detail"),
    )


@app.post("/questions", response_model=AnswerResponse)
def ask_question(
    request: QuestionRequest,
    principal: Annotated[dict[str, Any] | None, Depends(require_authenticated_client)],
    rag: Annotated[Any, Depends(get_rag_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    repository: Annotated[ResearchRepository, Depends(get_research_repository)],
    request_byok: Annotated[dict[str, Any], Depends(get_request_byok)],
) -> AnswerResponse:
    byok_ctx = _resolve_legacy_byok(
        principal,
        settings,
        repository,
        request_byok,
        rag,
    )
    try:
        result = _call_rag_qa(
            rag.answer,
            request.question,
            document_id=request.document_id,
            document_ids=request.document_ids,
            principal=principal,
            byok_ctx=byok_ctx,
        )
        return AnswerResponse(
            answer=result["answer"],
            citations=result["citations"],
        )
    except HTTPException:
        raise
    except Exception as error:
        if _is_quota_error(error):
            logger.warning("Gemini quota exhausted during question answering")
            retry_after = getattr(error, "retry_after_seconds", None)
            headers = (
                {"Retry-After": str(max(1, round(retry_after)))}
                if isinstance(retry_after, (int, float)) and retry_after > 0
                else None
            )
            raise HTTPException(
                429,
                "AI provider API quota exhausted; wait for quota reset "
                "or review rate limits and billing",
                headers=headers,
            ) from error
        if isinstance(error, LLMProviderError) and error.code in {401, 403}:
            raise HTTPException(error.code, str(error)) from error
        logger.exception("Question answering failed")
        raise HTTPException(
            503,
            "Question answering failed; check AI provider and database connectivity",
        ) from error


@app.post("/questions/stream")
def ask_question_stream(
    request: QuestionRequest,
    principal: Annotated[dict[str, Any] | None, Depends(require_authenticated_client)],
    rag: Annotated[Any, Depends(get_rag_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    repository: Annotated[ResearchRepository, Depends(get_research_repository)],
    request_byok: Annotated[dict[str, Any], Depends(get_request_byok)],
) -> StreamingResponse:
    byok_ctx = _resolve_legacy_byok(
        principal,
        settings,
        repository,
        request_byok,
        rag,
    )
    try:
        answer_events = _call_rag_qa(
            rag.stream_answer,
            request.question,
            document_id=request.document_id,
            document_ids=request.document_ids,
            principal=principal,
            byok_ctx=byok_ctx,
        )
    except HTTPException:
        raise
    except Exception as error:
        if _is_quota_error(error):
            logger.warning("Gemini quota exhausted during streaming question answering")
            retry_after = getattr(error, "retry_after_seconds", None)
            headers = (
                {"Retry-After": str(max(1, round(retry_after)))}
                if isinstance(retry_after, (int, float)) and retry_after > 0
                else None
            )
            raise HTTPException(
                429,
                "AI provider API quota exhausted; wait for quota reset "
                "or review rate limits and billing",
                headers=headers,
            ) from error
        if isinstance(error, LLMProviderError) and error.code in {401, 403}:
            raise HTTPException(error.code, str(error)) from error
        logger.exception("Streaming question answering failed before stream started")
        raise HTTPException(
            503,
            "Question answering failed; check AI provider and database connectivity",
        ) from error

    def encode_events() -> Iterator[str]:
        try:
            for event_name, payload in answer_events:
                yield f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except Exception as error:
            if _is_quota_error(error):
                logger.warning(
                    "Gemini quota exhausted during streaming question answering"
                )
                err_payload = {
                    "detail": "AI provider API quota exhausted; wait and retry"
                }
            else:
                logger.exception("Streaming question answering failed")
                err_payload = {"detail": "Question answering failed"}
            yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"

    return StreamingResponse(
        encode_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


_WEB_DIST_DIR = Path(__file__).resolve().parent.parent / "web" / "dist"
if (_WEB_DIST_DIR / "index.html").is_file():
    from starlette.responses import FileResponse
    from starlette.staticfiles import StaticFiles

    if (_WEB_DIST_DIR / "assets").is_dir():
        app.mount(
            "/assets",
            StaticFiles(directory=str(_WEB_DIST_DIR / "assets")),
            name="spa-assets",
        )

    @app.get("/{spa_path:path}", include_in_schema=False)
    def serve_spa_application(spa_path: str) -> FileResponse:
        if spa_path.startswith(("api/", "documents", "questions", "health")):
            raise HTTPException(404, "Not Found")
        candidate = (_WEB_DIST_DIR / spa_path).resolve()
        if (
            spa_path
            and candidate.is_relative_to(_WEB_DIST_DIR.resolve())
            and candidate.is_file()
        ):
            return FileResponse(candidate)
        return FileResponse(_WEB_DIST_DIR / "index.html")
