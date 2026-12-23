import json
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from google.genai.errors import ClientError
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse

from app.core.auth import require_authenticated_client
from app.core.azure_monitor import configure_azure_monitor
from app.core.config import Settings, get_settings
from app.research.routes import router as research_router
from app.services.azure_openai import ModelProviderError
from app.services.pdf_ingestion import validate_pdf_upload
from app.services.rag import RagService
from app.stores.document_storage import create_document_storage
from app.stores.vector_store_factory import create_document_vector_store

logger = logging.getLogger(__name__)
INGESTION_WORKERS = 1
MAX_QUEUED_INGESTIONS = 1
ingestion_executor = ThreadPoolExecutor(
    max_workers=INGESTION_WORKERS,
    thread_name_prefix="document-ingestion",
)
ingestion_slots = BoundedSemaphore(INGESTION_WORKERS + MAX_QUEUED_INGESTIONS)
ingestion_jobs: dict[str, dict] = {}
ingestion_jobs_lock = Lock()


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


@lru_cache
def get_rag_service() -> RagService:
    settings = get_settings()
    if settings.model_provider == "azure_openai":
        if (
            not settings.azure_openai_endpoint
            or (
                not settings.azure_openai_api_key
                and not settings.azure_openai_use_managed_identity
            )
            or not settings.azure_openai_generation_deployment
            or not settings.azure_openai_embedding_deployment
        ):
            raise HTTPException(
                503,
                "Configure Azure OpenAI endpoint and credentials before using AI endpoints",
            )
    elif not settings.gemini_api_key:
        raise HTTPException(503, "Set GEMINI_API_KEY before using ingestion or question endpoints")
    return RagService(settings, create_document_vector_store(settings))


def _provider_name(settings: Settings) -> str:
    return "Azure OpenAI" if settings.model_provider == "azure_openai" else "Gemini"


def _vector_store_name(settings: Settings) -> str:
    return "Azure AI Search" if settings.vector_store_backend == "azure_ai_search" else "Milvus"


settings = get_settings()
configure_azure_monitor(settings)
is_production = settings.app_environment == "production"
app = FastAPI(
    title="PDF RAG API",
    version="0.1.0",
    docs_url=None if is_production else "/docs",
    redoc_url=None if is_production else "/redoc",
    openapi_url=None if is_production else "/openapi.json",
)
app.include_router(research_router)
if settings.cors_allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept"],
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _update_ingestion_job(job_id: str, **updates: object) -> None:
    with ingestion_jobs_lock:
        ingestion_jobs[job_id].update(updates)


def _run_document_ingestion(
    job_id: str,
    document_id: str,
    filename: str,
    content: bytes,
    settings: Settings,
    rag: RagService,
    semantic_chunking: bool | None,
    analyze_visuals: bool,
    owner_id: str | None,
) -> None:
    _update_ingestion_job(job_id, status="processing")
    stage = "pdf_extraction"
    stage_started_at = monotonic()
    logger.info(
        {
            "event": "ingestion_stage_started",
            "job_id": job_id,
            "document_id": document_id,
            "stage": stage,
        }
    )
    try:
        pages = validate_pdf_upload(
            filename,
            content,
            settings.max_upload_bytes,
            max_pages=settings.max_pdf_pages,
            max_extracted_characters=settings.max_extracted_characters,
        )
        logger.info(
            {
                "event": "ingestion_stage_completed",
                "job_id": job_id,
                "document_id": document_id,
                "stage": stage,
                "duration_seconds": round(monotonic() - stage_started_at, 3),
                "page_count": len(pages),
                "extracted_characters": sum(len(text) for _, text in pages),
            }
        )

        if analyze_visuals:
            stage = "visual_analysis"
            stage_started_at = monotonic()
            logger.info(
                {
                    "event": "ingestion_stage_started",
                    "job_id": job_id,
                    "document_id": document_id,
                    "stage": stage,
                }
            )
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
            extracted_characters = sum(len(text) for _, text in pages)
            if extracted_characters > settings.max_extracted_characters:
                raise ValueError(
                    "PDF exceeds the "
                    f"{settings.max_extracted_characters}-character combined text and "
                    "visual-analysis limit"
                )
            logger.info(
                {
                    "event": "ingestion_stage_completed",
                    "job_id": job_id,
                    "document_id": document_id,
                    "stage": stage,
                    "duration_seconds": round(monotonic() - stage_started_at, 3),
                    "analyzed_page_count": len(visual_descriptions),
                }
            )

        if not any(text for _, text in pages):
            raise ValueError("PDF contains no extractable text or visual content")

        stage = "document_storage"
        stage_started_at = monotonic()
        logger.info(
            {
                "event": "ingestion_stage_started",
                "job_id": job_id,
                "document_id": document_id,
                "stage": stage,
            }
        )
        storage = create_document_storage(settings)
        try:
            storage.save(document_id, content)
        finally:
            storage.close()
        logger.info(
            {
                "event": "ingestion_stage_completed",
                "job_id": job_id,
                "document_id": document_id,
                "stage": stage,
                "duration_seconds": round(monotonic() - stage_started_at, 3),
            }
        )

        stage = "rag_ingestion"
        stage_started_at = monotonic()
        logger.info(
            {
                "event": "ingestion_stage_started",
                "job_id": job_id,
                "document_id": document_id,
                "stage": stage,
            }
        )
        if owner_id is None:
            count = rag.ingest(
                document_id,
                filename,
                pages,
                semantic_chunking=semantic_chunking,
            )
        else:
            count = rag.ingest(
                document_id,
                filename,
                pages,
                semantic_chunking=semantic_chunking,
                owner_id=owner_id,
            )
        logger.info(
            {
                "event": "ingestion_stage_completed",
                "job_id": job_id,
                "document_id": document_id,
                "stage": stage,
                "duration_seconds": round(monotonic() - stage_started_at, 3),
                "chunk_count": count,
            }
        )
    except ValueError as error:
        logger.info(
            {
                "event": "ingestion_failed",
                "job_id": job_id,
                "document_id": document_id,
                "stage": stage,
                "error": str(error),
            }
        )
        _update_ingestion_job(job_id, status="failed", detail=str(error))
    except (ClientError, ModelProviderError) as error:
        if error.code == 429:
            logger.warning(
                {
                    "event": "ingestion_failed",
                    "job_id": job_id,
                    "document_id": document_id,
                    "stage": stage,
                    "reason": "gemini_quota_exhausted",
                }
            )
            detail = (
                f"{_provider_name(settings)} API quota exhausted during ingestion; wait for "
                "quota reset or review rate limits and billing"
            )
        else:
            logger.exception(
                "Document ingestion job %s failed during stage %s",
                job_id,
                stage,
            )
            detail = (
                "Document ingestion failed; check "
                f"{_provider_name(settings)} and {_vector_store_name(settings)} connectivity"
            )
        _update_ingestion_job(job_id, status="failed", detail=detail)
    except Exception:
        logger.exception(
            "Document ingestion job %s failed during stage %s",
            job_id,
            stage,
        )
        _update_ingestion_job(
            job_id,
            status="failed",
            detail=(
                "Document ingestion failed; check "
                f"{_provider_name(settings)} and {_vector_store_name(settings)} connectivity"
            ),
        )
    else:
        _update_ingestion_job(job_id, status="completed", chunks=count)
        logger.info(
            {
                "event": "ingestion_job_completed",
                "job_id": job_id,
                "document_id": document_id,
                "chunk_count": count,
            }
        )
    finally:
        ingestion_slots.release()


@app.post("/documents", response_model=IngestJobResponse, status_code=202)
def upload_document(
    file: Annotated[UploadFile, File()],
    settings: Annotated[Settings, Depends(get_settings)],
    principal: Annotated[dict | None, Depends(require_authenticated_client)],
    rag: Annotated[RagService, Depends(get_rag_service)],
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
    if not ingestion_slots.acquire(blocking=False):
        raise HTTPException(
            429,
            "Document ingestion queue is full; wait for a current upload to finish and retry",
            headers={"Retry-After": "30"},
        )

    job_id = uuid4().hex
    document_id = uuid4().hex
    with ingestion_jobs_lock:
        ingestion_jobs[job_id] = {
            "job_id": job_id,
            "document_id": document_id,
            "filename": filename,
            "status": "queued",
            "chunks": None,
            "detail": None,
            "owner_id": principal["sub"] if principal else None,
        }

    try:
        ingestion_executor.submit(
            _run_document_ingestion,
            job_id,
            document_id,
            filename,
            content,
            settings,
            rag,
            semantic_chunking,
            analyze_visuals,
            principal["sub"] if principal else None,
        )
    except RuntimeError as error:
        ingestion_slots.release()
        with ingestion_jobs_lock:
            ingestion_jobs.pop(job_id, None)
        logger.exception("Could not queue document ingestion job %s", job_id)
        raise HTTPException(503, "Document ingestion service is unavailable") from error

    return IngestJobResponse(
        job_id=job_id,
        document_id=document_id,
        filename=filename,
        status="queued",
    )


@app.get("/documents/{job_id}", response_model=IngestJobResponse)
def get_document_ingestion_status(
    job_id: str,
    principal: Annotated[dict | None, Depends(require_authenticated_client)],
) -> IngestJobResponse:
    with ingestion_jobs_lock:
        job = ingestion_jobs.get(job_id)
        if job is None or (
            principal is not None and job.get("owner_id") != principal["sub"]
        ):
            raise HTTPException(404, "Document ingestion job not found")
        return IngestJobResponse(**job)


@app.post("/questions", response_model=AnswerResponse)
def ask_question(
    request: QuestionRequest,
    principal: Annotated[dict | None, Depends(require_authenticated_client)],
    rag: Annotated[RagService, Depends(get_rag_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AnswerResponse:
    try:
        owner_options = {"owner_id": principal["sub"]} if principal else {}
        return AnswerResponse(
            **rag.answer(
                request.question,
                document_id=request.document_id,
                document_ids=request.document_ids,
                **owner_options,
            )
        )
    except Exception as error:
        if isinstance(error, (ClientError, ModelProviderError)) and error.code == 429:
            provider = _provider_name(settings)
            if provider == "Gemini":
                logger.warning("Gemini quota exhausted during question answering")
            else:
                logger.warning("%s quota exhausted during question answering", provider)
            raise HTTPException(
                429,
                f"{provider} API quota exhausted; wait for quota reset "
                "or review rate limits and billing",
            ) from error
        logger.exception("Question answering failed")
        raise HTTPException(
            503,
            "Question answering failed; check "
            f"{_provider_name(settings)} and {_vector_store_name(settings)} connectivity",
        ) from error


@app.post("/questions/stream")
def ask_question_stream(
    request: QuestionRequest,
    principal: Annotated[dict | None, Depends(require_authenticated_client)],
    rag: Annotated[RagService, Depends(get_rag_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> StreamingResponse:
    try:
        owner_options = {"owner_id": principal["sub"]} if principal else {}
        answer_events = rag.stream_answer(
            request.question,
            document_id=request.document_id,
            document_ids=request.document_ids,
            **owner_options,
        )
    except Exception as error:
        if isinstance(error, (ClientError, ModelProviderError)) and error.code == 429:
            provider = _provider_name(settings)
            if provider == "Gemini":
                logger.warning("Gemini quota exhausted during streaming question answering")
            else:
                logger.warning(
                    "%s quota exhausted during streaming question answering",
                    provider,
                )
            raise HTTPException(
                429,
                f"{provider} API quota exhausted; wait for quota reset "
                "or review rate limits and billing",
            ) from error
        logger.exception("Streaming question answering failed before stream started")
        raise HTTPException(
            503,
            "Question answering failed; check "
            f"{_provider_name(settings)} and {_vector_store_name(settings)} connectivity",
        ) from error

    def encode_events():
        try:
            for event_name, payload in answer_events:
                yield f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except (ClientError, ModelProviderError) as error:
            if error.code == 429:
                provider = _provider_name(settings)
                if provider == "Gemini":
                    logger.warning("Gemini quota exhausted during streaming question answering")
                else:
                    logger.warning(
                        "%s quota exhausted during streaming question answering",
                        provider,
                    )
                payload = {"detail": f"{provider} API quota exhausted; wait and retry"}
            else:
                logger.exception("Streaming question answering failed")
                payload = {"detail": "Question answering failed"}
            yield f"event: error\ndata: {json.dumps(payload)}\n\n"
        except Exception:
            logger.exception("Streaming question answering failed")
            yield 'event: error\ndata: {"detail":"Question answering failed"}\n\n'

    return StreamingResponse(
        encode_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
