from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Iterator
from hashlib import sha256
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from google.genai.errors import APIError, ClientError
from pydantic import Field
from starlette.responses import JSONResponse, RedirectResponse, StreamingResponse

from app.core.auth import get_request_byok
from app.core.config import Settings, get_settings
from app.core.crypto import encrypt_secret
from app.research.api_models import (
    BYOKKeyInfoResponse,
    BYOKKeySaveRequest,
    BYOKProvider,
    BYOKSettingsUpdateRequest,
    ChatMessageRequest,
    ChatMessageResponse,
    ChatThreadCreateRequest,
    ChatThreadResponse,
    DiscoverRequest,
    DiscoverResponse,
    DraftReviewRequest,
    DraftUpdateRequest,
    ResearchApiModel,
    ResearchRunEvent,
    ResearchRunResponse,
    RunSubmissionRequest,
    WorkspaceResponse,
)
from app.research.dependencies import (
    get_effective_byok,
    get_llm_orchestrator,
    get_rag_service,
    get_research_discovery_service,
    get_research_repository,
    get_worker_dispatcher,
    notify_if_configured,
    require_research_owner,
)
from app.research.dependencies import (
    get_research_rag_service as _default_get_research_rag_service,
)
from app.research.discovery import DiscoveryUnavailable, ResearchDiscoveryService
from app.research.ingestion import pdf_pages_to_evidence
from app.research.models import (
    DraftReviewStatus,
    EvidenceSpan,
    PaperOutputFormat,
    PaperSection,
    ResearchPaperDraft,
    ResearchRun,
    ResearchRunRequest,
    ResearchSource,
    ResearchSourceKind,
    ResearchWorkspace,
    ResearchWorkspaceCreate,
    SourceAccessLevel,
)
from app.research.rendering import CONTENT_TYPES, render_paper_draft
from app.research.showcase import (
    answer_showcase_question,
    export_showcase_draft,
    get_showcase_payload,
)
from app.research.store import ResearchRepository
from app.services.document_parser import extract_pdf_with_mistral_ocr
from app.services.job_trigger import WorkerJobDispatcher
from app.services.llm_orchestrator import (
    BYOKContext,
    LLMOrchestrator,
    LLMProviderError,
    LLMQuotaExhaustedError,
)
from app.services.pdf_ingestion import validate_pdf_upload
from app.services.rag import RagService
from app.stores.document_storage import create_document_storage

logger = logging.getLogger(__name__)

# Preserved module-level hook for test compatibility
get_research_rag_service = _default_get_research_rag_service

public_router = APIRouter(prefix="/api/v1/public", tags=["public"])
router = APIRouter(prefix="/api/v1/research", tags=["research"])
research_router = router

Owner = Annotated[str, Depends(require_research_owner)]
Repository = Annotated[ResearchRepository, Depends(get_research_repository)]
EffectiveBYOK = Annotated[BYOKContext | None, Depends(get_effective_byok)]
Orchestrator = Annotated[LLMOrchestrator, Depends(get_llm_orchestrator)]
Dispatcher = Annotated[WorkerJobDispatcher, Depends(get_worker_dispatcher)]

_EXPORT_EXTENSIONS: dict[PaperOutputFormat, str] = {
    PaperOutputFormat.MARKDOWN: "md",
    PaperOutputFormat.DOCX: "docx",
    PaperOutputFormat.LATEX: "tex",
    PaperOutputFormat.BIBTEX: "bib",
}


class ShowcaseAskRequest(ResearchApiModel):
    question: str = Field(min_length=1, max_length=2000)


class BYOKVerifyRequest(ResearchApiModel):
    provider: BYOKProvider
    api_key: str = Field(min_length=1, max_length=500)
    model: str | None = Field(default=None, max_length=200)


def _sse_frame(event_name: str, payload: Any) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _is_quota_exception(error: Exception) -> bool:
    if isinstance(error, LLMQuotaExhaustedError):
        return True
    if isinstance(error, (LLMProviderError, ClientError, APIError)):
        return getattr(error, "code", None) == 429
    return False


def _encrypt_transient_byok(
    request_byok: dict[str, Any],
    settings: Settings,
    owner_sub: str,
) -> str | None:
    if not request_byok or not request_byok.get("keys"):
        return None
    return encrypt_secret(
        json.dumps(request_byok),
        settings.byok_master_key,
        aad=owner_sub,
    )


def _has_gemini_embedding_key(
    settings: Settings,
    byok: BYOKContext | None,
) -> bool:
    if settings.embedding_provider == "local_hash":
        return True
    provider_map = {
        "gemini": "gemini",
        "voyage": "voyage",
        "jina": "jina",
        "cloudflare": "cloudflare_ai",
    }
    needed = provider_map.get(settings.embedding_provider, "gemini")
    if byok is not None:
        normalized = byok.normalized_keys()
        if normalized.get(needed):
            return True
        if byok.strict_byok:
            return False
    return settings.has_configured_embedding_provider


def _invoke_visual_analyzer(
    analyzer: Any,
    content: bytes,
    *,
    extracted_pages: list[tuple[int, str]],
    byok: BYOKContext | None,
) -> list[tuple[int, str]]:
    fn = analyzer.analyze_pdf_visuals
    sig = inspect.signature(fn)
    has_var_kw = any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )
    kwargs: dict[str, Any] = {}
    if "extracted_pages" in sig.parameters or has_var_kw:
        kwargs["extracted_pages"] = extracted_pages
    if byok is not None and ("byok" in sig.parameters or has_var_kw):
        kwargs["byok"] = byok
    return list(fn(content, **kwargs))


def _to_llm_http_error(error: Exception, action_label: str) -> HTTPException:
    if _is_quota_exception(error):
        retry_after = getattr(error, "retry_after_seconds", None)
        headers = (
            {"Retry-After": str(max(1, round(retry_after)))}
            if isinstance(retry_after, (int, float)) and retry_after > 0
            else None
        )
        return HTTPException(
            status_code=429,
            detail="AI provider API quota exhausted; wait for quota reset or supply a BYOK key",
            headers=headers,
        )
    if isinstance(error, LLMProviderError) and error.code in {401, 403}:
        return HTTPException(status_code=error.code, detail=str(error))
    logger.exception("%s failed", action_label)
    return HTTPException(
        status_code=503,
        detail=f"{action_label} failed; check AI provider and database connectivity",
    )


# =========================================================================
# 1. Public Zero-Token Website Showcase & Live Orchestrator Telemetry
# =========================================================================


@public_router.get("/config")
def get_public_config(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    supported_providers = [
        "openalex",
        "crossref",
        "arxiv",
        "semantic_scholar",
        "pubmed",
    ]
    if settings.research_web_search_url:
        supported_providers.append("searxng")
    return {
        "app_env": settings.app_environment,
        "identity_provider": settings.identity_provider,
        "entra_tenant_id": settings.entra_tenant_id,
        "entra_spa_client_id": settings.entra_spa_client_id,
        "entra_api_audience": settings.entra_api_audience,
        "orcid_client_id": settings.orcid_client_id,
        "google_oidc_client_id": settings.google_oidc_client_id,
        "github_oauth_enabled": settings.github_oauth_enabled,
        "embedding_provider": settings.embedding_provider,
        "reranker_enabled": settings.reranker_enabled,
        "allow_visitor_byok": settings.allow_visitor_byok,
        "supported_byok_providers": [
            "gemini",
            "groq",
            "cerebras",
            "github_models",
            "mistral",
            "sambanova",
            "openrouter",
            "cloudflare_ai",
            "voyage",
            "jina",
            "cohere",
            "openai",
        ],
        "supported_discovery_providers": supported_providers,
        "supported_export_formats": ["markdown", "docx", "latex", "bibtex"],
    }


@public_router.get("/orchestrator-health")
def get_public_orchestrator_health(
    orchestrator: Orchestrator,
) -> dict[str, Any]:
    return orchestrator.pool_health_snapshot()


@public_router.get("/showcase")
def get_public_showcase() -> dict[str, Any]:
    return get_showcase_payload()


@public_router.post("/showcase/ask")
def ask_public_showcase(request: ShowcaseAskRequest) -> dict[str, Any]:
    return answer_showcase_question(request.question)


@public_router.get("/showcase/export")
def export_public_showcase(
    output_format: Annotated[
        PaperOutputFormat,
        Query(),
    ] = PaperOutputFormat.MARKDOWN,
) -> Response:
    content = export_showcase_draft(output_format)
    ext = _EXPORT_EXTENSIONS[output_format]
    filename = f"synqra-rag-faithfulness-synthesis.{ext}"
    return Response(
        content=content,
        media_type=CONTENT_TYPES[output_format],
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# =========================================================================
# 2. Authenticated Research Workspaces
# =========================================================================


@router.post(
    "/workspaces",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_workspace(
    request: ResearchWorkspaceCreate,
    owner_sub: Owner,
    repository: Repository,
) -> ResearchWorkspace:
    return repository.create_workspace(owner_sub, request)


@router.get("/workspaces", response_model=list[WorkspaceResponse])
def list_workspaces(
    owner_sub: Owner,
    repository: Repository,
) -> list[ResearchWorkspace]:
    return repository.list_workspaces(owner_sub)


@router.get("/workspaces/{workspace_id}", response_model=WorkspaceResponse)
def get_workspace(
    workspace_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> ResearchWorkspace:
    workspace = repository.get_workspace(workspace_id, owner_sub)
    if workspace is None:
        raise HTTPException(404, "Research workspace not found")
    return workspace


@router.delete(
    "/workspaces/{workspace_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_workspace(
    workspace_id: UUID,
    owner_sub: Owner,
    repository: Repository,
    settings: Annotated[Settings, Depends(get_settings)],
) -> Response:
    deleted_pdf_ids = repository.delete_workspace(workspace_id, owner_sub)
    if deleted_pdf_ids is None:
        raise HTTPException(404, "Research workspace not found")
    if deleted_pdf_ids:
        try:
            storage = create_document_storage(settings)
            try:
                for doc_id in deleted_pdf_ids:
                    try:
                        storage.delete(str(doc_id))
                    except Exception:
                        logger.warning(
                            "Failed to delete stored PDF %s during workspace cleanup",
                            doc_id,
                            exc_info=True,
                        )
            finally:
                storage.close()
        except Exception:
            logger.warning(
                "Could not initialize document storage during workspace %s cleanup",
                workspace_id,
                exc_info=True,
            )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# =========================================================================
# 3. 6-Provider Scholarly Discovery & PDF Source Management
# =========================================================================


@router.post(
    "/workspaces/{workspace_id}/discover",
    response_model=DiscoverResponse,
)
def discover_sources(
    workspace_id: UUID,
    request: DiscoverRequest,
    owner_sub: Owner,
    discovery: Annotated[
        ResearchDiscoveryService,
        Depends(get_research_discovery_service),
    ],
) -> DiscoverResponse:
    try:
        sources, candidates, errors = discovery.discover(workspace_id, owner_sub, request)
    except ValueError as error:
        raise HTTPException(404, "Research workspace not found") from error
    except DiscoveryUnavailable as error:
        raise HTTPException(
            502,
            {
                "message": str(error),
                "providers": [
                    provider_error.model_dump(mode="json")
                    for provider_error in error.errors
                ],
            },
        ) from error
    return DiscoverResponse(
        sources=sources,
        candidates=candidates,
        provider_errors=errors,
    )


@router.get("/workspaces/{workspace_id}/sources", response_model=list[ResearchSource])
def list_sources(
    workspace_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> list[ResearchSource]:
    sources = repository.list_sources(workspace_id, owner_sub)
    if sources is None:
        raise HTTPException(404, "Research workspace not found")
    return sources


@router.post(
    "/workspaces/{workspace_id}/sources/pdf",
    response_model=ResearchSource,
    status_code=status.HTTP_201_CREATED,
)
def upload_research_pdf(
    workspace_id: UUID,
    file: Annotated[UploadFile, File()],
    owner_sub: Owner,
    repository: Repository,
    settings: Annotated[Settings, Depends(get_settings)],
    rag: Annotated[RagService, Depends(get_rag_service)],
    byok: EffectiveBYOK,
    request_byok: Annotated[dict[str, Any], Depends(get_request_byok)],
    dispatcher: Dispatcher,
    response: Response,
    analyze_visuals: Annotated[bool, Form()] = False,
    high_precision_ocr: Annotated[bool, Form()] = False,
    async_ingest: Annotated[bool, Query()] = False,
) -> ResearchSource:
    if repository.get_workspace(workspace_id, owner_sub) is None:
        raise HTTPException(404, "Research workspace not found")

    content = file.file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(413, "PDF exceeds the configured upload size limit")

    filename = (
        (file.filename or "research-source.pdf")
        .replace("\\", "/")
        .rsplit("/", 1)[-1]
    )
    if not filename.casefold().endswith(".pdf"):
        raise HTTPException(422, "Only PDF files are supported")

    if async_ingest:
        if b"%PDF-" not in content[:1024]:
            raise HTTPException(422, "File is not a PDF")
        requested_source_id = uuid4()
        queued_source = ResearchSource(
            source_id=requested_source_id,
            workspace_id=workspace_id,
            kind=ResearchSourceKind.UPLOADED_PDF,
            title=filename[:1000],
            access_level=SourceAccessLevel.USER_PROVIDED,
            content_sha256=sha256(content).hexdigest(),
            ingestion_status="queued",
        )
        storage = create_document_storage(settings)
        try:
            storage_key = storage.save(str(requested_source_id), content)
        except Exception as error:
            logger.exception("Document storage save failed during async PDF upload")
            raise HTTPException(
                503,
                "Document storage service is unavailable; check storage configuration",
            ) from error
        finally:
            storage.close()

        stored_source = repository.add_source(queued_source, owner_sub)
        if stored_source.source_id != requested_source_id:
            storage = create_document_storage(settings)
            try:
                storage.delete(str(requested_source_id))
                storage_key = storage.save(str(stored_source.source_id), content)
            finally:
                storage.close()

        updated_source = repository.update_source_ingestion(
            stored_source.source_id,
            owner_sub,
            status="queued",
            storage_key=storage_key,
        )
        encrypted_byok = _encrypt_transient_byok(request_byok, settings, owner_sub)
        repository.enqueue_pdf_job(
            owner_sub,
            workspace_id,
            stored_source.source_id,
            filename,
            analyze_visuals=analyze_visuals,
            encrypted_byok=encrypted_byok,
        )
        notify_if_configured(settings, byok, dispatcher)
        response.status_code = status.HTTP_202_ACCEPTED
        return updated_source or stored_source

    try:
        pages = validate_pdf_upload(
            filename,
            content,
            settings.max_upload_bytes,
            max_pages=settings.max_pdf_pages,
            max_extracted_characters=settings.max_extracted_characters,
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from error

    extraction_method = "pypdf_text"
    if high_precision_ocr:
        ocr_pages = extract_pdf_with_mistral_ocr(
            content,
            settings,
            byok=byok,
            max_pages=settings.max_pdf_pages,
        )
        if ocr_pages and sum(len(t) for _, t in ocr_pages) <= settings.max_extracted_characters:
            pages = ocr_pages
            extraction_method = "mistral_ocr_markdown"

    requested_source_id = uuid4()
    evidence = pdf_pages_to_evidence(
        pages,
        requested_source_id,
        extraction_method=extraction_method,
    )
    if analyze_visuals:
        analyzer = (
            get_research_rag_service(settings)
            if get_research_rag_service is not _default_get_research_rag_service
            else rag
        )
        try:
            visual_pages = _invoke_visual_analyzer(
                analyzer,
                content,
                extracted_pages=pages,
                byok=byok,
            )
        except HTTPException:
            raise
        except Exception as error:
            raise _to_llm_http_error(error, "Visual PDF analysis") from error

        if (
            sum(len(text) for _, text in pages)
            + sum(len(text) for _, text in visual_pages)
            > settings.max_extracted_characters
        ):
            raise HTTPException(
                422,
                "PDF exceeds the configured extracted-character limit",
            )
        evidence.extend(
            pdf_pages_to_evidence(
                visual_pages,
                requested_source_id,
                extraction_method="gemini_visual_analysis",
                section="Visual analysis",
            )
        )

    if not evidence:
        raise HTTPException(
            422,
            "No extractable PDF text was found; retry with analyze_visuals=true for scanned pages",
        )

    source = ResearchSource(
        source_id=requested_source_id,
        workspace_id=workspace_id,
        kind=ResearchSourceKind.UPLOADED_PDF,
        title=filename[:1000],
        access_level=SourceAccessLevel.USER_PROVIDED,
        content_sha256=sha256(content).hexdigest(),
        ingestion_status="completed",
        chunk_count=len(evidence),
    )
    storage = create_document_storage(settings)
    try:
        storage_key = storage.save(str(requested_source_id), content)
    except Exception as error:
        logger.exception("Document storage save failed during workspace PDF upload")
        raise HTTPException(
            503,
            "Document storage service is unavailable; check storage configuration",
        ) from error
    finally:
        storage.close()

    stored_source = repository.add_source(source, owner_sub)
    if stored_source.source_id != requested_source_id:
        storage = create_document_storage(settings)
        try:
            storage.delete(str(requested_source_id))
            storage_key = storage.save(str(stored_source.source_id), content)
        finally:
            storage.close()

    if stored_source.source_id != requested_source_id:
        evidence = [
            span.model_copy(update={"source_id": stored_source.source_id})
            for span in evidence
        ]
    repository.add_evidence(workspace_id, owner_sub, evidence)

    persisted_spans = repository.list_evidence(stored_source.source_id, owner_sub) or []
    updated_fn = getattr(repository, "update_source_ingestion", None)
    if callable(updated_fn):
        refreshed = updated_fn(
            stored_source.source_id,
            owner_sub,
            status="completed",
            chunk_count=len(persisted_spans),
            storage_key=storage_key,
        )
        if refreshed is not None:
            stored_source = refreshed

    missing_fn = getattr(repository, "missing_evidence_embeddings", None)
    save_emb_fn = getattr(repository, "save_evidence_embeddings", None)
    if (
        persisted_spans
        and callable(missing_fn)
        and callable(save_emb_fn)
        and _has_gemini_embedding_key(settings, byok)
    ):
        try:
            span_by_id = {span.evidence_id: span for span in persisted_spans}
            missing_ids = [
                eid
                for eid in missing_fn(workspace_id, list(span_by_id.keys()))
                if eid in span_by_id
            ]
            if missing_ids:
                vectors = rag.embed_texts(
                    [span_by_id[eid].text for eid in missing_ids],
                    task="RETRIEVAL_DOCUMENT",
                    stage="workspace_pdf_upload",
                    byok=byok,
                )
                save_emb_fn(
                    workspace_id,
                    dict(zip(missing_ids, vectors, strict=True)),
                )
        except Exception:
            logger.warning(
                "Optional vector embedding during synchronous PDF upload failed for source %s; "
                "lexical search remains active",
                stored_source.source_id,
                exc_info=True,
            )

    return stored_source


@router.get("/sources/{source_id}", response_model=ResearchSource)
def get_source(
    source_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> ResearchSource:
    source = repository.get_source(source_id, owner_sub)
    if source is None:
        raise HTTPException(404, "Research source not found")
    return source


@router.delete(
    "/sources/{source_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_source(
    source_id: UUID,
    owner_sub: Owner,
    repository: Repository,
    settings: Annotated[Settings, Depends(get_settings)],
) -> Response:
    deleted = repository.delete_source(source_id, owner_sub)
    if deleted is None:
        raise HTTPException(404, "Research source not found")
    if deleted.kind == ResearchSourceKind.UPLOADED_PDF or deleted.storage_key:
        try:
            storage = create_document_storage(settings)
            try:
                storage.delete(str(deleted.source_id))
            finally:
                storage.close()
        except Exception:
            logger.warning(
                "Failed to delete stored PDF object for source %s",
                source_id,
                exc_info=True,
            )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/sources/{source_id}/download")
def download_source_pdf(
    source_id: UUID,
    owner_sub: Owner,
    repository: Repository,
    settings: Annotated[Settings, Depends(get_settings)],
    redirect: Annotated[bool, Query()] = False,
) -> Response:
    source = repository.get_source(source_id, owner_sub)
    if source is None:
        raise HTTPException(404, "Research source not found")
    if source.kind != ResearchSourceKind.UPLOADED_PDF:
        raise HTTPException(404, "No uploaded PDF file is stored for this source")

    raw_name = source.title if source.title.lower().endswith(".pdf") else f"{source.title}.pdf"
    safe_filename = raw_name.replace('"', "").replace("\r", "").replace("\n", "")

    storage = create_document_storage(settings)
    try:
        presigned_url = storage.presign_download_url(
            str(source.source_id),
            filename=safe_filename,
            expires_seconds=settings.r2_presign_ttl_seconds,
        )
        if presigned_url:
            if redirect:
                return RedirectResponse(
                    url=presigned_url,
                    status_code=status.HTTP_307_TEMPORARY_REDIRECT,
                )
            return JSONResponse(
                {
                    "download_url": presigned_url,
                    "expires_in": settings.r2_presign_ttl_seconds,
                }
            )
        try:
            pdf_bytes = storage.load(str(source.source_id))
        except FileNotFoundError as error:
            raise HTTPException(404, "Stored PDF file not found") from error
    finally:
        storage.close()

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_filename}"'},
    )


@router.get("/sources/{source_id}/evidence", response_model=list[EvidenceSpan])
def list_source_evidence(
    source_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> list[EvidenceSpan]:
    evidence = repository.list_evidence(source_id, owner_sub)
    if evidence is None:
        raise HTTPException(404, "Research source not found")
    return evidence


# =========================================================================
# 4. Agentic Research Runs & Paper Draft Lifecycle
# =========================================================================


@router.post(
    "/workspaces/{workspace_id}/runs",
    response_model=ResearchRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def submit_research_run(
    workspace_id: UUID,
    request: RunSubmissionRequest,
    owner_sub: Owner,
    repository: Repository,
    settings: Annotated[Settings, Depends(get_settings)],
    byok: EffectiveBYOK,
    request_byok: Annotated[dict[str, Any], Depends(get_request_byok)],
    dispatcher: Dispatcher,
    idempotency_key: Annotated[
        str | None,
        Header(alias="Idempotency-Key", max_length=255),
    ] = None,
) -> ResearchRun:
    run_request = ResearchRunRequest(
        workspace_id=workspace_id,
        question=request.question,
        max_sources=request.max_sources,
        max_tool_calls=request.max_tool_calls,
        max_runtime_seconds=request.max_runtime_seconds,
    )
    encrypted_byok = _encrypt_transient_byok(request_byok, settings, owner_sub)
    try:
        sig = inspect.signature(repository.create_run)
        if "encrypted_byok" in sig.parameters:
            run = repository.create_run(
                owner_sub,
                run_request,
                idempotency_key,
                encrypted_byok=encrypted_byok,
            )
        else:
            run = repository.create_run(owner_sub, run_request, idempotency_key)
    except ValueError as error:
        message = str(error)
        if message == "Research workspace not found":
            raise HTTPException(404, message) from error
        raise HTTPException(409, message) from error

    notify_if_configured(settings, byok, dispatcher)
    return run


@router.get(
    "/workspaces/{workspace_id}/runs",
    response_model=list[ResearchRunResponse],
)
def list_workspace_runs(
    workspace_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> list[ResearchRun]:
    runs = repository.list_workspace_runs(workspace_id, owner_sub)
    if runs is None:
        raise HTTPException(404, "Research workspace not found")
    return runs


@router.get("/runs/{run_id}", response_model=ResearchRunResponse)
def get_research_run(
    run_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> ResearchRun:
    run = repository.get_run(run_id, owner_sub)
    if run is None:
        raise HTTPException(404, "Research run not found")
    return run


@router.get("/runs/{run_id}/events", response_model=list[ResearchRunEvent])
def list_research_run_events(
    run_id: UUID,
    owner_sub: Owner,
    repository: Repository,
    after_event_id: Annotated[int, Query(ge=0)] = 0,
) -> list[dict[str, Any]]:
    if repository.get_run(run_id, owner_sub) is None:
        raise HTTPException(404, "Research run not found")
    return repository.list_run_events(run_id, owner_sub, after_event_id)


@router.post("/runs/{run_id}/cancel", response_model=ResearchRunResponse)
def cancel_research_run(
    run_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> ResearchRun:
    run = repository.cancel_run(run_id, owner_sub)
    if run is None:
        raise HTTPException(404, "Research run not found")
    return run


@router.get("/runs/{run_id}/draft", response_model=ResearchPaperDraft)
def get_run_paper_draft(
    run_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> ResearchPaperDraft:
    if repository.get_run(run_id, owner_sub) is None:
        raise HTTPException(404, "Research run not found")
    draft = repository.get_draft_for_run(run_id, owner_sub)
    if draft is None:
        raise HTTPException(404, "Research paper draft not found")
    return draft


@router.get(
    "/workspaces/{workspace_id}/paper-drafts",
    response_model=list[ResearchPaperDraft],
)
def list_workspace_paper_drafts(
    workspace_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> list[ResearchPaperDraft]:
    drafts = repository.list_workspace_drafts(workspace_id, owner_sub)
    if drafts is None:
        raise HTTPException(404, "Research workspace not found")
    return drafts


@router.get("/paper-drafts/{draft_id}", response_model=ResearchPaperDraft)
def get_research_paper_draft(
    draft_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> ResearchPaperDraft:
    draft = repository.get_paper_draft(draft_id, owner_sub)
    if draft is None:
        raise HTTPException(404, "Research paper draft not found")
    return draft


@router.patch("/paper-drafts/{draft_id}", response_model=ResearchPaperDraft)
def update_research_paper_draft(
    draft_id: UUID,
    request: DraftUpdateRequest,
    owner_sub: Owner,
    repository: Repository,
) -> ResearchPaperDraft:
    if request.title is None and request.sections is None:
        raise HTTPException(422, "Provide at least title or sections to update")

    sections = (
        [PaperSection.model_validate(sec.model_dump()) for sec in request.sections]
        if request.sections is not None
        else None
    )
    try:
        draft = repository.update_paper_draft(
            draft_id,
            owner_sub,
            title=request.title,
            sections=sections,
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if draft is None:
        raise HTTPException(404, "Research paper draft not found")
    return draft


@router.post("/paper-drafts/{draft_id}/review", response_model=ResearchPaperDraft)
def review_research_paper_draft(
    draft_id: UUID,
    request: DraftReviewRequest,
    owner_sub: Owner,
    repository: Repository,
) -> ResearchPaperDraft:
    try:
        draft = repository.review_paper_draft(
            draft_id,
            owner_sub,
            DraftReviewStatus(request.review_status),
        )
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    if draft is None:
        raise HTTPException(404, "Research paper draft not found")
    return draft


@router.get("/paper-drafts/{draft_id}/export")
def export_research_paper_draft(
    draft_id: UUID,
    owner_sub: Owner,
    repository: Repository,
    output_format: Annotated[
        PaperOutputFormat,
        Query(),
    ] = PaperOutputFormat.MARKDOWN,
) -> Response:
    draft = repository.get_paper_draft(draft_id, owner_sub)
    if draft is None:
        raise HTTPException(404, "Research paper draft not found")
    if draft.review_status != DraftReviewStatus.APPROVED:
        raise HTTPException(409, "Only an approved paper draft can be exported")

    sources = repository.list_sources(draft.workspace_id, owner_sub) or []
    content = render_paper_draft(draft, output_format, sources=sources)
    ext = _EXPORT_EXTENSIONS[output_format]
    filename = f"research-draft-{draft.draft_id}.{ext}"
    return Response(
        content=content,
        media_type=CONTENT_TYPES[output_format],
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# =========================================================================
# 5. Multi-Turn Cited Workspace Chat (JSON + SSE)
# =========================================================================


@router.post(
    "/workspaces/{workspace_id}/threads",
    response_model=ChatThreadResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_chat_thread(
    workspace_id: UUID,
    request: ChatThreadCreateRequest,
    owner_sub: Owner,
    repository: Repository,
) -> dict[str, Any]:
    try:
        return repository.create_chat_thread(
            workspace_id,
            owner_sub,
            title=request.title,
            source_ids=request.source_ids,
        )
    except ValueError as error:
        message = str(error)
        if message == "Research workspace not found":
            raise HTTPException(404, message) from error
        raise HTTPException(422, message) from error


@router.get(
    "/workspaces/{workspace_id}/threads",
    response_model=list[ChatThreadResponse],
)
def list_chat_threads(
    workspace_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> list[dict[str, Any]]:
    threads = repository.list_chat_threads(workspace_id, owner_sub)
    if threads is None:
        raise HTTPException(404, "Research workspace not found")
    return threads


@router.delete(
    "/threads/{thread_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_chat_thread(
    thread_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> Response:
    if not repository.delete_chat_thread(thread_id, owner_sub):
        raise HTTPException(404, "Chat thread not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/threads/{thread_id}/messages",
    response_model=list[ChatMessageResponse],
)
def list_chat_messages(
    thread_id: UUID,
    owner_sub: Owner,
    repository: Repository,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[dict[str, Any]]:
    messages = repository.list_chat_messages(thread_id, owner_sub, limit=limit)
    if messages is None:
        raise HTTPException(404, "Chat thread not found")
    return messages


@router.post(
    "/threads/{thread_id}/messages",
    response_model=ChatMessageResponse,
)
def send_chat_message(
    thread_id: UUID,
    request: ChatMessageRequest,
    owner_sub: Owner,
    repository: Repository,
    rag: Annotated[RagService, Depends(get_rag_service)],
    discovery: Annotated[
        ResearchDiscoveryService,
        Depends(get_research_discovery_service),
    ],
    byok: EffectiveBYOK,
) -> ChatMessageResponse:
    thread = repository.get_chat_thread(thread_id, owner_sub)
    if thread is None:
        raise HTTPException(404, "Chat thread not found")

    prior_messages = repository.list_chat_messages(thread_id, owner_sub, limit=20) or []
    history = [
        {"role": str(msg["role"]), "content": str(msg["content"])}
        for msg in prior_messages
        if msg.get("role") in {"user", "assistant"}
    ]

    repository.append_chat_message(
        thread_id,
        owner_sub,
        role="user",
        content=request.content,
    )

    effective_source_ids: list[UUID] | None = (
        request.source_ids
        if request.source_ids is not None
        else (thread.get("source_ids") or None)
    )
    doc_ids = [str(sid) for sid in effective_source_ids] if effective_source_ids else None
    workspace_id = UUID(str(thread["workspace_id"]))

    # Zero-PDF Assistant & Auto-Search: when a workspace has no indexed sources yet,
    # automatically search scholarly indexes before answering.
    if not effective_source_ids and len(request.content.strip()) >= 3:
        existing_sources = repository.list_sources(workspace_id, owner_sub) or []
        if not existing_sources:
            try:
                discovery.discover(
                    workspace_id,
                    owner_sub,
                    DiscoverRequest(
                        query=request.content.strip()[:300],
                        providers=["openalex", "arxiv", "crossref", "semantic_scholar"],
                        limit_per_provider=4,
                        max_results=8,
                    ),
                )
            except Exception:
                logger.debug(
                    "Auto-discovery skipped on empty workspace %s",
                    workspace_id,
                    exc_info=True,
                )

    try:
        answer_result = rag.answer(
            request.content,
            document_ids=doc_ids,
            owner_id=owner_sub,
            workspace_id=workspace_id,
            source_ids=effective_source_ids,
            conversation_history=history,
            top_k=request.top_k,
            byok=byok,
            allow_assistant_fallback=not bool(effective_source_ids),
        )
    except HTTPException:
        raise
    except Exception as error:
        raise _to_llm_http_error(error, "Workspace chat") from error

    saved_assistant = repository.append_chat_message(
        thread_id,
        owner_sub,
        role="assistant",
        content=str(answer_result.get("answer") or "No answer was generated."),
        citations=list(answer_result.get("citations") or []),
        evidence_ids=list(answer_result.get("evidence_ids") or []),
        provider_used=answer_result.get("provider"),
        model_used=answer_result.get("model"),
    )
    return ChatMessageResponse(**saved_assistant)


@router.post("/threads/{thread_id}/messages/stream")
def stream_chat_message(
    thread_id: UUID,
    request: ChatMessageRequest,
    owner_sub: Owner,
    repository: Repository,
    rag: Annotated[RagService, Depends(get_rag_service)],
    discovery: Annotated[
        ResearchDiscoveryService,
        Depends(get_research_discovery_service),
    ],
    byok: EffectiveBYOK,
) -> StreamingResponse:
    thread = repository.get_chat_thread(thread_id, owner_sub)
    if thread is None:
        raise HTTPException(404, "Chat thread not found")

    prior_messages = repository.list_chat_messages(thread_id, owner_sub, limit=20) or []
    history = [
        {"role": str(msg["role"]), "content": str(msg["content"])}
        for msg in prior_messages
        if msg.get("role") in {"user", "assistant"}
    ]

    repository.append_chat_message(
        thread_id,
        owner_sub,
        role="user",
        content=request.content,
    )

    effective_source_ids: list[UUID] | None = (
        request.source_ids
        if request.source_ids is not None
        else (thread.get("source_ids") or None)
    )
    doc_ids = [str(sid) for sid in effective_source_ids] if effective_source_ids else None
    workspace_id = UUID(str(thread["workspace_id"]))
    is_byok_active = bool(byok and byok.normalized_keys())

    auto_discovered_count = 0
    if not effective_source_ids and len(request.content.strip()) >= 3:
        existing_sources = repository.list_sources(workspace_id, owner_sub) or []
        if not existing_sources:
            try:
                disc_sources, _, _ = discovery.discover(
                    workspace_id,
                    owner_sub,
                    DiscoverRequest(
                        query=request.content.strip()[:300],
                        providers=["openalex", "arxiv", "crossref", "semantic_scholar"],
                        limit_per_provider=4,
                        max_results=8,
                    ),
                )
                auto_discovered_count = len(disc_sources)
            except Exception:
                logger.debug(
                    "Auto-discovery skipped on empty workspace %s",
                    workspace_id,
                    exc_info=True,
                )

    try:
        answer_events = rag.stream_answer(
            request.content,
            document_ids=doc_ids,
            owner_id=owner_sub,
            workspace_id=workspace_id,
            source_ids=effective_source_ids,
            conversation_history=history,
            top_k=request.top_k,
            byok=byok,
            allow_assistant_fallback=not bool(effective_source_ids),
        )
    except HTTPException:
        raise
    except Exception as error:
        raise _to_llm_http_error(error, "Streaming workspace chat") from error

    def encode_events() -> Iterator[str]:
        chunks_collected: list[str] = []
        final_citations: list[dict[str, Any]] = []
        provider_used: str | None = None
        model_used: str | None = None

        yield _sse_frame(
            "meta",
            {
                "thread_id": str(thread_id),
                "workspace_id": str(workspace_id),
                "is_byok": is_byok_active,
                "auto_discovered_sources": auto_discovered_count,
            },
        )
        try:
            for event_name, payload in answer_events:
                if event_name == "answer_chunk":
                    text_piece = str(payload.get("text", ""))
                    if text_piece:
                        chunks_collected.append(text_piece)
                    yield _sse_frame("answer_chunk", {"text": text_piece})
                elif event_name == "citations":
                    final_citations = list(payload.get("citations") or [])
                    provider_used = payload.get("provider")
                    model_used = payload.get("model")
                    if provider_used or model_used:
                        yield _sse_frame(
                            "meta",
                            {
                                "thread_id": str(thread_id),
                                "workspace_id": str(workspace_id),
                                "provider": provider_used,
                                "model": model_used,
                                "is_byok": is_byok_active,
                            },
                        )
                    yield _sse_frame("citations", payload)
                else:
                    yield _sse_frame(event_name, payload)

            full_answer = (
                "".join(chunks_collected).strip() or "No answer was generated."
            )
            saved_msg = repository.append_chat_message(
                thread_id,
                owner_sub,
                role="assistant",
                content=full_answer,
                citations=final_citations,
                evidence_ids=[],
                provider_used=provider_used,
                model_used=model_used,
            )
            validated = ChatMessageResponse(**saved_msg).model_dump(mode="json")
            yield _sse_frame("message_saved", validated)
        except Exception as error:
            if _is_quota_exception(error):
                logger.warning("LLM quota exhausted during streaming workspace chat")
                yield _sse_frame(
                    "error",
                    {
                        "detail": (
                            "AI provider API quota exhausted; wait and retry "
                            "or attach a BYOK key"
                        )
                    },
                )
            else:
                logger.exception("Streaming workspace chat failed")
                yield _sse_frame(
                    "error",
                    {"detail": "Workspace chat streaming failed"},
                )

    return StreamingResponse(
        encode_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# =========================================================================
# 6. Dual-Mode BYOK Vault & Orchestrator Telemetry
# =========================================================================


@router.get("/byok/keys", response_model=list[BYOKKeyInfoResponse])
def list_byok_keys(
    owner_sub: Owner,
    repository: Repository,
) -> list[dict[str, Any]]:
    return repository.list_user_byok_keys(owner_sub)


@router.post(
    "/byok/keys",
    response_model=BYOKKeyInfoResponse,
    status_code=status.HTTP_201_CREATED,
)
def save_byok_key(
    request: BYOKKeySaveRequest,
    owner_sub: Owner,
    repository: Repository,
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    try:
        return repository.save_user_byok_key(
            owner_sub,
            provider=request.provider,
            api_key=request.api_key,
            master_secret=settings.byok_master_key,
            label=request.label,
            base_url=request.base_url,
            default_model=request.default_model,
            rpm_limit=request.rpm_limit,
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.delete(
    "/byok/keys/{key_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_byok_key(
    key_id: UUID,
    owner_sub: Owner,
    repository: Repository,
) -> Response:
    if not repository.delete_user_byok_key(key_id, owner_sub):
        raise HTTPException(404, "BYOK API key not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/byok/settings")
def get_byok_settings(
    owner_sub: Owner,
    repository: Repository,
) -> dict[str, Any]:
    return dict(repository.get_user_byok_settings(owner_sub))


@router.put("/byok/settings")
def update_byok_settings(
    request: BYOKSettingsUpdateRequest,
    owner_sub: Owner,
    repository: Repository,
) -> dict[str, Any]:
    try:
        updated = repository.update_user_byok_settings(
            owner_sub,
            strict_byok=request.strict_byok,
            preferred_provider=request.preferred_provider,
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return dict(updated)


@router.post("/byok/verify")
def verify_byok_key(
    request: BYOKVerifyRequest,
    _owner_sub: Owner,
    orchestrator: Orchestrator,
) -> dict[str, Any]:
    return orchestrator.verify_single_key(
        request.provider,
        request.api_key,
        model=request.model,
    )


@router.get("/orchestrator/health")
def get_research_orchestrator_health(
    _owner_sub: Owner,
    orchestrator: Orchestrator,
) -> dict[str, Any]:
    return orchestrator.pool_health_snapshot()
