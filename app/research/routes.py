from hashlib import sha256
from typing import Annotated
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

from app.core.config import Settings, get_settings
from app.research.api_models import (
    DiscoverRequest,
    DiscoverResponse,
    DraftReviewRequest,
    ResearchRunEvent,
    ResearchRunResponse,
    RunSubmissionRequest,
    WorkspaceResponse,
)
from app.research.dependencies import (
    get_research_discovery_service,
    get_research_rag_service,
    get_research_repository,
    require_research_owner,
)
from app.research.discovery import DiscoveryUnavailable, ResearchDiscoveryService
from app.research.ingestion import pdf_pages_to_evidence
from app.research.models import (
    DraftReviewStatus,
    EvidenceSpan,
    PaperOutputFormat,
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
from app.research.store import ResearchRepository
from app.services.pdf_ingestion import validate_pdf_upload
from app.stores.document_storage import create_document_storage

router = APIRouter(prefix="/api/v1/research", tags=["research"])
Owner = Annotated[str, Depends(require_research_owner)]
Repository = Annotated[ResearchRepository, Depends(get_research_repository)]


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
def list_workspaces(owner_sub: Owner, repository: Repository) -> list[ResearchWorkspace]:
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
                "providers": [provider_error.model_dump(mode="json") for provider_error in error.errors],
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
    analyze_visuals: Annotated[bool, Form()] = False,
) -> ResearchSource:
    if repository.get_workspace(workspace_id, owner_sub) is None:
        raise HTTPException(404, "Research workspace not found")
    content = file.file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(413, "PDF exceeds the configured upload size limit")
    filename = (file.filename or "research-source.pdf").replace("\\", "/").rsplit("/", 1)[-1]
    if not filename.casefold().endswith(".pdf"):
        raise HTTPException(422, "Only PDF files are supported")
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

    evidence = pdf_pages_to_evidence(pages, uuid4())
    if analyze_visuals:
        visual_pages = get_research_rag_service(settings).analyze_pdf_visuals(content)
        if sum(len(text) for _, text in pages) + sum(
            len(text) for _, text in visual_pages
        ) > settings.max_extracted_characters:
            raise HTTPException(422, "PDF exceeds the configured extracted-character limit")
        evidence.extend(
            pdf_pages_to_evidence(
                visual_pages,
                evidence[0].source_id if evidence else uuid4(),
                extraction_method="gemini_visual_analysis",
                section="Visual analysis",
            )
        )
    if not evidence:
        raise HTTPException(
            422,
            "No extractable PDF text was found; retry with analyze_visuals=true for scanned pages",
        )

    requested_source_id = evidence[0].source_id
    source = ResearchSource(
        source_id=requested_source_id,
        workspace_id=workspace_id,
        kind=ResearchSourceKind.UPLOADED_PDF,
        title=filename[:1000],
        access_level=SourceAccessLevel.USER_PROVIDED,
        content_sha256=sha256(content).hexdigest(),
    )
    stored_source = repository.add_source(source, owner_sub)
    storage = create_document_storage(settings)
    try:
        storage.save(str(stored_source.source_id), content)
    finally:
        storage.close()
    if stored_source.source_id != requested_source_id:
        evidence = [
            span.model_copy(update={"source_id": stored_source.source_id})
            for span in evidence
        ]
    repository.add_evidence(workspace_id, owner_sub, evidence)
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
    try:
        return repository.create_run(owner_sub, run_request, idempotency_key)
    except ValueError as error:
        message = str(error)
        if message == "Research workspace not found":
            raise HTTPException(404, message) from error
        raise HTTPException(409, message) from error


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
) -> list[dict]:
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
    content = render_paper_draft(draft, output_format)
    filename = f"research-draft-{draft.draft_id}.{output_format.value}"
    return Response(
        content=content,
        media_type=CONTENT_TYPES[output_format],
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
