from uuid import UUID

from app.research.models import EvidenceLocator, EvidenceSpan
from app.services.pdf_ingestion import structure_aware_chunk_pages

MAX_EVIDENCE_SPAN_CHARACTERS = 5000
DEFAULT_EVIDENCE_CHUNK_SIZE = 1000
DEFAULT_EVIDENCE_CHUNK_OVERLAP = 200


def pdf_pages_to_evidence(
    pages: list[tuple[int, str]],
    source_id: UUID,
    extraction_method: str = "pymupdf_text",
    section: str | None = None,
    *,
    chunk_size: int = DEFAULT_EVIDENCE_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_EVIDENCE_CHUNK_OVERLAP,
) -> list[EvidenceSpan]:
    effective_size = min(max(1, chunk_size), MAX_EVIDENCE_SPAN_CHARACTERS)
    effective_overlap = min(max(0, chunk_overlap), max(0, effective_size - 1))

    structured_chunks = structure_aware_chunk_pages(
        str(source_id),
        "source.pdf",
        pages,
        size=effective_size,
        overlap=effective_overlap,
    )

    spans: list[EvidenceSpan] = []
    for chunk in structured_chunks:
        raw_section = section if section is not None else chunk.get("section")
        resolved_section = raw_section[:1000] if raw_section else None
        spans.append(
            EvidenceSpan(
                source_id=source_id,
                locator=EvidenceLocator(
                    page=chunk["page"],
                    section=resolved_section,
                    start_offset=chunk["start_offset"],
                    end_offset=chunk["end_offset"],
                ),
                text=chunk["text"],
                extraction_method=extraction_method,
            )
        )
    return spans
