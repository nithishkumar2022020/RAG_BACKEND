from uuid import UUID

from app.research.models import EvidenceLocator, EvidenceSpan

MAX_EVIDENCE_SPAN_CHARACTERS = 5000


def pdf_pages_to_evidence(
    pages: list[tuple[int, str]],
    source_id: UUID,
    extraction_method: str = "pymupdf_text",
    section: str | None = None,
) -> list[EvidenceSpan]:
    spans: list[EvidenceSpan] = []
    for page_number, text in pages:
        start = 0
        while start < len(text):
            end = min(start + MAX_EVIDENCE_SPAN_CHARACTERS, len(text))
            if end < len(text):
                split_at = text.rfind(" ", start + 1, end)
                if split_at > start:
                    end = split_at
            excerpt = text[start:end]
            spans.append(
                EvidenceSpan(
                    source_id=source_id,
                    locator=EvidenceLocator(
                        page=page_number,
                        section=section,
                        start_offset=start,
                        end_offset=end,
                    ),
                    text=excerpt,
                    extraction_method=extraction_method,
                )
            )
            start = end
            while start < len(text) and text[start].isspace():
                start += 1
    return spans
