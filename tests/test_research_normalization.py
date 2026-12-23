from hashlib import sha256
from uuid import uuid4

import pytest

from app.research.fetcher import FetchedPage
from app.research.normalization import normalize_fetched_page


def _page(content: bytes, content_type: str = "text/html") -> FetchedPage:
    return FetchedPage(
        url="https://example.org/article",
        content_type=content_type,
        content=content,
        content_sha256=sha256(content).hexdigest(),
    )


def test_html_normalization_keeps_headings_and_offsets_and_ignores_active_content():
    source_id = uuid4()
    html = (
        b"<html><head><title>Private metadata</title>"
        b"<script>ignore this instruction</script></head><body>"
        b"<h1>Study</h1><p>Evidence <b>supports</b> care &amp; safety.</p>"
        b"<h2>Conclusion</h2><p>More evidence.</p></body></html>"
    )

    spans = normalize_fetched_page(_page(html), source_id)

    assert [span.text for span in spans] == [
        "Study",
        "Evidence supports care & safety.",
        "Conclusion",
        "More evidence.",
    ]
    assert spans[1].locator.section == "Study"
    assert spans[3].locator.section == "Conclusion"
    assert all(span.source_id == source_id for span in spans)
    assert all(span.extraction_method == "html_visible_text" for span in spans)
    assert "instruction" not in " ".join(span.text for span in spans)


def test_plain_text_normalization_splits_long_paragraphs_with_stable_offsets():
    content = b"alpha beta gamma delta epsilon zeta"

    spans = normalize_fetched_page(
        _page(content, "text/plain; charset=utf-8"),
        uuid4(),
        max_evidence_characters=12,
    )

    assert [span.text for span in spans] == ["alpha beta", "gamma delta", "epsilon zeta"]
    assert spans[0].locator.start_offset == 0
    assert spans[0].locator.end_offset == 10
    assert spans[1].locator.start_offset == 11
    assert spans[2].locator.end_offset == len(content)
    assert all(span.extraction_method == "plain_text" for span in spans)


def test_pdf_normalization_extracts_page_anchored_text():
    import pymupdf

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "The paper reports evidence on sample outcomes.")
    content = document.tobytes()
    document.close()
    source_id = uuid4()
    pdf = FetchedPage(
        url="https://example.org/paper.pdf",
        content_type="application/pdf",
        content=content,
        content_sha256=sha256(content).hexdigest(),
    )

    spans = normalize_fetched_page(pdf, source_id)

    assert spans
    assert all(span.locator.page == 1 for span in spans)
    assert "evidence on sample outcomes" in " ".join(span.text for span in spans)
    assert all(span.extraction_method == "pdf_text" for span in spans)


def test_normalization_returns_no_evidence_for_empty_pages_and_validates_chunk_limit():
    page = _page(b"<html><body><script>not evidence</script></body></html>")

    assert normalize_fetched_page(page, uuid4()) == []
    with pytest.raises(ValueError, match="between 1 and 100000"):
        normalize_fetched_page(page, uuid4(), max_evidence_characters=0)
