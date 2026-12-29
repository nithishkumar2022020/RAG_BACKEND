from hashlib import sha256
from itertools import pairwise
from uuid import uuid4

import pytest

from app.research.fetcher import FetchedPage
from app.research.normalization import DEFAULT_MAX_EVIDENCE_CHARACTERS, normalize_fetched_page


def _page(content: bytes, content_type: str = "text/html") -> FetchedPage:
    return FetchedPage(
        url="https://example.org/article",
        content_type=content_type,
        content=content,
        content_sha256=sha256(content).hexdigest(),
    )


def _build_simple_pdf(lines: list[str]) -> bytes:
    ops = ["BT /F1 11 Tf 72 740 Td"]
    for idx, line in enumerate(lines):
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx == 0:
            ops.append(f"({escaped}) Tj")
        else:
            ops.append(f"0 -16 Td ({escaped}) Tj")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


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


def test_default_normalization_splits_long_sections_at_sentence_boundaries_near_1200_chars():
    assert DEFAULT_MAX_EVIDENCE_CHARACTERS == 1200
    sentence = "Empirical trials demonstrate reproducible gains across independent cohorts. "
    long_paragraph = sentence * 45  # ~3,420 characters
    html = f"<html><body><h2>Results</h2><p>{long_paragraph}</p></body></html>".encode()

    spans = normalize_fetched_page(_page(html), uuid4())

    body_spans = [span for span in spans if span.text != "Results"]
    assert len(body_spans) >= 3
    for span in body_spans:
        assert len(span.text) <= 1200
        assert span.text.endswith(".")
        assert span.locator.section == "Results"
        assert span.locator.end_offset - span.locator.start_offset == len(span.text)
    for prev, curr in pairwise(body_spans):
        assert curr.locator.start_offset > prev.locator.end_offset


def test_pdf_normalization_extracts_page_anchored_text_and_detects_sections():
    content = _build_simple_pdf(
        [
            "1. Introduction",
            "The paper reports evidence on sample outcomes.",
        ]
    )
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
    assert any(span.locator.section == "1. Introduction" for span in spans)
    assert all(span.extraction_method == "pdf_text" for span in spans)


def test_markdown_plain_text_tracks_section_headings():
    md = b"# Methodology\nCohort selection used randomized stratification."
    spans = normalize_fetched_page(_page(md, "text/markdown"), uuid4())

    assert len(spans) == 2
    assert spans[1].locator.section == "Methodology"
    assert spans[1].text == "Cohort selection used randomized stratification."


def test_normalization_returns_no_evidence_for_empty_pages_and_validates_chunk_limit():
    page = _page(b"<html><body><script>not evidence</script></body></html>")

    assert normalize_fetched_page(page, uuid4()) == []
    with pytest.raises(ValueError, match="between 1 and 100000"):
        normalize_fetched_page(page, uuid4(), max_evidence_characters=0)
