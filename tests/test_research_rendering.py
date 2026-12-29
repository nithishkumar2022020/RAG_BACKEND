from datetime import date
from io import BytesIO
from uuid import uuid4

from docx import Document

from app.research.models import (
    PaperOutputFormat,
    PaperSection,
    ResearchAuthor,
    ResearchPaperDraft,
    ResearchSource,
    ResearchSourceKind,
    SourceAccessLevel,
)
from app.research.rendering import CONTENT_TYPES, render_paper_draft


def _draft(with_references: bool = False) -> ResearchPaperDraft:
    sections = [
        PaperSection(
            heading="Findings",
            content="A finding is supported [1].",
        )
    ]
    if with_references:
        sections.append(
            PaperSection(
                heading="References",
                content=(
                    r"[1] A\. Researcher, B\. Scholar (2024). "
                    r"Evidence from marine sampling. DOI: 10.1234/example "
                    r"https://doi.org/10.1234/example"
                ),
            )
        )
    return ResearchPaperDraft(
        workspace_id=uuid4(),
        run_id=uuid4(),
        title="Evidence & outcomes",
        sections=sections,
    )


def test_markdown_and_latex_render_titles_sections_and_escaped_content():
    draft = _draft()

    markdown = render_paper_draft(draft, PaperOutputFormat.MARKDOWN).decode()
    latex = render_paper_draft(draft, PaperOutputFormat.LATEX).decode()

    assert "# Evidence & outcomes" in markdown
    assert "## Findings\n\nA finding is supported [1]." in markdown
    assert r"\usepackage{hyperref}" in latex
    assert r"\title{Evidence \& outcomes}" in latex
    assert r"\section{Findings}" in latex
    assert "[1]" in latex


def test_docx_renderer_creates_a_readable_word_document():
    content = render_paper_draft(_draft(), PaperOutputFormat.DOCX)

    document = Document(BytesIO(content))

    assert document.paragraphs[0].text == "Evidence & outcomes"
    assert "A finding is supported [1]." in [paragraph.text for paragraph in document.paragraphs]


def test_bibtex_renderer_formats_scholarly_and_web_sources_and_parses_fallback_references():
    assert CONTENT_TYPES[PaperOutputFormat.BIBTEX] == "application/x-bibtex; charset=utf-8"
    workspace_id = uuid4()
    sources = [
        ResearchSource(
            workspace_id=workspace_id,
            kind=ResearchSourceKind.SCHOLARLY_RECORD,
            title="Neural Retrieval & Grounded Synthesis",
            canonical_url="https://doi.org/10.1145/1234567",
            open_access_url="https://arxiv.org/pdf/2405.00001",
            doi="10.1145/1234567",
            authors=[
                ResearchAuthor(name="Ada Lovelace"),
                ResearchAuthor(name="Alan Turing"),
            ],
            publisher="Journal of AI Research",
            published_at=date(2024, 5, 1),
            access_level=SourceAccessLevel.FULL_TEXT,
        ),
        ResearchSource(
            workspace_id=workspace_id,
            kind=ResearchSourceKind.WEB_PAGE,
            title="Public Dataset Documentation",
            canonical_url="https://dataset.example.org/docs",
            publisher="Open Data Consortium",
            published_at=date(2023, 8, 12),
            access_level=SourceAccessLevel.FULL_TEXT,
        ),
    ]

    bibtex = render_paper_draft(_draft(), PaperOutputFormat.BIBTEX, sources=sources).decode()
    assert "@article{lovelace2024neural," in bibtex
    assert r"title = {{Neural Retrieval \& Grounded Synthesis}}" in bibtex
    assert "author = {Ada Lovelace and Alan Turing}" in bibtex
    assert "journal = {Journal of AI Research}" in bibtex
    assert "doi = {10.1145/1234567}" in bibtex
    assert "url = {https://arxiv.org/pdf/2405.00001}" in bibtex
    assert "@misc{consortium2023public," in bibtex

    fallback_bib = render_paper_draft(_draft(with_references=True), PaperOutputFormat.BIBTEX).decode()
    assert "@article{" in fallback_bib
    assert "Evidence from marine sampling" in fallback_bib
    assert "doi = {10.1234/example}" in fallback_bib
    assert "year = {2024}" in fallback_bib

    markdown_with_sources = render_paper_draft(
        _draft(),
        PaperOutputFormat.MARKDOWN,
        sources=sources,
    ).decode()
    assert "## References" in markdown_with_sources
    assert "Ada Lovelace, Alan Turing (2024)." in markdown_with_sources
