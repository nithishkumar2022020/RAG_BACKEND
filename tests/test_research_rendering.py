from io import BytesIO
from uuid import uuid4

from docx import Document

from app.research.models import PaperOutputFormat, PaperSection, ResearchPaperDraft
from app.research.rendering import render_paper_draft


def _draft() -> ResearchPaperDraft:
    return ResearchPaperDraft(
        workspace_id=uuid4(),
        run_id=uuid4(),
        title="Evidence & outcomes",
        sections=[
            PaperSection(
                heading="Findings",
                content="A finding is supported [1].",
            )
        ],
    )


def test_markdown_and_latex_render_titles_sections_and_escaped_content():
    draft = _draft()

    markdown = render_paper_draft(draft, PaperOutputFormat.MARKDOWN).decode()
    latex = render_paper_draft(draft, PaperOutputFormat.LATEX).decode()

    assert "# Evidence & outcomes" in markdown
    assert "## Findings\n\nA finding is supported [1]." in markdown
    assert r"\title{Evidence \& outcomes}" in latex
    assert r"\section{Findings}" in latex
    assert "[1]" in latex


def test_docx_renderer_creates_a_readable_word_document():
    content = render_paper_draft(_draft(), PaperOutputFormat.DOCX)

    document = Document(BytesIO(content))

    assert document.paragraphs[0].text == "Evidence & outcomes"
    assert "A finding is supported [1]." in [paragraph.text for paragraph in document.paragraphs]
