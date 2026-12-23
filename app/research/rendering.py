from io import BytesIO

from docx import Document

from app.research.models import PaperOutputFormat, ResearchPaperDraft

CONTENT_TYPES = {
    PaperOutputFormat.MARKDOWN: "text/markdown; charset=utf-8",
    PaperOutputFormat.DOCX: (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ),
    PaperOutputFormat.LATEX: "application/x-latex; charset=utf-8",
}


def render_paper_draft(draft: ResearchPaperDraft, output_format: PaperOutputFormat) -> bytes:
    if output_format == PaperOutputFormat.MARKDOWN:
        return _render_markdown(draft).encode("utf-8")
    if output_format == PaperOutputFormat.LATEX:
        return _render_latex(draft).encode("utf-8")
    return _render_docx(draft)


def _render_markdown(draft: ResearchPaperDraft) -> str:
    sections = [f"# {draft.title}"]
    sections.extend(
        f"## {section.heading}\n\n{section.content}" for section in draft.sections
    )
    return "\n\n".join(sections) + "\n"


def _render_latex(draft: ResearchPaperDraft) -> str:
    sections = [
        r"\documentclass{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\title{" + _escape_latex(draft.title) + "}",
        r"\begin{document}",
        r"\maketitle",
    ]
    sections.extend(
        r"\section{" + _escape_latex(section.heading) + "}" + "\n"
        + "\n\n".join(_escape_latex(paragraph) for paragraph in section.content.split("\n\n"))
        for section in draft.sections
    )
    sections.append(r"\end{document}")
    return "\n\n".join(sections) + "\n"


def _render_docx(draft: ResearchPaperDraft) -> bytes:
    document = Document()
    document.add_heading(draft.title, level=0)
    for section in draft.sections:
        document.add_heading(section.heading, level=1)
        for paragraph in section.content.split("\n\n"):
            if paragraph:
                document.add_paragraph(paragraph)
    output = BytesIO()
    document.save(output)
    return output.getvalue()


def _escape_latex(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in value)
