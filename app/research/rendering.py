import re
from io import BytesIO

from docx import Document

from app.research.models import (
    PaperOutputFormat,
    ResearchPaperDraft,
    ResearchSource,
    ResearchSourceKind,
)

CONTENT_TYPES = {
    PaperOutputFormat.MARKDOWN: "text/markdown; charset=utf-8",
    PaperOutputFormat.DOCX: (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ),
    PaperOutputFormat.LATEX: "application/x-latex; charset=utf-8",
    PaperOutputFormat.BIBTEX: "application/x-bibtex; charset=utf-8",
}

_REFERENCE_LINE_PATTERN = re.compile(
    r"^(?:\[(?P<num>\d+)\]\s*|[-*]\s+)?(?P<rest>.+)$"
)
_YEAR_PATTERN = re.compile(r"\((?P<year>\d{4}|n\.d\.)\)\.\s*")
_DOI_PATTERN = re.compile(r"\bDOI:\s*(?P<doi>10\.\d{4,9}/\S+)", re.IGNORECASE)
_URL_PATTERN = re.compile(r"(?P<url>https?://\S+)")


def render_paper_draft(
    draft: ResearchPaperDraft,
    output_format: PaperOutputFormat,
    sources: list[ResearchSource] | None = None,
) -> bytes:
    if output_format == PaperOutputFormat.MARKDOWN:
        return _render_markdown(draft, sources).encode("utf-8")
    if output_format == PaperOutputFormat.LATEX:
        return _render_latex(draft, sources).encode("utf-8")
    if output_format == PaperOutputFormat.BIBTEX:
        return _render_bibtex(draft, sources).encode("utf-8")
    return _render_docx(draft)


def _render_markdown(
    draft: ResearchPaperDraft,
    sources: list[ResearchSource] | None = None,
) -> str:
    sections = [f"# {draft.title}"]
    sections.extend(
        f"## {section.heading}\n\n{section.content}" for section in draft.sections
    )
    has_references = any(
        "reference" in section.heading.casefold() or "bibliograph" in section.heading.casefold()
        for section in draft.sections
    )
    if sources and not has_references:
        ref_lines = []
        for idx, source in enumerate(sources, start=1):
            authors = ", ".join(author.name for author in source.authors[:3])
            if len(source.authors) > 3:
                authors += ", et al."
            author_label = authors or source.publisher or "Unknown author"
            year_label = str(source.published_at.year) if source.published_at else "n.d."
            doi_part = f" DOI: {source.doi}" if source.doi else ""
            url_part = f" {source.canonical_url}" if source.canonical_url else ""
            ref_lines.append(
                f"[{idx}] {author_label} ({year_label}). {source.title}.{doi_part}{url_part}".rstrip()
            )
        sections.append("## References\n\n" + "\n\n".join(ref_lines))
    return "\n\n".join(sections) + "\n"


def _render_latex(
    draft: ResearchPaperDraft,
    sources: list[ResearchSource] | None = None,
) -> str:
    sections = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{hyperref}",
        r"\title{" + _escape_latex(draft.title) + "}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
    ]
    sections.extend(
        r"\section{" + _escape_latex(section.heading) + "}" + "\n"
        + "\n\n".join(_escape_latex(paragraph) for paragraph in section.content.split("\n\n"))
        for section in draft.sections
    )
    has_references = any(
        "reference" in section.heading.casefold() or "bibliograph" in section.heading.casefold()
        for section in draft.sections
    )
    if sources and not has_references:
        bib_items = []
        for idx, source in enumerate(sources, start=1):
            authors = ", ".join(author.name for author in source.authors[:3])
            if len(source.authors) > 3:
                authors += ", et al."
            author_label = _escape_latex(authors or source.publisher or "Unknown author")
            year_label = str(source.published_at.year) if source.published_at else "n.d."
            title_label = _escape_latex(source.title)
            url_val = str(source.open_access_url or source.canonical_url or "")
            url_part = rf" \url{{{_escape_latex_url(url_val)}}}" if url_val else ""
            bib_items.append(
                rf"\bibitem{{ref{idx}}} {author_label} ({year_label}). "
                rf"\textit{{{title_label}}}.{url_part}"
            )
        sections.append(
            f"\\begin{{thebibliography}}{{{max(9, len(sources))}}}\n"
            + "\n".join(bib_items)
            + "\n\\end{thebibliography}"
        )
    sections.append(r"\end{document}")
    return "\n\n".join(sections) + "\n"


def _render_bibtex(
    draft: ResearchPaperDraft,
    sources: list[ResearchSource] | None = None,
) -> str:
    if sources is not None:
        if not sources:
            return f"% BibTeX bibliography for: {_clean_bibtex_comment(draft.title)}\n"
        used_keys: set[str] = set()
        entries = [
            _source_to_bibtex_entry(source, used_keys)
            for source in sources
        ]
        return "\n\n".join(entries) + "\n"
    return _draft_references_to_bibtex(draft)


def _source_to_bibtex_entry(source: ResearchSource, used_keys: set[str]) -> str:
    is_article = source.kind == ResearchSourceKind.SCHOLARLY_RECORD and bool(
        source.publisher or source.doi
    )
    entry_type = "article" if is_article else "misc"
    cite_key = _allocate_bibtex_key(
        first_author=source.authors[0].name if source.authors else (source.publisher or "source"),
        year=str(source.published_at.year) if source.published_at else "nd",
        title=source.title,
        used_keys=used_keys,
    )

    fields: list[tuple[str, str]] = [("title", f"{{{_escape_bibtex(source.title)}}}")]
    if source.authors:
        author_str = " and ".join(_escape_bibtex(author.name) for author in source.authors)
        fields.append(("author", author_str))
    if source.publisher:
        field_name = "journal" if entry_type == "article" else "howpublished"
        fields.append((field_name, _escape_bibtex(source.publisher)))
    if source.published_at:
        fields.append(("year", str(source.published_at.year)))
    if source.doi:
        fields.append(("doi", _escape_bibtex(source.doi)))
    target_url = source.open_access_url or source.canonical_url
    if target_url:
        fields.append(("url", str(target_url)))

    formatted_fields = ",\n".join(f"  {key} = {{{val}}}" for key, val in fields)
    return f"@{entry_type}{{{cite_key},\n{formatted_fields}\n}}"


def _draft_references_to_bibtex(draft: ResearchPaperDraft) -> str:
    ref_sections = [
        section
        for section in draft.sections
        if "reference" in section.heading.casefold()
        or "bibliograph" in section.heading.casefold()
    ]
    used_keys: set[str] = set()
    entries: list[str] = []

    for section in ref_sections:
        blocks = [
            block.strip()
            for block in re.split(r"\n\s*\n|\n(?=\[\d+\])", section.content)
            if block.strip()
        ]
        for block in blocks:
            normalized = re.sub(r"\\([\\`*_{}\[\]()#+.!|>~-])", r"\1", " ".join(block.split()))
            line_match = _REFERENCE_LINE_PATTERN.match(normalized)
            if not line_match:
                continue
            rest = line_match.group("rest").strip()
            url_match = _URL_PATTERN.search(rest)
            url_val = url_match.group("url").rstrip(".,;)") if url_match else None
            if url_match:
                rest = (rest[: url_match.start()] + rest[url_match.end() :]).strip()

            doi_match = _DOI_PATTERN.search(rest)
            doi_val = doi_match.group("doi").rstrip(".,;)") if doi_match else None
            if doi_match:
                rest = (rest[: doi_match.start()] + rest[doi_match.end() :]).strip()

            year_match = _YEAR_PATTERN.search(rest)
            if year_match:
                author_part = rest[: year_match.start()].strip().rstrip(".,")
                year_raw = year_match.group("year")
                year_val = year_raw if year_raw.isdigit() else None
                title_part = rest[year_match.end() :].strip().rstrip(".")
            else:
                author_part = ""
                year_val = None
                title_part = rest.rstrip(".")

            title_clean = title_part or normalized
            entry_type = "article" if doi_val else "misc"
            cite_key = _allocate_bibtex_key(
                first_author=author_part or "ref",
                year=year_val or "nd",
                title=title_clean,
                used_keys=used_keys,
            )
            fields: list[tuple[str, str]] = [("title", f"{{{_escape_bibtex(title_clean)}}}")]
            if author_part and author_part.casefold() != "unknown author":
                fields.append(("author", _escape_bibtex(author_part)))
            if year_val:
                fields.append(("year", year_val))
            if doi_val:
                fields.append(("doi", _escape_bibtex(doi_val)))
            if url_val:
                fields.append(("url", url_val))
            formatted_fields = ",\n".join(f"  {key} = {{{val}}}" for key, val in fields)
            entries.append(f"@{entry_type}{{{cite_key},\n{formatted_fields}\n}}")

    if entries:
        return "\n\n".join(entries) + "\n"

    cite_key = _allocate_bibtex_key(
        first_author="synqra",
        year=str(draft.updated_at.year),
        title=draft.title,
        used_keys=used_keys,
    )
    return (
        f"@misc{{{cite_key},\n"
        f"  title = {{{{{_escape_bibtex(draft.title)}}}}},\n"
        f"  year = {{{draft.updated_at.year}}}\n"
        f"}}\n"
    )


def _allocate_bibtex_key(
    *,
    first_author: str,
    year: str,
    title: str,
    used_keys: set[str],
) -> str:
    author_tokens = re.findall(r"[A-Za-z]+", first_author)
    surname = (author_tokens[-1] if author_tokens else "source").casefold()
    title_tokens = [
        tok.casefold()
        for tok in re.findall(r"[A-Za-z0-9]+", title)
        if tok.casefold() not in {"a", "an", "the", "of", "in", "on", "for", "and", "to"}
    ]
    keyword = title_tokens[0] if title_tokens else "work"
    base_key = f"{surname}{year}{keyword}"[:48]
    candidate = base_key
    suffix = ord("a")
    while candidate in used_keys:
        candidate = f"{base_key}{chr(suffix)}" if suffix <= ord("z") else f"{base_key}_{suffix}"
        suffix += 1
    used_keys.add(candidate)
    return candidate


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


def _escape_latex_url(value: str) -> str:
    return value.replace("%", r"\%").replace("#", r"\#").replace("{", "%7B").replace("}", "%7D")


def _escape_bibtex(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
    }
    cleaned = " ".join(value.split())
    return "".join(replacements.get(character, character) for character in cleaned)


def _clean_bibtex_comment(value: str) -> str:
    return " ".join(value.splitlines()).strip()
