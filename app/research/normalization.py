import re
from html.parser import HTMLParser
from pathlib import PurePosixPath
from urllib.parse import urlsplit
from uuid import UUID

from app.research.fetcher import FetchedPage
from app.research.models import EvidenceLocator, EvidenceSpan
from app.services.pdf_ingestion import validate_pdf_upload

DEFAULT_MAX_EVIDENCE_CHARACTERS = 1200

BLOCK_TAGS = {
    "article",
    "blockquote",
    "br",
    "div",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "main",
    "p",
    "pre",
    "section",
    "td",
    "th",
    "tr",
}
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
IGNORED_TAGS = {
    "canvas",
    "head",
    "iframe",
    "noscript",
    "object",
    "script",
    "style",
    "svg",
    "template",
}
SENTENCE_BOUNDARY_PATTERN = re.compile(r"[.!?][\"')\]]*\s+")
MARKDOWN_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
PDF_SECTION_HEADING_PATTERN = re.compile(
    r"^(?:"
    r"(?:[1-9]\d*(?:\.\d+)*|[IVXLC]+)\.?\s+[A-Z][A-Za-z0-9 ,:&/\-]{1,75}"
    r"|"
    r"(?:Abstract|Introduction|Background|Related Work|Literature Review|"
    r"Materials and Methods|Methodology|Methods|Experimental Setup|Experiments|"
    r"Results|Results and Discussion|Discussion|Findings|Limitations|"
    r"Conclusion|Conclusions|Acknowledgments|References|Appendix)"
    r")$",
    re.IGNORECASE,
)


class _VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str | None, str]] = []
        self.section: str | None = None
        self.block_tag: str | None = None
        self.buffer: list[str] = []
        self.ignored_stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.ignored_stack:
            if tag in IGNORED_TAGS:
                self.ignored_stack.append(tag)
            return
        if tag in IGNORED_TAGS:
            self._flush()
            self.ignored_stack.append(tag)
        elif tag in BLOCK_TAGS:
            self._flush()
            self.block_tag = tag
        else:
            self.buffer.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if self.ignored_stack:
            if tag in self.ignored_stack:
                while self.ignored_stack:
                    ignored_tag = self.ignored_stack.pop()
                    if ignored_tag == tag:
                        break
            return
        if tag in BLOCK_TAGS:
            self._flush()
        else:
            self.buffer.append(" ")

    def handle_data(self, data: str) -> None:
        if not self.ignored_stack:
            self.buffer.append(data)

    def close(self) -> None:
        super().close()
        self._flush()

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self.buffer)).strip()
        tag = self.block_tag
        self.buffer.clear()
        self.block_tag = None
        if not text:
            return
        if tag in HEADING_TAGS:
            self.section = text[:1000]
        self.blocks.append((self.section, text))


def normalize_fetched_page(
    page: FetchedPage,
    source_id: UUID,
    max_evidence_characters: int = DEFAULT_MAX_EVIDENCE_CHARACTERS,
    max_pdf_pages: int = 1000,
    max_extracted_characters: int = 500_000,
) -> list[EvidenceSpan]:
    if not 1 <= max_evidence_characters <= 100_000:
        raise ValueError("Evidence span size must be between 1 and 100000 characters")
    content_type = page.content_type.partition(";")[0].strip().casefold()
    blocks: list[tuple[str | None, int | None, str]]
    if content_type == "application/pdf":
        filename = PurePosixPath(urlsplit(page.url).path).name
        if not filename.casefold().endswith(".pdf"):
            filename = "research-source.pdf"
        pdf_pages = validate_pdf_upload(
            filename,
            page.content,
            max_bytes=max(1, len(page.content)),
            max_pages=max_pdf_pages,
            max_extracted_characters=max_extracted_characters,
        )
        blocks = _extract_pdf_blocks(pdf_pages)
        extraction_method = "pdf_text"
    elif content_type in {"text/html", "application/xhtml+xml"}:
        content = page.decode()
        parser = _VisibleTextParser()
        parser.feed(content)
        parser.close()
        blocks = [(section, None, text) for section, text in parser.blocks]
        extraction_method = "html_visible_text"
    else:
        content = page.decode()
        blocks = _extract_plain_text_blocks(content)
        extraction_method = "plain_text"

    spans: list[EvidenceSpan] = []
    page_offsets: dict[int | None, int] = {}
    for section, evidence_page, text in blocks:
        offset = page_offsets.get(evidence_page, 0)
        for start, end in _split_text(text, max_evidence_characters):
            excerpt = text[start:end]
            if not excerpt:
                continue
            absolute_start = offset + start
            spans.append(
                EvidenceSpan(
                    source_id=source_id,
                    locator=EvidenceLocator(
                        page=evidence_page,
                        section=section,
                        start_offset=absolute_start,
                        end_offset=absolute_start + len(excerpt),
                    ),
                    text=excerpt,
                    extraction_method=extraction_method,
                )
            )
        page_offsets[evidence_page] = offset + len(text) + 1
    return spans


def _extract_pdf_blocks(
    pdf_pages: list[tuple[int, str]],
) -> list[tuple[str | None, int | None, str]]:
    blocks: list[tuple[str | None, int | None, str]] = []
    current_section: str | None = None
    for page_number, page_text in pdf_pages:
        if not page_text.strip():
            continue
        for raw_paragraph in re.split(r"\n\s*\n", page_text):
            lines = [
                re.sub(r"[ \t]+", " ", line).strip()
                for line in raw_paragraph.splitlines()
                if line.strip()
            ]
            if not lines:
                continue
            if len(lines) == 1 and _is_pdf_heading(lines[0]):
                current_section = lines[0][:1000]
                blocks.append((current_section, page_number, lines[0]))
                continue
            if len(lines) > 1 and _is_pdf_heading(lines[0]):
                current_section = lines[0][:1000]
                blocks.append((current_section, page_number, lines[0]))
                body = " ".join(lines[1:]).strip()
                if body:
                    blocks.append((current_section, page_number, body))
                continue
            paragraph_text = " ".join(lines).strip()
            if paragraph_text:
                blocks.append((current_section, page_number, paragraph_text))
    return blocks


def _is_pdf_heading(line: str) -> bool:
    if len(line) > 85 or line.endswith((".", "?", "!", ";", ",")):
        return False
    return bool(PDF_SECTION_HEADING_PATTERN.match(line))


def _extract_plain_text_blocks(content: str) -> list[tuple[str | None, int | None, str]]:
    blocks: list[tuple[str | None, int | None, str]] = []
    current_section: str | None = None
    for line in content.splitlines():
        cleaned = re.sub(r"\s+", " ", line).strip()
        if not cleaned:
            continue
        heading_match = MARKDOWN_HEADING_PATTERN.match(cleaned)
        if heading_match:
            current_section = heading_match.group(2).strip()[:1000]
            blocks.append((current_section, None, current_section))
        else:
            blocks.append((current_section, None, cleaned))
    return blocks


def _split_text(text: str, maximum: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    length = len(text)
    start = 0
    while start < length and text[start].isspace():
        start += 1
    while start < length:
        end = min(start + maximum, length)
        if end < length:
            end = _choose_split_boundary(text, start, end, maximum)
        trimmed_end = end
        while trimmed_end > start and text[trimmed_end - 1].isspace():
            trimmed_end -= 1
        if trimmed_end > start:
            spans.append((start, trimmed_end))
        start = max(end, start + 1) if end == start else end
        while start < length and text[start].isspace():
            start += 1
    return spans


def _choose_split_boundary(text: str, start: int, window_end: int, maximum: int) -> int:
    min_preferred = start + max(1, maximum // 3)

    # 1. Paragraph break (\n\n) or line break (\n)
    para_break = text.rfind("\n\n", min_preferred, window_end + 1)
    if para_break > start:
        return para_break
    line_break = text.rfind("\n", min_preferred, window_end + 1)
    if line_break > start:
        return line_break

    # 2. Last complete sentence boundary within [min_preferred, window_end + 1]
    window_slice = text[start : min(len(text), window_end + 1)]
    last_sentence_end = -1
    for match in SENTENCE_BOUNDARY_PATTERN.finditer(window_slice):
        candidate = start + match.end() - 1
        if min_preferred <= candidate <= window_end:
            # Split right before trailing whitespace of the sentence boundary
            punct_end = candidate
            while punct_end > start and text[punct_end - 1].isspace():
                punct_end -= 1
            if punct_end >= min_preferred:
                last_sentence_end = punct_end
    if last_sentence_end > start:
        return last_sentence_end

    # 3. Word boundary fallback (preserves exact space-splitting behavior)
    split_at = text.rfind(" ", start + 1, window_end + 1)
    if split_at > start and split_at <= window_end:
        return split_at
    return window_end
