import re
from html.parser import HTMLParser
from pathlib import PurePosixPath
from urllib.parse import urlsplit
from uuid import UUID

from app.research.fetcher import FetchedPage
from app.research.models import EvidenceLocator, EvidenceSpan
from app.services.pdf_ingestion import validate_pdf_upload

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
    max_evidence_characters: int = 5000,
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
        blocks = [(None, page_number, text) for page_number, text in pdf_pages if text.strip()]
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
        blocks = [
            (None, None, re.sub(r"\s+", " ", line).strip())
            for line in content.splitlines()
            if line.strip()
        ]
        extraction_method = "plain_text"

    spans: list[EvidenceSpan] = []
    page_offsets: dict[int | None, int] = {}
    for section, evidence_page, text in blocks:
        offset = page_offsets.get(evidence_page, 0)
        for start, end in _split_text(text, max_evidence_characters):
            excerpt = text[start:end]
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


def _split_text(text: str, maximum: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + maximum, len(text))
        if end < len(text):
            split_at = text.rfind(" ", start + 1, end)
            if split_at > start:
                end = split_at
        spans.append((start, end))
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
    return spans
