import re
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from io import BytesIO
from math import sqrt
from typing import Any

import pypdfium2 as pdfium
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError, PdfStreamError

_CANONICAL_SECTION_NAMES = frozenset(
    {
        "abstract",
        "executive summary",
        "introduction",
        "background",
        "background and motivation",
        "motivation",
        "overview",
        "preliminaries",
        "problem statement",
        "problem formulation",
        "related work",
        "related works",
        "prior work",
        "literature review",
        "method",
        "methods",
        "methodology",
        "materials and methods",
        "proposed method",
        "proposed approach",
        "approach",
        "architecture",
        "system architecture",
        "system design",
        "implementation",
        "experimental setup",
        "experiments",
        "experimental results",
        "evaluation",
        "empirical evaluation",
        "results",
        "results and discussion",
        "findings",
        "analysis",
        "ablation study",
        "ablations",
        "case study",
        "discussion",
        "limitations",
        "threats to validity",
        "broader impact",
        "ethical considerations",
        "ethics statement",
        "conclusion",
        "conclusions",
        "conclusion and future work",
        "conclusions and future work",
        "future work",
        "summary",
        "acknowledgments",
        "acknowledgements",
        "funding",
        "references",
        "bibliography",
        "appendix",
        "appendices",
        "supplementary material",
    }
)

_ROMAN_NUMERAL_HEADING_RE = re.compile(
    r"^(?:I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV)\.\s+"
    r"(?P<body_roman>[A-Z][A-Za-z0-9,\-:()/&\s]{1,85})$"
)
_NUMBERED_HEADING_RE = re.compile(
    r"^(?P<num>(?:[1-9]|[12]\d)(?:\.\d{1,2}){0,3})(?P<dot>\.?)\s+"
    r"(?P<body>[A-Z][A-Za-z0-9,\-:()/&\s]{1,85})$"
)
_APPENDIX_HEADING_RE = re.compile(
    r"^(?:Appendix\s+[A-Z0-9]+(?:\s*[:.\-]\s*[A-Za-z0-9,\-:()/&\s]{1,70})?|"
    r"[A-F]\.\s+[A-Z][A-Za-z0-9,\-:()/&\s]{1,80})$",
    re.IGNORECASE,
)
_INLINE_SECTION_PREFIX_RE = re.compile(
    r"^(?P<head>Abstract|Keywords)\s*[:\u2014\u2013\-]\s+\S",
    re.IGNORECASE,
)
_NON_HEADING_STARTERS = (
    "we ",
    "this ",
    "these ",
    "there ",
    "it ",
    "in this ",
    "for example",
    "however,",
    "therefore,",
    "moreover,",
    "furthermore,",
)
_ABBREVIATIONS = frozenset(
    {
        "fig.",
        "figs.",
        "eq.",
        "eqs.",
        "sec.",
        "secs.",
        "tab.",
        "tabs.",
        "al.",
        "e.g.",
        "i.e.",
        "vs.",
        "cf.",
        "dr.",
        "prof.",
        "mr.",
        "mrs.",
        "ms.",
        "no.",
        "vol.",
        "pp.",
        "approx.",
        "inc.",
        "ltd.",
    }
)
_VISUAL_CAPTION_RE = re.compile(
    r"\b(?:fig(?:ure)?\.?\s*(?:[a-z]?\d+|[ivxlcdm]+)|"
    r"table\s*(?:[a-z]?\d+|[ivxlcdm]+)|"
    r"chart\s*\d+|diagram\s*\d+)\b",
    re.IGNORECASE,
)
_PDF_VECTOR_OP_RE = re.compile(
    rb"(?<![A-Za-z0-9_/])(?:m|l|c|v|y|h|re|S|s|f\*?|F|B\*?|b\*?)(?![A-Za-z0-9_*])"
)
_PDF_INLINE_IMAGE_RE = re.compile(rb"(?<![A-Za-z0-9_/])BI(?![A-Za-z0-9_])")


@dataclass(frozen=True)
class _SpanUnit:
    start: int
    end: int
    text: str
    is_heading: bool
    para_id: int


def chunk_text(text: str, size: int = 1000, overlap: int = 200) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")

    text = text.strip()
    step = size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunks.append(text[start : start + size].strip())
        if start + size >= len(text):
            break
    return chunks


def split_sentences(text: str) -> list[str]:
    sentences = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        normalized = " ".join(paragraph.split())
        sentences.extend(
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", normalized)
            if sentence.strip()
        )
    return sentences


def _cosine_distance(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Sentence embeddings must have matching dimensions")
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 1.0
    similarity = sum(a * b for a, b in zip(left, right, strict=True)) / (
        left_norm * right_norm
    )
    return 1.0 - max(-1.0, min(1.0, similarity))


def semantic_chunk_sentences(
    sentences: list[str],
    embeddings: list[list[float]],
    size: int = 1000,
    overlap: int = 200,
    breakpoint_percentile: int = 90,
) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")
    if not 0 <= breakpoint_percentile <= 100:
        raise ValueError("breakpoint_percentile must be between 0 and 100")
    if len(sentences) != len(embeddings):
        raise ValueError("Each sentence must have exactly one embedding")
    if not sentences:
        return []

    max_core_size = max(1, size - overlap - (1 if overlap else 0))
    units = []
    unit_embeddings = []
    starts_sentence = []
    for sentence, embedding in zip(sentences, embeddings, strict=True):
        pieces = chunk_text(sentence, max_core_size, 0)
        units.extend(pieces)
        unit_embeddings.extend([embedding] * len(pieces))
        starts_sentence.extend([True, *([False] * (len(pieces) - 1))])

    distances = [
        _cosine_distance(unit_embeddings[index - 1], unit_embeddings[index])
        for index in range(1, len(units))
    ]
    threshold = 0.0
    if distances:
        ordered = sorted(distances)
        position = (len(ordered) - 1) * breakpoint_percentile / 100
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        threshold = ordered[lower] + (ordered[upper] - ordered[lower]) * (
            position - lower
        )

    cores = []
    current = ""
    for index, sentence in enumerate(units):
        separator = " " if starts_sentence[index] else ""
        next_text = f"{current}{separator}{sentence}"
        semantic_break = (
            index > 0
            and distances[index - 1] > 1e-8
            and distances[index - 1] >= threshold
        )
        if current and (semantic_break or len(next_text) > max_core_size):
            cores.append(current)
            current = sentence
        else:
            current = next_text
    if current:
        cores.append(current)

    chunks = []
    previous = ""
    for core in cores:
        prefix_limit = min(overlap, max(0, size - len(core) - 1))
        prefix = previous[-prefix_limit:].strip() if prefix_limit else ""
        chunk = f"{prefix} {core}".strip()
        chunks.append(chunk)
        previous = chunk
    return chunks


def _normalize_extracted_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    cleaned = raw_text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _open_pdf_reader(content: bytes) -> PdfReader:
    if b"%PDF-" not in content[:1024]:
        raise ValueError("File is not a PDF")
    try:
        reader = PdfReader(BytesIO(content), strict=False)
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as error:
                raise ValueError("Password-protected PDFs are not supported") from error
            if not decrypted:
                raise ValueError("Password-protected PDFs are not supported")
        _ = len(reader.pages)
        return reader
    except ValueError as error:
        if str(error) in {
            "File is not a PDF",
            "Password-protected PDFs are not supported",
        }:
            raise
        raise ValueError("PDF is invalid or unreadable") from error
    except FileNotDecryptedError as error:
        raise ValueError("Password-protected PDFs are not supported") from error
    except (PdfReadError, Exception) as error:
        raise ValueError("PDF is invalid or unreadable") from error


_RECOVERABLE_PDF_ERRORS = (
    PdfReadError,
    PdfStreamError,
    KeyError,
    IndexError,
    TypeError,
    ValueError,
    AttributeError,
    OSError,
)


def _extract_two_column_page_text(page: Any) -> str | None:
    """Detect academic 2-column layouts (IEEE/ACM/arXiv) and read left-col then right-col."""
    try:
        mediabox = page.mediabox
        width = float(mediabox.width)
        height = float(mediabox.height)
    except _RECOVERABLE_PDF_ERRORS:
        return None
    if width <= 100 or height <= 100:
        return None

    fragments: list[tuple[float, float, str]] = []

    def _visitor(text: str, _cm: Any, tm: Any, _font_dict: Any, _font_size: float) -> None:
        cleaned = text.strip()
        if not cleaned or not tm or len(tm) < 6:
            return
        x = float(tm[4])
        y = float(tm[5])
        fragments.append((x, y, cleaned))

    try:
        page.extract_text(visitor_text=_visitor)
    except _RECOVERABLE_PDF_ERRORS:
        return None

    if len(fragments) < 16:
        return None

    body_min_y = 0.12 * height
    body_max_y = 0.84 * height
    left_max_x = 0.47 * width
    right_min_x = 0.51 * width

    body_frags = [(x, y, t) for x, y, t in fragments if body_min_y <= y <= body_max_y]
    if len(body_frags) < 14:
        return None

    left_body = [f for f in body_frags if f[0] < left_max_x]
    right_body = [f for f in body_frags if f[0] >= right_min_x]
    gutter_starts = [f for f in body_frags if left_max_x <= f[0] < right_min_x]

    # Only activate 2-column reordering when both columns are balanced and gutter is clean
    if (
        len(left_body) < 6
        or len(right_body) < 6
        or len(gutter_starts) > max(2, int(0.08 * len(body_frags)))
    ):
        return None

    def _assemble_lines(items: list[tuple[float, float, str]]) -> str:
        if not items:
            return ""
        # Sort top-to-bottom (descending y in PDF coordinates), then left-to-right (ascending x)
        ordered = sorted(items, key=lambda item: (-round(item[1] / 4.0) * 4.0, item[0]))
        lines: list[list[tuple[float, str]]] = []
        current_y: float | None = None
        for x, y, txt in ordered:
            if current_y is None or abs(y - current_y) > 4.5:
                lines.append([(x, txt)])
                current_y = y
            else:
                lines[-1].append((x, txt))
        rendered_lines = [
            " ".join(part for _, part in sorted(line, key=lambda p: p[0]))
            for line in lines
        ]
        return "\n".join(rendered_lines)

    header_frags = [(x, y, t) for x, y, t in fragments if y > body_max_y]
    footer_frags = [(x, y, t) for x, y, t in fragments if y < body_min_y]
    col_midpoint = 0.50 * width
    left_col = [(x, y, t) for x, y, t in body_frags if x < col_midpoint]
    right_col = [(x, y, t) for x, y, t in body_frags if x >= col_midpoint]

    blocks = [
        _assemble_lines(header_frags),
        _assemble_lines(left_col),
        _assemble_lines(right_col),
        _assemble_lines(footer_frags),
    ]
    combined = "\n\n".join(b for b in blocks if b.strip())
    return _normalize_extracted_text(combined) if combined.strip() else None


def _extract_single_page_text(page: Any) -> str:
    two_col_text = _extract_two_column_page_text(page)
    if two_col_text:
        return two_col_text
    try:
        raw_text = page.extract_text(extraction_mode="layout") or ""
    except FileNotDecryptedError as error:
        raise ValueError("Password-protected PDFs are not supported") from error
    except _RECOVERABLE_PDF_ERRORS:
        raw_text = ""
    if not raw_text.strip():
        try:
            raw_text = page.extract_text() or ""
        except FileNotDecryptedError as error:
            raise ValueError("Password-protected PDFs are not supported") from error
        except (PdfReadError, Exception) as error:
            raise ValueError("PDF is invalid or unreadable") from error
    return _normalize_extracted_text(raw_text)


def extract_pdf(
    content: bytes,
    max_pages: int | None = None,
    max_extracted_characters: int | None = None,
) -> list[tuple[int, str]]:
    reader = _open_pdf_reader(content)
    try:
        page_count = len(reader.pages)
    except (PdfReadError, Exception) as error:
        raise ValueError("PDF is invalid or unreadable") from error

    if max_pages is not None and page_count > max_pages:
        raise ValueError(f"PDF exceeds the {max_pages}-page processing limit")

    pages: list[tuple[int, str]] = []
    extracted_characters = 0
    for number, page in enumerate(reader.pages, 1):
        text = _extract_single_page_text(page)
        extracted_characters += len(text)
        if (
            max_extracted_characters is not None
            and extracted_characters > max_extracted_characters
        ):
            raise ValueError(
                f"PDF exceeds the {max_extracted_characters}-character extracted-text limit"
            )
        pages.append((number, text))
    return pages


def _count_stream_vector_ops(stream_bytes: bytes) -> tuple[int, bool]:
    if not stream_bytes:
        return 0, False
    without_text = re.sub(rb"\bBT\b.*?\bET\b", b" ", stream_bytes, flags=re.DOTALL)
    without_strings = re.sub(rb"\((?:\\.|[^\\()])*\)", b" ", without_text)
    without_hex = re.sub(rb"<[0-9A-Fa-f\s]*>", b" ", without_strings)
    has_inline_image = bool(_PDF_INLINE_IMAGE_RE.search(without_hex))
    op_count = len(_PDF_VECTOR_OP_RE.findall(without_hex))
    return op_count, has_inline_image


def _resolve_pdf_object(obj: Any) -> Any:
    if obj is None:
        return None
    try:
        return obj.get_object() if hasattr(obj, "get_object") else obj
    except _RECOVERABLE_PDF_ERRORS:
        return None


def _read_stream_bytes(stream_obj: Any) -> bytes:
    if stream_obj is None or not hasattr(stream_obj, "get_data"):
        return b""
    try:
        data = stream_obj.get_data()
        return data if isinstance(data, bytes) else b""
    except _RECOVERABLE_PDF_ERRORS:
        return b""


def _read_page_content_bytes(page: Any) -> bytes:
    try:
        contents = page.get_contents()
    except _RECOVERABLE_PDF_ERRORS:
        return b""
    if contents is None:
        return b""
    if isinstance(contents, list):
        parts = [_read_stream_bytes(_resolve_pdf_object(item)) for item in contents]
        return b"\n".join(part for part in parts if part)
    return _read_stream_bytes(_resolve_pdf_object(contents))


def _inspect_resources_for_visuals(
    resources_obj: Any,
    visited: set[int],
) -> tuple[bool, bool, int]:
    resources = _resolve_pdf_object(resources_obj)
    if not isinstance(resources, dict):
        return False, False, 0

    obj_id = id(resources)
    if obj_id in visited:
        return False, False, 0
    visited.add(obj_id)

    xobjects = _resolve_pdf_object(resources.get("/XObject"))
    if not isinstance(xobjects, dict):
        return False, False, 0

    has_raster = False
    has_form = False
    vector_ops = 0
    for xobj_ref in xobjects.values():
        xobj = _resolve_pdf_object(xobj_ref)
        if not isinstance(xobj, dict):
            continue
        xobj_id = id(xobj)
        if xobj_id in visited:
            continue
        subtype = str(xobj.get("/Subtype", ""))
        if subtype == "/Image":
            has_raster = True
        elif subtype == "/Form":
            has_form = True
            visited.add(xobj_id)
            form_data = _read_stream_bytes(xobj)
            ops, inline_img = _count_stream_vector_ops(form_data)
            vector_ops += ops
            if inline_img:
                has_raster = True
            nested_raster, _, nested_ops = _inspect_resources_for_visuals(
                xobj.get("/Resources"),
                visited,
            )
            if nested_raster:
                has_raster = True
            vector_ops += nested_ops
    return has_raster, has_form, vector_ops


def detect_visual_pages(
    content: bytes,
    extracted_pages: list[tuple[int, str]] | None = None,
    max_visual_pages: int = 30,
) -> list[int]:
    reader = _open_pdf_reader(content)
    if max_visual_pages <= 0:
        return []

    text_by_page = dict(extracted_pages) if extracted_pages is not None else {}
    visual_pages: list[int] = []

    for page_number, page in enumerate(reader.pages, 1):
        page_text = (
            text_by_page[page_number]
            if page_number in text_by_page
            else _extract_single_page_text(page)
        )
        has_raster, has_form, form_vector_ops = _inspect_resources_for_visuals(
            page.get("/Resources"),
            visited=set(),
        )
        stream_ops, has_inline_image = _count_stream_vector_ops(
            _read_page_content_bytes(page)
        )
        if has_inline_image:
            has_raster = True
        total_vector_ops = form_vector_ops + stream_ops

        is_scanned = len(page_text.strip()) < 120
        has_vector_figure = (
            (has_form or total_vector_ops >= 8)
            and bool(_VISUAL_CAPTION_RE.search(page_text))
        ) or total_vector_ops >= 60

        if has_raster or has_vector_figure or is_scanned:
            visual_pages.append(page_number)
            if len(visual_pages) >= max_visual_pages:
                break

    return visual_pages


def iter_render_pdf_pages(
    content: bytes,
    max_pages: int,
    max_image_dimension: int = 1600,
    page_numbers: list[int] | None = None,
) -> Iterator[tuple[int, bytes]]:
    if max_pages <= 0 or max_image_dimension <= 0:
        raise ValueError("Visual analysis limits must be positive")
    if b"%PDF-" not in content[:1024]:
        raise ValueError("File is not a PDF")

    pdf: pdfium.PdfDocument | None = None
    try:
        try:
            pdf = pdfium.PdfDocument(content)
        except Exception as error:
            if "password" in str(error).lower():
                raise ValueError("Password-protected PDFs are not supported") from error
            raise ValueError("PDF is invalid or unreadable") from error

        total_pages = len(pdf)
        if page_numbers is None:
            if total_pages > max_pages:
                raise ValueError(
                    f"Visual analysis supports at most {max_pages} pages per PDF"
                )
            target_pages = list(range(1, total_pages + 1))
        else:
            if len(page_numbers) > max_pages:
                raise ValueError(
                    f"Visual analysis supports at most {max_pages} pages per PDF"
                )
            for number in page_numbers:
                if number < 1 or number > total_pages:
                    raise ValueError(f"PDF page {number} is out of range")
            target_pages = list(page_numbers)

        for number in target_pages:
            page = pdf[number - 1]
            try:
                width, height = page.get_size()
                page_size = max(width, height)
                if page_size <= 0:
                    raise ValueError(f"PDF page {number} has invalid dimensions")
                scale = min(2.0, max_image_dimension / page_size)
                bitmap = page.render(scale=scale)
                try:
                    pil_image = bitmap.to_pil()
                    buffer = BytesIO()
                    pil_image.save(buffer, format="PNG")
                    png_bytes = buffer.getvalue()
                finally:
                    bitmap.close()
            finally:
                page.close()
            yield number, png_bytes
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("PDF is invalid or unreadable") from error
    finally:
        if pdf is not None:
            pdf.close()


def validate_pdf_upload(
    filename: str,
    content: bytes,
    max_bytes: int,
    max_pages: int | None = None,
    max_extracted_characters: int | None = None,
) -> list[tuple[int, str]]:
    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported")
    if len(content) > max_bytes:
        raise ValueError(f"PDF exceeds the {max_bytes}-byte upload limit")
    return extract_pdf(
        content,
        max_pages=max_pages,
        max_extracted_characters=max_extracted_characters,
    )


def build_chunks(
    document_id: str,
    filename: str,
    pages: list[tuple[int, str]],
    size: int = 1000,
    overlap: int = 200,
    chunker: Callable[[str], list[str]] | None = None,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for page_number, text in pages:
        text_chunks = chunker(text) if chunker else chunk_text(text, size, overlap)
        for index, chunk in enumerate(text_chunks):
            chunk_id = uuid.uuid5(
                uuid.NAMESPACE_URL, f"{document_id}:{page_number}:{index}"
            )
            chunks.append(
                {
                    "id": str(chunk_id),
                    "document_id": document_id,
                    "filename": filename,
                    "page": page_number,
                    "chunk_index": index,
                    "text": chunk,
                }
            )
    return chunks


def _parse_academic_heading(line: str) -> str | None:
    candidate = line.strip()
    if not candidate or len(candidate) > 95:
        return None
    if candidate.endswith((".", "?", "!", ";", ",")):
        return None
    words = candidate.split()
    if len(words) > 12:
        return None

    normalized = candidate.rstrip(":").strip().casefold()
    normalized_unnumbered = re.sub(
        r"^(?:section\s+)?(?:(?:\d{1,2}(?:\.\d{1,2}){0,3})|(?:[ivxlcdm]+)|(?:[a-f]))"
        r"[\.\):\-]?\s+",
        "",
        normalized,
    ).strip()
    if normalized in _CANONICAL_SECTION_NAMES or (
        normalized_unnumbered in _CANONICAL_SECTION_NAMES and len(words) <= 8
    ):
        return candidate.rstrip(":").strip()

    appendix_match = _APPENDIX_HEADING_RE.match(candidate)
    if appendix_match:
        return candidate.rstrip(":").strip()

    roman_match = _ROMAN_NUMERAL_HEADING_RE.match(candidate)
    if roman_match:
        body = roman_match.group("body_roman").strip()
        if not body.casefold().startswith(_NON_HEADING_STARTERS):
            return candidate

    num_match = _NUMBERED_HEADING_RE.match(candidate)
    if num_match:
        num = num_match.group("num")
        has_dot = bool(num_match.group("dot"))
        body = num_match.group("body").strip()
        if ("." in num or has_dot) and not body.casefold().startswith(
            _NON_HEADING_STARTERS
        ):
            return candidate

    return None


def _iter_sentence_spans(paragraph_text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    length = len(paragraph_text)
    cursor = 0
    while cursor < length and paragraph_text[cursor].isspace():
        cursor += 1
    sent_start = cursor

    idx = cursor
    while idx < length:
        ch = paragraph_text[idx]
        if ch in ".!?":
            end_punct = idx + 1
            while end_punct < length and paragraph_text[end_punct] in '.!?"\')]':
                end_punct += 1
            if end_punct < length and paragraph_text[end_punct].isspace():
                token_before = paragraph_text[sent_start : idx + 1].rsplit(None, 1)[-1]
                if token_before.casefold() not in _ABBREVIATIONS:
                    spans.append((sent_start, end_punct))
                    next_start = end_punct
                    while next_start < length and paragraph_text[next_start].isspace():
                        next_start += 1
                    sent_start = next_start
                    idx = next_start
                    continue
        idx += 1

    if sent_start < length:
        end_pos = length
        while end_pos > sent_start and paragraph_text[end_pos - 1].isspace():
            end_pos -= 1
        if end_pos > sent_start:
            spans.append((sent_start, end_pos))
    return spans


def _split_oversized_span(
    page_text: str,
    span_start: int,
    span_end: int,
    size: int,
    para_id: int,
) -> list[_SpanUnit]:
    units: list[_SpanUnit] = []
    cursor = span_start
    while cursor < span_end:
        while cursor < span_end and page_text[cursor].isspace():
            cursor += 1
        if cursor >= span_end:
            break
        limit = min(span_end, cursor + size)
        if limit < span_end:
            ws_pos = -1
            for pos in range(limit, cursor, -1):
                if pos < span_end and page_text[pos].isspace():
                    ws_pos = pos
                    break
            if ws_pos > cursor:
                limit = ws_pos
        raw_piece = page_text[cursor:limit]
        piece_end = limit
        while piece_end > cursor and page_text[piece_end - 1].isspace():
            piece_end -= 1
        norm_piece = re.sub(r"\s+", " ", raw_piece).strip()
        if norm_piece:
            units.append(
                _SpanUnit(
                    start=cursor,
                    end=piece_end,
                    text=norm_piece,
                    is_heading=False,
                    para_id=para_id,
                )
            )
        cursor = limit
    return units


def _join_span_units(units: list[_SpanUnit]) -> str:
    if not units:
        return ""
    parts = [units[0].text]
    for index in range(1, len(units)):
        prev = units[index - 1]
        curr = units[index]
        if prev.is_heading:
            sep = "\n"
        elif curr.para_id != prev.para_id:
            sep = "\n\n"
        else:
            sep = " "
        parts.append(sep)
        parts.append(curr.text)
    return "".join(parts)


def _pack_section_units(
    units: list[_SpanUnit],
    section: str | None,
    size: int,
    overlap: int,
) -> list[tuple[str | None, int, int, str]]:
    if not units:
        return []

    packed: list[tuple[str | None, int, int, str]] = []
    first_idx = 0
    total_units = len(units)

    while first_idx < total_units:
        last_idx = first_idx
        current_text = units[first_idx].text

        while last_idx + 1 < total_units:
            candidate_units = units[first_idx : last_idx + 2]
            candidate_text = _join_span_units(candidate_units)
            if len(candidate_text) <= size:
                current_text = candidate_text
                last_idx += 1
            else:
                break

        packed.append(
            (
                section,
                units[first_idx].start,
                units[last_idx].end,
                current_text,
            )
        )

        if last_idx >= total_units - 1:
            break

        next_idx = last_idx + 1
        if overlap > 0:
            for candidate_start in range(last_idx, first_idx, -1):
                if units[candidate_start].is_heading:
                    break
                overlap_slice = units[candidate_start : last_idx + 1]
                overlap_text = _join_span_units(overlap_slice)
                if len(overlap_text) > overlap:
                    break
                with_next = _join_span_units(units[candidate_start : last_idx + 2])
                if len(with_next) <= size:
                    next_idx = candidate_start
                else:
                    break

        first_idx = next_idx

    return packed


def _parse_page_sections(
    page_text: str,
    initial_section: str | None,
    size: int,
) -> tuple[list[tuple[str | None, list[_SpanUnit]]], str | None]:
    active_section = initial_section
    page_sections: list[tuple[str | None, list[_SpanUnit]]] = []
    current_units: list[_SpanUnit] = []
    pending_para: tuple[int, int] | None = None
    para_counter = 0
    prev_line_end: int | None = None
    prev_line_ended_sentence = True

    def flush_paragraph() -> None:
        nonlocal pending_para, para_counter
        if pending_para is None:
            return
        p_start, p_end = pending_para
        pending_para = None
        para_counter += 1
        para_raw = page_text[p_start:p_end]
        for rel_start, rel_end in _iter_sentence_spans(para_raw):
            s_start = p_start + rel_start
            s_end = p_start + rel_end
            norm = re.sub(r"\s+", " ", page_text[s_start:s_end]).strip()
            if not norm:
                continue
            if len(norm) <= size:
                current_units.append(
                    _SpanUnit(
                        start=s_start,
                        end=s_end,
                        text=norm,
                        is_heading=False,
                        para_id=para_counter,
                    )
                )
            else:
                current_units.extend(
                    _split_oversized_span(page_text, s_start, s_end, size, para_counter)
                )

    def flush_section() -> None:
        nonlocal current_units
        flush_paragraph()
        if current_units:
            page_sections.append((active_section, current_units))
            current_units = []

    for match in re.finditer(r"[^\n]+", page_text):
        raw_line = match.group(0)
        left_pad = len(raw_line) - len(raw_line.lstrip())
        right_pad = len(raw_line) - len(raw_line.rstrip())
        line_start = match.start() + left_pad
        line_end = match.end() - right_pad
        if line_start >= line_end:
            continue
        line_text = page_text[line_start:line_end]

        had_blank_line = (
            prev_line_end is None
            or page_text[prev_line_end : match.start()].count("\n") >= 2
        )

        inline_match = (
            _INLINE_SECTION_PREFIX_RE.match(line_text) if had_blank_line else None
        )
        if inline_match:
            flush_section()
            active_section = inline_match.group("head").title()
            pending_para = (line_start, line_end)
            prev_line_end = match.end()
            prev_line_ended_sentence = line_text.endswith((".", "!", "?"))
            continue

        heading = (
            _parse_academic_heading(line_text)
            if (had_blank_line or prev_line_ended_sentence)
            else None
        )
        if heading is not None:
            flush_section()
            active_section = heading
            para_counter += 1
            if len(line_text) <= size:
                current_units.append(
                    _SpanUnit(
                        start=line_start,
                        end=line_end,
                        text=re.sub(r"\s+", " ", line_text).strip(),
                        is_heading=True,
                        para_id=para_counter,
                    )
                )
            else:
                current_units.extend(
                    _split_oversized_span(
                        page_text, line_start, line_end, size, para_counter
                    )
                )
            prev_line_end = match.end()
            prev_line_ended_sentence = True
            continue

        if had_blank_line or pending_para is None:
            flush_paragraph()
            pending_para = (line_start, line_end)
        else:
            pending_para = (pending_para[0], line_end)

        prev_line_end = match.end()
        prev_line_ended_sentence = line_text.endswith((".", "!", "?"))

    flush_section()
    return page_sections, active_section


def structure_aware_chunk_pages(
    document_id: str,
    filename: str,
    pages: list[tuple[int, str]],
    size: int = 1000,
    overlap: int = 200,
) -> list[dict[str, Any]]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")

    all_chunks: list[dict[str, Any]] = []
    active_section: str | None = None

    for page_number, page_text in pages:
        if not page_text or not page_text.strip():
            continue

        page_sections, active_section = _parse_page_sections(
            page_text,
            active_section,
            size,
        )

        has_prose_section = any(
            any(not unit.is_heading for unit in units)
            for _, units in page_sections
        )
        page_packed: list[tuple[str | None, int, int, str]] = []
        for sec_title, sec_units in page_sections:
            if has_prose_section and all(unit.is_heading for unit in sec_units):
                continue
            page_packed.extend(_pack_section_units(sec_units, sec_title, size, overlap))

        for chunk_index, (sec_title, start_offset, end_offset, text_val) in enumerate(
            page_packed
        ):
            chunk_id = uuid.uuid5(
                uuid.NAMESPACE_URL, f"{document_id}:{page_number}:{chunk_index}"
            )
            all_chunks.append(
                {
                    "id": str(chunk_id),
                    "document_id": document_id,
                    "filename": filename,
                    "page": page_number,
                    "chunk_index": chunk_index,
                    "section": sec_title,
                    "start_offset": start_offset,
                    "end_offset": end_offset,
                    "text": text_val,
                }
            )

    return all_chunks
