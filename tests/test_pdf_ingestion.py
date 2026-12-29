import unittest
import uuid
from io import BytesIO

from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from app.services.pdf_ingestion import (
    build_chunks,
    chunk_text,
    detect_visual_pages,
    extract_pdf,
    iter_render_pdf_pages,
    semantic_chunk_sentences,
    split_sentences,
    structure_aware_chunk_pages,
    validate_pdf_upload,
)


def _escape_pdf_literal(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_pdf_bytes(
    pages_spec: list[dict],
    *,
    width: int = 612,
    height: int = 792,
    user_password: str | None = None,
    owner_password: str | None = None,
) -> bytes:
    writer = PdfWriter()
    for spec in pages_spec:
        page_width = spec.get("width", width)
        page_height = spec.get("height", height)
        page = writer.add_blank_page(width=page_width, height=page_height)

        text = spec.get("text", "")
        vector_ops = spec.get("vector_ops", "")
        stream_parts: list[str] = []

        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        xobjects = DictionaryObject()
        if spec.get("form_xobject"):
            form_stream = DecodedStreamObject()
            form_stream.set_data(b"0 0 m 100 100 l S")
            form_stream[NameObject("/Type")] = NameObject("/XObject")
            form_stream[NameObject("/Subtype")] = NameObject("/Form")
            form_stream[NameObject("/BBox")] = ArrayObject(
                [NumberObject(0), NumberObject(0), NumberObject(100), NumberObject(100)]
            )
            xobjects[NameObject("/Fm1")] = writer._add_object(form_stream)

        resources = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        if xobjects:
            resources[NameObject("/XObject")] = xobjects
        page[NameObject("/Resources")] = resources

        if text:
            paragraphs = text.split("\n\n")
            ops = ["BT", "/F1 12 Tf", f"72 {page_height - 72} Td"]
            first_line = True
            for para_idx, paragraph in enumerate(paragraphs):
                for line_idx, line in enumerate(paragraph.split("\n")):
                    escaped = _escape_pdf_literal(line)
                    if first_line:
                        ops.append(f"({escaped}) Tj")
                        first_line = False
                    elif line_idx == 0 and para_idx > 0:
                        ops.append(f"0 -28 Td ({escaped}) Tj")
                    else:
                        ops.append(f"0 -14 Td ({escaped}) Tj")
            ops.append("ET")
            stream_parts.append("\n".join(ops))

        if vector_ops:
            stream_parts.append(vector_ops)
        if spec.get("form_xobject"):
            stream_parts.append("/Fm1 Do")

        if stream_parts:
            stream = DecodedStreamObject()
            stream.set_data("\n".join(stream_parts).encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)

        if spec.get("embed_image"):
            img = Image.new("RGB", (64, 48), color=(32, 96, 192))
            img_pdf_buf = BytesIO()
            img.save(img_pdf_buf, format="PDF")
            img_page = PdfReader(BytesIO(img_pdf_buf.getvalue())).pages[0]
            page.merge_page(img_page)

    if user_password is not None or owner_password is not None:
        writer.encrypt(
            user_password=user_password or "",
            owner_password=owner_password or user_password or "owner",
        )

    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class ChunkTextTests(unittest.TestCase):
    def test_chunks_have_configured_size_and_overlap(self):
        chunks = chunk_text("x" * 2500, size=1000, overlap=200)

        self.assertEqual([len(chunk) for chunk in chunks], [1000, 1000, 900])
        self.assertEqual(chunks[0][-200:], chunks[1][:200])

    def test_short_and_blank_text(self):
        self.assertEqual(chunk_text("  short  "), ["short"])
        self.assertEqual(chunk_text(" \n "), [])

    def test_rejects_invalid_size_or_overlap(self):
        for size, overlap in ((0, 0), (10, -1), (10, 10)):
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                chunk_text("text", size, overlap)

    def test_chunks_preserve_page_and_document_metadata_and_custom_chunker(self):
        chunks = build_chunks("doc", "notes.pdf", [(3, "first page"), (4, "second page")])

        self.assertEqual(
            [(item["page"], item["chunk_index"]) for item in chunks],
            [(3, 0), (4, 0)],
        )
        self.assertTrue(all(item["document_id"] == "doc" for item in chunks))

        custom = build_chunks(
            "doc",
            "notes.pdf",
            [(1, "a|b")],
            chunker=lambda value: value.split("|"),
        )
        self.assertEqual([item["text"] for item in custom], ["a", "b"])

    def test_splits_sentences_and_keeps_paragraphs_as_units(self):
        self.assertEqual(
            split_sentences("First sentence.\nContinued line.\n\nNew paragraph!"),
            ["First sentence.", "Continued line.", "New paragraph!"],
        )

    def test_semantic_chunking_splits_at_embedding_distance(self):
        chunks = semantic_chunk_sentences(
            ["Cats are pets.", "Dogs are pets.", "Stocks fell today."],
            [[1, 0], [0.99, 0.01], [0, 1]],
            size=100,
            overlap=0,
            breakpoint_percentile=50,
        )

        self.assertEqual(chunks, ["Cats are pets. Dogs are pets.", "Stocks fell today."])

    def test_semantic_chunking_obeys_size_and_overlap(self):
        chunks = semantic_chunk_sentences(
            ["alpha beta", "gamma delta", "epsilon zeta"],
            [[1, 0], [1, 0], [1, 0]],
            size=16,
            overlap=4,
            breakpoint_percentile=90,
        )

        self.assertTrue(all(len(chunk) <= 16 for chunk in chunks))
        self.assertEqual(chunks[0], "alpha beta")
        self.assertTrue(chunks[1].startswith("beta"))

    def test_semantic_chunking_rejects_mismatched_embeddings(self):
        with self.assertRaisesRegex(ValueError, "exactly one embedding"):
            semantic_chunk_sentences(["one", "two"], [[1, 0]])

    def test_semantic_chunking_does_not_insert_spaces_inside_long_sentences(self):
        chunks = semantic_chunk_sentences(
            ["abcdefghijklmnop"],
            [[1, 0]],
            size=8,
            overlap=0,
        )

        self.assertEqual(chunks, ["abcdefgh", "ijklmnop"])


class PdfExtractionAndRenderingTests(unittest.TestCase):
    def test_upload_validation_rejects_wrong_extension_and_oversize(self):
        with self.assertRaisesRegex(ValueError, "Only PDF"):
            validate_pdf_upload("notes.txt", b"%PDF-", 10)
        with self.assertRaisesRegex(ValueError, "upload limit"):
            validate_pdf_upload("notes.pdf", b"%PDF-oversize", 5)

    def test_pdf_extraction_rejects_non_pdf_and_corrupt_bytes(self):
        with self.assertRaisesRegex(ValueError, "File is not a PDF"):
            extract_pdf(b"not a pdf header")
        with self.assertRaisesRegex(ValueError, "invalid or unreadable"):
            extract_pdf(b"%PDF-1.7\ncorrupted-stream-without-xref")

    def test_pdf_extraction_rejects_password_protected_pdf(self):
        encrypted = _make_pdf_bytes(
            [{"text": "Confidential findings"}],
            user_password="secret-password",
        )
        with self.assertRaisesRegex(ValueError, "Password-protected PDFs are not supported"):
            extract_pdf(encrypted)
        with self.assertRaisesRegex(ValueError, "Password-protected PDFs are not supported"):
            list(iter_render_pdf_pages(encrypted, max_pages=5))

    def test_pdf_extraction_allows_owner_locked_user_openable_pdf(self):
        owner_locked = _make_pdf_bytes(
            [{"text": "Public paper with owner print lock"}],
            user_password="",
            owner_password="owner-only-password",
        )
        self.assertEqual(
            extract_pdf(owner_locked),
            [(1, "Public paper with owner print lock")],
        )

    def test_pdf_extraction_rejects_page_limit_before_extracting_pages(self):
        content = _make_pdf_bytes([{"text": "first page"}, {"text": "second page"}])

        with self.assertRaisesRegex(ValueError, "1-page processing limit"):
            validate_pdf_upload("notes.pdf", content, 50_000, max_pages=1)

    def test_pdf_extraction_rejects_extracted_text_limit(self):
        content = _make_pdf_bytes([{"text": "extracted text"}])

        with self.assertRaisesRegex(ValueError, "4-character extracted-text limit"):
            validate_pdf_upload(
                "notes.pdf",
                content,
                50_000,
                max_extracted_characters=4,
            )

    def test_extracts_text_with_one_based_page_numbers_and_paragraph_breaks(self):
        content = _make_pdf_bytes(
            [
                {"text": "First paragraph.\n\nSecond paragraph."},
                {"text": "Second page content."},
            ]
        )

        self.assertEqual(
            extract_pdf(content),
            [
                (1, "First paragraph.\n\nSecond paragraph."),
                (2, "Second page content."),
            ],
        )

    def test_detect_visual_pages_identifies_images_vector_figures_forms_and_scans(self):
        dense_prose = (
            "This page contains dense scholarly prose without any embedded images "
            "or vector diagrams, exceeding the one hundred and twenty character "
            "scanned-page threshold easily so VLM calls are skipped."
        )
        vector_chart_stream = " ".join(
            f"{72 + i * 10} 300 m {80 + i * 10} {340 + i * 5} l S"
            for i in range(6)
        )
        content = _make_pdf_bytes(
            [
                {"text": dense_prose},
                {"text": dense_prose, "embed_image": True},
                {
                    "text": f"{dense_prose}\n\nFigure 1: Precision-recall curve across corpora.",
                    "vector_ops": vector_chart_stream,
                },
                {
                    "text": f"{dense_prose}\n\nTable 1: Ablation metrics across benchmarks.",
                    "form_xobject": True,
                },
                {"text": "Scanned header"},
            ]
        )
        extracted = extract_pdf(content)

        visual_pages = detect_visual_pages(content, extracted_pages=extracted)
        self.assertEqual(visual_pages, [2, 3, 4, 5])

        capped = detect_visual_pages(content, extracted_pages=extracted, max_visual_pages=2)
        self.assertEqual(capped, [2, 3])
        self.assertEqual(detect_visual_pages(content, max_visual_pages=0), [])

    def test_renders_pdf_pages_to_bounded_png_images_and_selected_pages(self):
        content = _make_pdf_bytes(
            [
                {"text": "cover", "width": 800, "height": 1000},
                {"text": "chart", "width": 2000, "height": 3000},
                {"text": "appendix", "width": 800, "height": 1000},
            ]
        )

        all_rendered = list(
            iter_render_pdf_pages(content, max_pages=3, max_image_dimension=400)
        )
        self.assertEqual([page for page, _ in all_rendered], [1, 2, 3])

        selected = list(
            iter_render_pdf_pages(
                content,
                max_pages=1,
                max_image_dimension=400,
                page_numbers=[2],
            )
        )
        self.assertEqual([page for page, _ in selected], [2])
        self.assertTrue(selected[0][1].startswith(b"\x89PNG\r\n\x1a\n"))
        with Image.open(BytesIO(selected[0][1])) as image:
            self.assertEqual(image.format, "PNG")
            self.assertLessEqual(max(image.width, image.height), 401)

    def test_visual_rendering_rejects_invalid_limits_and_page_ranges(self):
        content = _make_pdf_bytes([{"text": "p1"}, {"text": "p2"}])

        with self.assertRaisesRegex(ValueError, "must be positive"):
            list(iter_render_pdf_pages(content, max_pages=0))
        with self.assertRaisesRegex(ValueError, "at most 1 pages"):
            list(iter_render_pdf_pages(content, max_pages=1))
        with self.assertRaisesRegex(ValueError, "at most 1 pages"):
            list(iter_render_pdf_pages(content, max_pages=1, page_numbers=[1, 2]))
        with self.assertRaisesRegex(ValueError, "out of range"):
            list(iter_render_pdf_pages(content, max_pages=2, page_numbers=[3]))


class StructureAwareChunkingTests(unittest.TestCase):
    def test_structure_aware_chunk_pages_tracks_headings_offsets_and_overlap(self):
        page_one = (
            "SYNQRA Scholar Architecture\n\n"
            "Abstract\n"
            "We propose a permissive academic retrieval pipeline. "
            "It eliminates AGPL runtime dependencies cleanly.\n\n"
            "1. Introduction\n"
            "Hybrid retrieval fuses dense vectors with lexical scores. "
            "Reciprocal rank fusion prevents zero-keyword semantic hits from dropping. "
            "Sentence-aligned overlap preserves local context across boundaries."
        )
        page_two = (
            "Continuing the introduction on page two before the next section.\n\n"
            "II. Related Work\n"
            "Prior systems relied on fixed character windows without section awareness.\n\n"
            "2.1 Methodology\n"
            "Our chunker tracks headings and character spans deterministically.\n\n"
            "Results\n"
            "As shown in Fig. 1 and Smith et al. 2025, recall improved.\n\n"
            "References"
        )
        page_three = "[1] Cormack et al. Reciprocal Rank Fusion outperforms Condorcet."

        chunks = structure_aware_chunk_pages(
            "doc-struct",
            "paper.pdf",
            [(1, page_one), (2, page_two), (3, page_three)],
            size=160,
            overlap=80,
        )

        repeat_chunks = structure_aware_chunk_pages(
            "doc-struct",
            "paper.pdf",
            [(1, page_one), (2, page_two), (3, page_three)],
            size=160,
            overlap=80,
        )
        self.assertEqual([c["id"] for c in chunks], [c["id"] for c in repeat_chunks])
        for item in chunks:
            parsed_uuid = uuid.UUID(item["id"])
            self.assertEqual(parsed_uuid.version, 5)

        sections_page_1 = [c["section"] for c in chunks if c["page"] == 1]
        self.assertEqual(sections_page_1[0], None)
        self.assertIn("Abstract", sections_page_1)
        self.assertIn("1. Introduction", sections_page_1)

        page_2_chunks = [c for c in chunks if c["page"] == 2]
        self.assertEqual(page_2_chunks[0]["section"], "1. Introduction")
        page_2_sections = [c["section"] for c in page_2_chunks]
        self.assertIn("II. Related Work", page_2_sections)
        self.assertIn("2.1 Methodology", page_2_sections)
        self.assertIn("Results", page_2_sections)
        self.assertNotIn("References", page_2_sections)

        page_3_chunks = [c for c in chunks if c["page"] == 3]
        self.assertEqual(page_3_chunks[0]["section"], "References")

        intro_p1 = [c for c in chunks if c["page"] == 1 and c["section"] == "1. Introduction"]
        self.assertGreaterEqual(len(intro_p1), 2)
        self.assertIn(
            "Reciprocal rank fusion prevents zero-keyword semantic hits from dropping.",
            intro_p1[0]["text"],
        )
        self.assertTrue(
            intro_p1[1]["text"].startswith(
                "Reciprocal rank fusion prevents zero-keyword semantic hits from dropping."
            )
        )

        results_chunks = [c for c in chunks if c["section"] == "Results"]
        self.assertEqual(len(results_chunks), 1)
        self.assertIn("Fig. 1 and Smith et al. 2025", results_chunks[0]["text"])

        page_lookup = {1: page_one, 2: page_two, 3: page_three}
        for item in chunks:
            source_page = page_lookup[item["page"]]
            self.assertLessEqual(len(item["text"]), 160)
            self.assertGreaterEqual(item["start_offset"], 0)
            self.assertGreater(item["end_offset"], item["start_offset"])
            self.assertLessEqual(item["end_offset"], len(source_page))
            sliced = source_page[item["start_offset"] : item["end_offset"]]
            self.assertEqual(" ".join(sliced.split()), " ".join(item["text"].split()))

    def test_structure_aware_chunk_pages_splits_oversized_sentences_and_validates_args(self):
        long_sentence = " ".join(f"token{idx}" for idx in range(40))
        chunks = structure_aware_chunk_pages(
            "doc-long",
            "long.pdf",
            [(1, f"Discussion\n{long_sentence}")],
            size=60,
            overlap=15,
        )
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c["text"]) <= 60 for c in chunks))
        self.assertTrue(all(c["section"] == "Discussion" for c in chunks))

        with self.assertRaises(ValueError):
            structure_aware_chunk_pages("doc", "a.pdf", [(1, "text")], size=10, overlap=10)


if __name__ == "__main__":
    unittest.main()
