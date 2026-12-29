from app.services.retrieval import (
    extract_search_terms,
    hybrid_search,
    reciprocal_rank_fusion,
    tokenize,
)


def chunk(chunk_id: str, text: str) -> dict:
    return {"id": chunk_id, "text": text}


def test_tokenize_normalizes_case_and_punctuation():
    assert tokenize("RAG, LLM & BM25-Fusion!") == ["rag", "llm", "bm25", "fusion"]


def test_rrf_promotes_items_ranked_by_both_retrievers():
    dense = [chunk("a", "alpha"), chunk("b", "beta")]
    lexical = [chunk("b", "beta"), chunk("c", "gamma")]

    assert [item["id"] for item in reciprocal_rank_fusion([dense, lexical])] == [
        "b",
        "a",
        "c",
    ]


def test_hybrid_search_uses_rrf_primary_and_bm25_tiebreaker_with_top_k():
    chunks = [
        chunk("a", "apple fruit"),
        chunk("b", "apple apple pie"),
        chunk("c", "banana bread"),
    ]

    result = hybrid_search("apple", [chunks[2], chunks[0]], chunks, candidates=3, top_k=2)

    assert [item["id"] for item in result] == ["a", "b"]
    assert len(hybrid_search("apple", [chunks[2], chunks[0]], chunks, candidates=3, top_k=1)) == 1


def test_paraphrased_top_dense_hit_with_zero_lexical_overlap_beats_weak_bm25_hit():
    paraphrased_dense_top1 = chunk(
        "dense-paraphrase-1",
        "Acute coronary thrombosis raised elderly fatality proportions substantially.",
    )
    lexical_distractors = [
        chunk(
            f"bm25-hit-{rank}",
            " ".join(["rates"] * (18 - rank) + [f"unrelated appendix row {rank}"]),
        )
        for rank in range(1, 16)
    ]
    irrelevant_tail = [
        chunk(f"filler-{idx}", f"completely orthogonal botanical catalog entry {idx}")
        for idx in range(5)
    ]
    all_chunks = [paraphrased_dense_top1, *lexical_distractors, *irrelevant_tail]

    results = hybrid_search(
        query="myocardial infarction mortality rates",
        dense_results=[paraphrased_dense_top1, *irrelevant_tail],
        chunks=all_chunks,
        candidates=20,
        top_k=25,
        rrf_k=60,
    )

    ranked_ids = [item["id"] for item in results]
    assert ranked_ids.index("dense-paraphrase-1") < ranked_ids.index("bm25-hit-15")
    assert ranked_ids.index("dense-paraphrase-1") < 2

    top5_ids = [
        item["id"]
        for item in hybrid_search(
            query="myocardial infarction mortality rates",
            dense_results=[paraphrased_dense_top1, *irrelevant_tail],
            chunks=all_chunks,
            candidates=20,
            top_k=5,
            rrf_k=60,
        )
    ]
    assert "dense-paraphrase-1" in top5_ids
    assert "bm25-hit-15" not in top5_ids


def test_hybrid_search_returns_at_most_five_results():
    chunks = [chunk(str(index), f"topic {index}") for index in range(8)]

    assert len(hybrid_search("topic", chunks, chunks, candidates=8)) == 5


def test_extract_search_terms_preserves_technical_acronyms_and_hyphenated_compounds():
    terms = extract_search_terms(
        "How do AI and ML improve COVID-19 RNA-seq, DNA, RAG, and LLM pipelines?"
    )

    assert terms == [
        "ai",
        "ml",
        "improve",
        "covid",
        "19",
        "rna",
        "seq",
        "dna",
        "rag",
        "llm",
        "pipelines",
    ]
    assert len(extract_search_terms(" ".join(f"term{i}" for i in range(30)), max_terms=5)) == 5
    assert extract_search_terms("what is the in on of", max_terms=10) == []
