import re

from rank_bm25 import BM25Okapi

_SEARCH_STOPWORDS = frozenset(
    {
        "am",
        "an",
        "as",
        "at",
        "be",
        "by",
        "do",
        "go",
        "he",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "no",
        "of",
        "on",
        "or",
        "so",
        "to",
        "up",
        "us",
        "we",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "although",
        "always",
        "among",
        "and",
        "any",
        "are",
        "aren",
        "around",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "can",
        "cannot",
        "could",
        "did",
        "didn",
        "does",
        "doesn",
        "doing",
        "don",
        "down",
        "during",
        "each",
        "either",
        "else",
        "enough",
        "even",
        "every",
        "few",
        "for",
        "from",
        "further",
        "get",
        "gets",
        "got",
        "had",
        "has",
        "have",
        "having",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "however",
        "into",
        "isn",
        "its",
        "itself",
        "just",
        "least",
        "less",
        "let",
        "like",
        "made",
        "make",
        "many",
        "may",
        "might",
        "more",
        "most",
        "much",
        "must",
        "myself",
        "near",
        "need",
        "neither",
        "never",
        "nor",
        "not",
        "now",
        "off",
        "often",
        "once",
        "only",
        "other",
        "others",
        "ought",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "per",
        "perhaps",
        "quite",
        "rather",
        "really",
        "same",
        "say",
        "says",
        "see",
        "seen",
        "several",
        "shall",
        "she",
        "should",
        "since",
        "some",
        "such",
        "take",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "therefore",
        "these",
        "they",
        "this",
        "those",
        "though",
        "through",
        "thus",
        "together",
        "too",
        "toward",
        "towards",
        "under",
        "unless",
        "until",
        "upon",
        "use",
        "used",
        "using",
        "very",
        "via",
        "was",
        "wasn",
        "way",
        "well",
        "were",
        "weren",
        "what",
        "whatever",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "yet",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def extract_search_terms(query: str, max_terms: int = 16) -> list[str]:
    if max_terms <= 0 or not query:
        return []
    tokens = re.findall(r"[^\W_]{2,}", query.casefold())
    filtered = [token for token in tokens if token not in _SEARCH_STOPWORDS]
    return list(dict.fromkeys(filtered))[:max_terms]


def _compute_rrf(
    rankings: list[list[dict]],
    constant: int = 60,
) -> tuple[dict[str, float], dict[str, dict], dict[str, int], dict[str, int]]:
    if constant < 0:
        raise ValueError("RRF constant must be non-negative")
    scores: dict[str, float] = {}
    chunks: dict[str, dict] = {}
    best_rank: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for ranking in rankings:
        seen_in_ranking: set[str] = set()
        for rank, chunk in enumerate(ranking, 1):
            chunk_id = str(chunk["id"])
            if chunk_id in seen_in_ranking:
                continue
            seen_in_ranking.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (constant + rank)
            if chunk_id not in chunks:
                chunks[chunk_id] = chunk
                first_seen[chunk_id] = len(first_seen)
            if chunk_id not in best_rank or rank < best_rank[chunk_id]:
                best_rank[chunk_id] = rank
    return scores, chunks, best_rank, first_seen


def reciprocal_rank_fusion(rankings: list[list[dict]], constant: int = 60) -> list[dict]:
    scores, chunks, best_rank, first_seen = _compute_rrf(rankings, constant=constant)
    return sorted(
        chunks.values(),
        key=lambda chunk: (
            -round(scores[str(chunk["id"])], 12),
            best_rank[str(chunk["id"])],
            first_seen[str(chunk["id"])],
        ),
    )


def hybrid_search(
    query: str,
    dense_results: list[dict],
    chunks: list[dict],
    candidates: int = 20,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[dict]:
    if top_k <= 0 or candidates <= 0:
        return []
    if not chunks:
        return dense_results[:top_k]

    corpus = [tokenize(chunk["text"]) for chunk in chunks]
    query_tokens = tokenize(query)
    if query_tokens and any(corpus):
        bm25 = BM25Okapi(corpus)
        for term, idf_value in list(bm25.idf.items()):
            if idf_value <= 0.0:
                bm25.idf[term] = 1e-3
        raw_scores = bm25.get_scores(query_tokens)
        bm25_by_id = {
            str(chunk["id"]): max(0.0, float(raw_scores[index]))
            for index, chunk in enumerate(chunks)
        }
    else:
        bm25_by_id = {str(chunk["id"]): 0.0 for chunk in chunks}

    max_bm25 = max(bm25_by_id.values(), default=0.0)
    norm_bm25_by_id = {
        chunk_id: (score / max_bm25 if max_bm25 > 0.0 else 0.0)
        for chunk_id, score in bm25_by_id.items()
    }

    lexical_indices = sorted(
        (
            index
            for index, chunk in enumerate(chunks)
            if bm25_by_id[str(chunk["id"])] > 0.0
        ),
        key=lambda index: (-bm25_by_id[str(chunks[index]["id"])], index),
    )[:candidates]
    lexical_results = [chunks[index] for index in lexical_indices]

    dense_candidates: list[dict] = []
    dense_rank_by_id: dict[str, int] = {}
    for chunk in dense_results:
        chunk_id = str(chunk["id"])
        if chunk_id in dense_rank_by_id:
            continue
        dense_candidates.append(chunk)
        dense_rank_by_id[chunk_id] = len(dense_candidates)
        if len(dense_candidates) >= candidates:
            break

    rrf_scores, fused_chunks, _, first_seen = _compute_rrf(
        [dense_candidates, lexical_results],
        constant=rrf_k,
    )
    fallback_dense_rank = candidates + 1

    return sorted(
        fused_chunks.values(),
        key=lambda chunk: (
            -round(rrf_scores[str(chunk["id"])], 12),
            -round(norm_bm25_by_id.get(str(chunk["id"]), 0.0), 12),
            dense_rank_by_id.get(str(chunk["id"]), fallback_dense_rank),
            first_seen[str(chunk["id"])],
        ),
    )[:top_k]
