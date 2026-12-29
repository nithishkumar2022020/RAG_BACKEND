import io
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from pypdf import PageObject, PdfWriter
from pypdf.generic import ContentStream, DecodedStreamObject, DictionaryObject, NameObject

from app.core.auth import require_authenticated_client
from app.core.config import Settings
from app.research.store import ResearchRepository
from app.services.document_parser import extract_pdf_with_mistral_ocr
from app.services.llm_orchestrator import (
    LLMOrchestrator,
    LLMQuotaExhaustedError,
    compute_local_hash_embedding,
)
from app.services.pdf_ingestion import extract_pdf
from app.services.rag import RagService
from app.services.reranker import CrossEncoderReranker


def test_eight_cloud_orchestrator_and_three_cloud_vision_failover():
    settings = Settings(
        _env_file=None,
        gemini_api_keys=["gem-k1"],
        groq_api_keys=["groq-k1"],
        github_models_api_keys=["ghp-models-k1"],
        mistral_api_keys=["mistral-k1"],
        sambanova_api_keys=["samba-k1"],
        cerebras_api_keys=["cerebras-k1"],
        openrouter_api_keys=["or-k1"],
        cloudflare_ai_api_keys=["cf-k1"],
        cloudflare_account_id="cf-acct-123",
    )
    attempted_vision_providers: list[str] = []

    def fake_invoker(slot, request):
        if request.role == "visual":
            attempted_vision_providers.append(slot.provider)
            if slot.provider in {"gemini", "github_models"}:
                raise LLMQuotaExhaustedError(f"{slot.provider} vision 429", retry_after_seconds=30)
            return {"text": f"Transcribed figure via {slot.provider}:{slot.model}", "input_tokens": 50, "output_tokens": 20}
        return {"text": f"ok:{slot.provider}", "input_tokens": 10, "output_tokens": 5}

    orch = LLMOrchestrator(settings, provider_invoker=fake_invoker, sleeper=lambda _: None)
    snap = orch.pool_health_snapshot()
    assert set(snap["active_providers"]) >= {
        "gemini",
        "groq",
        "github_models",
        "mistral",
        "sambanova",
        "cerebras",
        "openrouter",
        "cloudflare_ai",
    }

    # Vision request fails over across Gemini -> GitHub Models -> Mistral Pixtral seamlessly!
    vis_resp = orch.generate(
        "Describe figure 1",
        role="visual",
        images=[(b"\x89PNG\r\n\x1a\nfakepng", "image/png")],
    )
    assert vis_resp.provider == "mistral"
    assert "pixtral" in vis_resp.model
    assert "gemini" in attempted_vision_providers
    assert "github_models" in attempted_vision_providers


def test_multi_provider_canonical_768d_embeddings_voyage_jina_cloudflare_and_local_hash():
    # 1. Local zero-key deterministic 768d hash embedding
    local_settings = Settings(_env_file=None, embedding_provider="local_hash")
    local_orch = LLMOrchestrator(local_settings)
    vecs = local_orch.embed_texts(["Retrieval augmented generation", "Retrieval augmented generation"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 768
    assert vecs[0] == vecs[1]
    norm = sum(v * v for v in vecs[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-6
    assert compute_local_hash_embedding("", 768) == [0.0] * 768

    # 2. Voyage AI (1024d Matryoshka -> L2-normalized 768d) + Jina v3 (native 768d) + Cloudflare BGE (768d)
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        if "voyageai.com" in url:
            assert body["output_dimension"] == 1024
            raw_1024 = [1.0] * 1024
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": raw_1024}]})
        if "jina.ai" in url:
            assert body["dimensions"] == 768
            assert body["task"] == "retrieval.query"
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5] * 768}]})
        if "cloudflare.com" in url:
            return httpx.Response(200, json={"result": {"data": [[0.25] * 768]}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)

    voyage_orch = LLMOrchestrator(
        Settings(_env_file=None, embedding_provider="voyage", voyage_api_keys=["pa-voyage-test"]),
        transport=transport,
    )
    v_vec = voyage_orch.embed_texts(["Academic paper text"], task="RETRIEVAL_DOCUMENT")[0]
    assert len(v_vec) == 768
    assert abs((sum(x * x for x in v_vec) ** 0.5) - 1.0) < 1e-6

    jina_orch = LLMOrchestrator(
        Settings(_env_file=None, embedding_provider="jina", jina_api_keys=["jina-test-key"]),
        transport=transport,
    )
    j_vec = jina_orch.embed_texts(["What is the sample size?"], task="RETRIEVAL_QUERY")[0]
    assert len(j_vec) == 768

    cf_orch = LLMOrchestrator(
        Settings(
            _env_file=None,
            embedding_provider="cloudflare",
            cloudflare_ai_api_keys=["cf-token"],
            cloudflare_account_id="acct-99",
        ),
        transport=transport,
    )
    cf_vec = cf_orch.embed_texts(["Biomedical passage"], task="RETRIEVAL_DOCUMENT")[0]
    assert len(cf_vec) == 768


def test_cross_encoder_reranker_failover_voyage_to_jina_to_cohere_and_local_fallback():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "voyageai.com" in url:
            calls.append("voyage")
            return httpx.Response(429, headers={"Retry-After": "45"}, json={"detail": "rate limit"})
        if "jina.ai" in url:
            calls.append("jina")
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 1, "relevance_score": 0.96},
                        {"index": 0, "relevance_score": 0.41},
                    ]
                },
            )
        return httpx.Response(500)

    settings = Settings(
        _env_file=None,
        voyage_api_keys=["pa-v1"],
        jina_api_keys=["jina-k1"],
    )
    reranker = CrossEncoderReranker(settings, transport=httpx.MockTransport(handler))
    candidates = [
        {"id": "c0", "text": "Incidental mention of microplastics.", "rrf_score": 0.031},
        {"id": "c1", "text": "Exact methodology: 42% latency reduction in hybrid RAG.", "rrf_score": 0.029},
    ]
    ranked = reranker.rerank("What latency reduction did hybrid RAG achieve?", candidates, top_k=2)
    assert calls == ["voyage", "jina"]
    assert ranked[0]["id"] == "c1"
    assert ranked[0]["rerank_provider"] == "jina"

    # Zero-key local academic phrase & quantitative proximity fallback
    offline_reranker = CrossEncoderReranker(Settings(_env_file=None))
    local_ranked = offline_reranker.rerank(
        "What percentage latency reduction was reported?",
        candidates,
        top_k=2,
    )
    assert local_ranked[0]["id"] == "c1"


def test_rag_service_zero_downtime_when_query_embedding_hits_429(tmp_path: Path):
    repo = ResearchRepository(f"sqlite:///{tmp_path / 'zero_429.db'}")
    repo.create_schema()
    ws = repo.get_or_create_default_workspace("researcher-1")
    source_id = ws.workspace_id  # deterministic valid UUID
    from app.research.models import ResearchSource, ResearchSourceKind, SourceAccessLevel

    repo.add_source(
        ResearchSource(
            source_id=source_id,
            workspace_id=ws.workspace_id,
            kind=ResearchSourceKind.UPLOADED_PDF,
            title="hybrid-rag-study.pdf",
            access_level=SourceAccessLevel.USER_PROVIDED,
        ),
        "researcher-1",
    )
    repo.upsert_document_chunks(
        ws.workspace_id,
        "researcher-1",
        source_id,
        [
            {
                "id": "11111111-1111-1111-1111-111111111111",
                "page": 3,
                "section": "Results",
                "chunk_index": 0,
                "text": "Cross-encoder reranking improved citation F1 to 93.4% across 500 biomedical queries.",
            }
        ],
        [[0.1] * 768],
    )

    settings = Settings(
        _env_file=None,
        groq_api_keys=["gsk-free-1"],
        embedding_provider="gemini",  # No Gemini keys configured -> embed_texts raises error!
        embedding_fallback_to_lexical_on_quota=True,
    )
    orch = LLMOrchestrator(
        settings,
        provider_invoker=lambda slot, req: {
            "text": "Citation F1 reached 93.4% [hybrid-rag-study.pdf, p. 3].",
            "input_tokens": 40,
            "output_tokens": 15,
        },
    )
    rag = RagService(settings, repo, orchestrator=orch)
    result = rag.answer(
        "What citation F1 did cross-encoder reranking achieve?",
        owner_id="researcher-1",
        workspace_id=ws.workspace_id,
    )
    assert "93.4%" in result["answer"]
    assert result["provider"] == "groq"
    assert result["citations"][0]["page"] == 3
    repo.close()


def test_two_column_pdf_layout_reordering_and_mistral_ocr_parser():
    # Build a real 2-column academic PDF page using pypdf content streams
    writer = PdfWriter()
    page = PageObject.create_blank_page(width=612, height=792)
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    resources = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})})
    page[NameObject("/Resources")] = resources

    ops: list[str] = []
    # Header
    ops.append("BT /F1 14 Tf 180 720 Td (Two-Column IEEE Paper Title) Tj ET")
    # 8 lines in Left Column (x=60) and 8 lines in Right Column (x=330) at identical y heights!
    for i in range(8):
        y = 620 - i * 30
        ops.append(f"BT /F1 10 Tf 60 {y} Td (LeftColLine{i + 1} methodology detail) Tj ET")
        ops.append(f"BT /F1 10 Tf 330 {y} Td (RightColLine{i + 1} empirical result) Tj ET")

    stream = DecodedStreamObject()
    stream.set_data("\n".join(ops).encode("latin1"))
    page[NameObject("/Contents")] = ContentStream(stream, writer)
    writer.add_page(page)

    buf = io.BytesIO()
    writer.write(buf)
    pdf_bytes = buf.getvalue()

    extracted = extract_pdf(pdf_bytes)
    assert len(extracted) == 1
    page_text = extracted[0][1]
    # Left column lines must appear as a contiguous block BEFORE right column lines!
    assert page_text.index("LeftColLine8") < page_text.index("RightColLine1")

    # Test Mistral OCR Markdown/LaTeX parser
    ocr_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "pages": [
                    {"index": 0, "markdown": "## Abstract\n\nFormula: $$E = mc^2$$\n\n| Model | F1 |\n|---|---|"}
                ]
            },
        )
    )
    ocr_pages = extract_pdf_with_mistral_ocr(
        pdf_bytes,
        Settings(_env_file=None, mistral_api_keys=["mistral-free-key"]),
        transport=ocr_transport,
    )
    assert ocr_pages is not None
    assert "$$E = mc^2$$" in ocr_pages[0][1]


def test_researcher_multi_oidc_orcid_google_and_github_auth():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()

    now = int(time.time())
    orcid_token = jwt.encode(
        {
            "iss": "https://orcid.org",
            "aud": "APP-ORCID123",
            "sub": "0000-0002-1825-0097",
            "iat": now - 10,
            "exp": now + 600,
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "orcid-k1"},
    )
    settings = Settings(
        _env_file=None,
        identity_provider="multi_oidc",
        orcid_client_id="APP-ORCID123",
        github_oauth_enabled=True,
    )
    with patch("app.core.auth._oidc_jwks_client") as mock_jwks:
        mock_jwks.return_value.get_signing_key_from_jwt.return_value = SimpleNamespace(key=public_key)
        claims = require_authenticated_client(
            HTTPAuthorizationCredentials(scheme="Bearer", credentials=orcid_token),
            settings,
            {},
        )
        assert claims is not None
        assert claims["sub"] == "orcid:0000-0002-1825-0097"
        assert claims["idp"] == "orcid"

    with patch("app.core.auth.httpx.get") as mock_gh:
        mock_gh.return_value = httpx.Response(200, json={"id": 998877, "login": "dr-smith", "name": "Dr. Smith"})
        gh_claims = require_authenticated_client(
            HTTPAuthorizationCredentials(scheme="Bearer", credentials="gho_valid_researcher_token"),
            settings,
            {},
        )
        assert gh_claims is not None
        assert gh_claims["sub"] == "github:998877"

    with pytest.raises(HTTPException) as exc_info:
        require_authenticated_client(None, settings, {})
    assert exc_info.value.status_code == 401
