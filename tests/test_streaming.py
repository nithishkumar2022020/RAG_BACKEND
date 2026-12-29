from __future__ import annotations

import json
from collections.abc import Iterator

from app.core.config import Settings
from app.services.llm_orchestrator import (
    GenerationRequest,
    LLMOrchestrator,
    LLMSlot,
)
from app.services.rag import SYSTEM_PROMPT, RagService


class FakeStore:
    def __init__(self, chunks: list[dict] | None = None) -> None:
        self.chunks = (
            chunks
            if chunks is not None
            else [
                {
                    "id": "chunk-1",
                    "document_id": "doc-1",
                    "filename": "notes.pdf",
                    "page": 2,
                    "chunk_index": 0,
                    "text": "Useful excerpt about retrieval evaluation.",
                }
            ]
        )
        self.document_queries: list[str] = []
        self.search_calls: int = 0

    def search(self, vector, limit, document_id=None, document_ids=None):
        self.search_calls += 1
        return self.chunks[:limit]

    def all_chunks(self, document_id=None, document_ids=None):
        return self.chunks

    def get_all_chunks(self, document_id: str):
        self.document_queries.append(document_id)
        return self.chunks


def _make_settings() -> Settings:
    return Settings(
        gemini_api_key="AIzaSyTestStreamKey0000000000001",
        chunking_strategy="fixed",
        embedding_dimension=2,
        embedding_requests_per_minute=99,
        _env_file=None,
    )


def test_rag_streams_orchestrator_chunks_then_citations():
    settings = _make_settings()
    store = FakeStore()
    captured_requests: list[GenerationRequest] = []

    def stream_invoker(slot: LLMSlot, request: GenerationRequest) -> Iterator[str]:
        assert slot.provider == "gemini"
        assert request.role == "qa"
        assert request.system_instruction == SYSTEM_PROMPT
        captured_requests.append(request)
        return iter(["First ", "", "second."])

    orchestrator = LLMOrchestrator(
        settings,
        stream_invoker=stream_invoker,
        embedding_invoker=lambda slot, texts, task, dim: [[1.0, 0.0] for _ in texts],
    )
    service = RagService(settings, store, orchestrator=orchestrator)

    events = list(service.stream_answer("Summarize this document"))

    assert len(captured_requests) == 1
    assert captured_requests[0].prompt.startswith("Question: Summarize this document")
    # Without document_id, hybrid retrieval runs rather than whole-document fetch
    assert store.search_calls == 1
    assert store.document_queries == []
    assert events == [
        ("answer_chunk", {"text": "First "}),
        ("answer_chunk", {"text": "second."}),
        (
            "citations",
            {
                "citations": [
                    {"document_id": "doc-1", "filename": "notes.pdf", "page": 2}
                ],
                "provider": "gemini",
                "model": settings.gemini_generation_model,
            },
        ),
    ]


def test_rag_stream_includes_multi_turn_history_and_whole_doc_retrieval():
    settings = _make_settings()
    store = FakeStore()
    seen_prompts: list[str] = []

    def stream_invoker(slot: LLMSlot, request: GenerationRequest) -> Iterator[str]:
        assert request.system_instruction == SYSTEM_PROMPT
        seen_prompts.append(request.prompt)
        return iter(["Follow-up ", "grounded answer [notes.pdf, p. 2]."])

    orchestrator = LLMOrchestrator(
        settings,
        stream_invoker=stream_invoker,
        embedding_invoker=lambda slot, texts, task, dim: [[1.0, 0.0] for _ in texts],
    )
    service = RagService(settings, store, orchestrator=orchestrator)

    history = [
        {"role": "user", "content": "What page discusses evaluation?"},
        {"role": "assistant", "content": "Page 2 covers evaluation [notes.pdf, p. 2]."},
    ]
    events = list(
        service.stream_answer(
            "Evaluate the methodology in detail",
            document_id="doc-1",
            conversation_history=history,
        )
    )

    assert store.document_queries == ["doc-1"]
    assert store.search_calls == 0
    assert len(seen_prompts) == 1
    assert seen_prompts[0].startswith("Prior conversation (JSON):\n")
    history_block, rest = seen_prompts[0].split("\n\nQuestion: ", maxsplit=1)
    parsed_history = json.loads(
        history_block.removeprefix("Prior conversation (JSON):\n")
    )
    assert parsed_history == history
    assert rest.startswith("Evaluate the methodology in detail\n\nExcerpts (JSON):\n")
    assert events[0] == ("answer_chunk", {"text": "Follow-up "})
    assert events[1] == (
        "answer_chunk",
        {"text": "grounded answer [notes.pdf, p. 2]."},
    )
    assert events[2][0] == "citations"
    assert events[2][1]["citations"] == [
        {"document_id": "doc-1", "filename": "notes.pdf", "page": 2}
    ]


def test_rag_stream_handles_empty_store_without_calling_orchestrator():
    settings = _make_settings()
    store = FakeStore(chunks=[])
    stream_called = False

    def stream_invoker(slot: LLMSlot, request: GenerationRequest) -> Iterator[str]:
        nonlocal stream_called
        stream_called = True
        return iter(["unexpected"])

    orchestrator = LLMOrchestrator(
        settings,
        stream_invoker=stream_invoker,
        embedding_invoker=lambda slot, texts, task, dim: [[1.0, 0.0] for _ in texts],
    )
    service = RagService(settings, store, orchestrator=orchestrator)

    events = list(service.stream_answer("What does the paper conclude?"))

    assert not stream_called
    assert events == [
        ("answer_chunk", {"text": "No relevant PDF content was found."}),
        ("citations", {"citations": [], "provider": None, "model": None}),
    ]
