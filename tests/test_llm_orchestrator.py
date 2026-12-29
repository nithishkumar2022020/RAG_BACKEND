from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from app.core.config import Settings
from app.core.crypto import sha256_text
from app.services.llm_orchestrator import (
    BYOKContext,
    GenerationRequest,
    InMemorySlotTelemetry,
    LLMOrchestrator,
    LLMProviderError,
    LLMQuotaExhaustedError,
    LLMSlot,
    RawProviderResult,
    strip_json_fences,
)


class FakeClock:
    def __init__(self, initial: float = 1_000.0) -> None:
        self.current = initial

    def __call__(self) -> float:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += seconds


class SampleStructuredOutput(BaseModel):
    title: str
    score: int


def _multi_provider_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "gemini_api_key": "",
        "gemini_api_keys": [
            "AIzaSyPlatformGeminiKeyOne0001",
            "AIzaSyPlatformGeminiKeyTwo0002",
        ],
        "groq_api_keys": ["gsk_PlatformGroqSecretKey0001"],
        "cerebras_api_keys": ["csk_PlatformCerebrasSecret0001"],
        "openrouter_api_keys": ["sk-or-v1-PlatformOpenRouter0001"],
        "llm_default_rpm_limit": 12,
        "llm_default_tpm_limit": 200_000,
        "llm_default_rpd_limit": 1_000,
        "llm_slot_headroom_threshold": 0.85,
        "embedding_batch_size": 2,
        "embedding_dimension": 768,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_subagent_roles_divide_work_across_distinct_keys_and_tiers() -> None:
    """Concurrent/sequential sub-agent roles spread across distinct keys & preferred tiers at 0% load."""
    settings = Settings(
        gemini_api_key="",
        gemini_api_keys=[
            "AIzaSyFastAndQualityGeminiKeyA1",
            "AIzaSyFastAndQualityGeminiKeyB2",
        ],
        groq_api_keys=["gsk_FastAndQualityGroqKeyC3"],
        cerebras_api_keys=["csk_WaferScaleCerebrasKeyD4"],
    )

    called_slots: list[LLMSlot] = []

    def invoker(slot: LLMSlot, request: GenerationRequest) -> RawProviderResult:
        called_slots.append(slot)
        return RawProviderResult(text=f"ok:{request.role}", input_tokens=20, output_tokens=10)

    orchestrator = LLMOrchestrator(settings, provider_invoker=invoker)

    # 4 fast-preferring roles should hit 4 completely distinct slots (zero key collisions!)
    fast_roles = ("planner", "triage", "reflector", "judge")
    fast_slot_ids = [
        orchestrator.generate(f"task for {role}", role=role).slot_id
        for role in fast_roles
    ]
    assert len(set(fast_slot_ids)) == 4

    # Quality-preferring roles ('synthesizer', 'qa') should use quality-tier models and distinct slots
    synth_resp = orchestrator.generate("synthesize findings", role="synthesizer")
    qa_resp = orchestrator.generate("answer user question", role="qa")
    assert synth_resp.slot_id != qa_resp.slot_id
    assert synth_resp.model in {
        settings.gemini_generation_model,
        settings.groq_generation_model,
        settings.cerebras_generation_model,
    }

    # Visual role MUST strictly select vision-capable slots (gemini-2.5-flash), never Groq/Cerebras
    visual_slots = [
        orchestrator.generate(
            "analyze chart",
            role="visual",
            images=[(b"\x89PNG\r\n\x1a\nfake", "image/png")],
        )
        for _ in range(4)
    ]
    assert all(resp.provider == "gemini" for resp in visual_slots)
    assert all(resp.model == "gemini-2.5-flash" for resp in visual_slots)
    # Visual calls across 2 Gemini keys should alternate between both keys
    assert len({resp.slot_id for resp in visual_slots}) == 2


def test_back_to_back_same_role_calls_round_robin_across_keys() -> None:
    """Back-to-back calls for the same role never hammer a single API key when multiple exist."""
    settings = Settings(
        gemini_api_key="",
        gemini_api_keys=[
            "AIzaSyRoundRobinKeyAlpha1111",
            "AIzaSyRoundRobinKeyBravo2222",
            "AIzaSyRoundRobinKeyCharlie333",
        ],
        llm_default_rpm_limit=100,
    )
    orchestrator = LLMOrchestrator(
        settings,
        provider_invoker=lambda slot, req: RawProviderResult(
            text="ok", input_tokens=5, output_tokens=5
        ),
    )

    chosen = [orchestrator.generate("plan step", role="planner").slot_id for _ in range(6)]
    assert len(set(chosen[:3])) == 3
    for idx in range(1, len(chosen)):
        assert chosen[idx] != chosen[idx - 1]


def test_proactive_rotation_at_85_percent_headroom_before_rate_limit() -> None:
    """Once Key 1 crosses 85% RPM or TPM headroom, traffic rotates away before hitting 100%."""
    clock = FakeClock()
    telemetry = InMemorySlotTelemetry(clock=clock)
    settings = Settings(
        gemini_api_key="",
        gemini_api_keys=[
            "AIzaSyHeadroomPrimaryKey0001",
            "AIzaSyHeadroomSecondaryKey02",
        ],
        llm_default_rpm_limit=10,
        llm_default_tpm_limit=10_000,
        llm_slot_headroom_threshold=0.85,
    )
    orchestrator = LLMOrchestrator(
        settings,
        telemetry=telemetry,
        provider_invoker=lambda slot, req: RawProviderResult(
            text="ok", input_tokens=50, output_tokens=50
        ),
    )

    quality_slots = [
        s for s in orchestrator.platform_slots if s.provider == "gemini" and s.tier == "quality"
    ]
    key1_slot, key2_slot = quality_slots[0], quality_slots[1]

    # Seed Key 1 to 9/10 RPM = 90% (>= 85% threshold, still < 100%, zero 429s)
    for _ in range(9):
        telemetry.record_success(key1_slot.slot_id, tokens=100, latency_ms=25.0)

    snap = orchestrator.pool_health_snapshot()
    slot_status_by_id = {entry["slot_id"]: entry["status"] for entry in snap["slots"]}
    assert slot_status_by_id[key1_slot.slot_id] == "near_limit"
    assert slot_status_by_id[key2_slot.slot_id] == "healthy"

    # Multiple back-to-back calls MUST exclusively pick Key 2 while Key 1 is >= 85%
    picked = [orchestrator.generate("synthesize", role="synthesizer").slot_id for _ in range(4)]
    assert picked == [key2_slot.slot_id] * 4


def test_instant_zero_sleep_429_failover_chain_gemini_k1_k2_groq_cerebras() -> None:
    """429 on Gemini Key 1 -> Gemini Key 2 -> Groq fails over to Cerebras in <50ms with zero sleep."""
    clock = FakeClock()
    telemetry = InMemorySlotTelemetry(clock=clock)
    sleep_calls: list[float] = []

    settings = Settings(
        gemini_api_key="",
        gemini_api_keys=[
            "AIzaSyFailoverGeminiKeyOne111",
            "AIzaSyFailoverGeminiKeyTwo222",
        ],
        groq_api_keys=["gsk_FailoverGroqKeyThree3333"],
        cerebras_api_keys=["csk_FailoverCerebrasKeyFour44"],
    )

    attempted_sequence: list[tuple[str, str]] = []

    def invoker(slot: LLMSlot, request: GenerationRequest) -> RawProviderResult:
        attempted_sequence.append((slot.provider, slot.slot_id))
        if slot.provider == "gemini":
            raise LLMQuotaExhaustedError("Gemini 429 quota", retry_after_seconds=25.0)
        if slot.provider == "groq":
            raise LLMQuotaExhaustedError("Groq 429 rate limit", retry_after_seconds=14.0)
        return RawProviderResult(
            text="Synthesized by Cerebras",
            input_tokens=120,
            output_tokens=80,
        )

    orchestrator = LLMOrchestrator(
        settings,
        telemetry=telemetry,
        provider_invoker=invoker,
        sleeper=lambda secs: sleep_calls.append(secs),
    )

    started = time.perf_counter()
    response = orchestrator.generate("Synthesize paper", role="synthesizer")
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    assert response.provider == "cerebras"
    assert response.model == settings.cerebras_generation_model
    assert response.text == "Synthesized by Cerebras"
    assert response.failover_count == 3
    assert response.is_byok is False
    assert sleep_calls == []
    assert elapsed_ms < 50.0
    assert [p for p, _ in attempted_sequence] == ["gemini", "gemini", "groq", "cerebras"]

    # Verify ONLY the 3 rate-limited slots are marked on cooldown while Cerebras + fast slots stay healthy
    health = orchestrator.pool_health_snapshot()
    by_id = {entry["slot_id"]: entry for entry in health["slots"]}
    for _, failed_slot_id in attempted_sequence[:3]:
        assert by_id[failed_slot_id]["status"] == "cooldown"
        assert by_id[failed_slot_id]["total_429s"] == 1
        assert by_id[failed_slot_id]["cooldown_remaining_seconds"] > 0
    assert by_id[response.slot_id]["status"] == "healthy"
    assert by_id[response.slot_id]["total_429s"] == 0


def test_live_sdk_adapters_with_mock_transport_parse_retry_after_and_gemini_retry_delay() -> None:
    """Real google.genai.Client (v1beta) and openai.OpenAI parse 429 Retry-After / retryDelay and fail over."""
    clock = FakeClock()
    telemetry = InMemorySlotTelemetry(clock=clock)
    sleep_calls: list[float] = []

    gemini_key = "AIzaSyTransportGeminiKey00001"
    groq_key = "gsk_TransportGroqKey000000001"
    cerebras_key = "csk_TransportCerebrasKey00001"

    def mock_handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host or ""
        if "generativelanguage.googleapis.com" in host:
            assert "/v1beta/" in request.url.path
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "message": "Resource has been exhausted",
                        "status": "RESOURCE_EXHAUSTED",
                        "details": [{"retryDelay": "22s"}],
                    }
                },
            )
        if "api.groq.com" in host:
            return httpx.Response(
                429,
                headers={"Retry-After": "11"},
                json={"error": {"message": "Rate limit reached", "type": "tokens"}},
            )
        if "api.cerebras.ai" in host:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-123",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "llama-3.3-70b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Live SDK transport success!",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 42,
                        "completion_tokens": 18,
                        "total_tokens": 60,
                    },
                },
            )
        return httpx.Response(500, json={"error": "unexpected host"})

    settings = Settings(
        gemini_api_key="",
        gemini_api_keys=[gemini_key],
        groq_api_keys=[groq_key],
        cerebras_api_keys=[cerebras_key],
    )
    orchestrator = LLMOrchestrator(
        settings,
        telemetry=telemetry,
        transport=httpx.MockTransport(mock_handler),
        sleeper=lambda secs: sleep_calls.append(secs),
    )

    resp = orchestrator.generate("Test live SDK failover", role="synthesizer")
    assert resp.provider == "cerebras"
    assert resp.text == "Live SDK transport success!"
    assert resp.input_tokens == 42
    assert resp.output_tokens == 18
    assert resp.failover_count == 2
    assert sleep_calls == []

    snap = {entry["slot_id"]: entry for entry in orchestrator.pool_health_snapshot()["slots"]}
    gemini_quality_id = f"gemini:gemini-2.5-flash:{sha256_text(gemini_key)[:8]}"
    groq_quality_id = f"groq:llama-3.3-70b-versatile:{sha256_text(groq_key)[:8]}"
    assert snap[gemini_quality_id]["cooldown_remaining_seconds"] == pytest.approx(22.0)
    assert snap[groq_quality_id]["cooldown_remaining_seconds"] == pytest.approx(11.0)


def test_all_slots_cooling_down_short_wait_vs_immediate_429_error() -> None:
    """When all slots are cooling down, <2s waits once and recovers; >=2s raises LLMQuotaExhaustedError immediately."""
    clock = FakeClock()
    telemetry = InMemorySlotTelemetry(clock=clock)
    slept: list[float] = []

    settings = Settings(
        gemini_api_key="AIzaSySingleKeyShortCooldown1",
        gemini_fast_model="",  # single generation slot for deterministic check
    )
    calls = 0

    def invoker(slot: LLMSlot, req: GenerationRequest) -> RawProviderResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise LLMQuotaExhaustedError("Short burst limit", retry_after_seconds=0.75)
        return RawProviderResult(text="Recovered after short wait", input_tokens=5, output_tokens=5)

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        clock.advance(seconds + 0.01)

    orchestrator = LLMOrchestrator(
        settings,
        telemetry=telemetry,
        provider_invoker=invoker,
        sleeper=fake_sleep,
    )

    recovered = orchestrator.generate("retry short", role="qa")
    assert recovered.text == "Recovered after short wait"
    assert len(slept) == 1
    assert slept[0] == pytest.approx(0.75)

    # Now force a long cooldown (>= 2.0s) and verify zero sleep + immediate 429 exception
    slept.clear()
    gen_slot = next(s for s in orchestrator.platform_slots if s.tier != "embedding")
    telemetry.mark_cooldown(gen_slot.slot_id, 15.0)

    with pytest.raises(LLMQuotaExhaustedError) as exc_info:
        orchestrator.generate("should fail fast", role="qa")
    assert exc_info.value.code == 429
    assert exc_info.value.retry_after_seconds == pytest.approx(15.0)
    assert slept == []


def test_streaming_pre_first_token_429_failover() -> None:
    """Streaming fails over cleanly across slots when 429 occurs before the first yielded chunk."""
    clock = FakeClock()
    telemetry = InMemorySlotTelemetry(clock=clock)
    sleep_calls: list[float] = []

    settings = Settings(
        gemini_api_key="",
        gemini_api_keys=["AIzaSyStreamGeminiKey000001"],
        groq_api_keys=["gsk_StreamGroqKey0000000001"],
        cerebras_api_keys=["csk_StreamCerebrasKey000001"],
    )

    def stream_invoker(slot: LLMSlot, req: GenerationRequest) -> Iterator[str]:
        if slot.provider == "gemini":
            raise LLMQuotaExhaustedError("Gemini stream 429 on open", retry_after_seconds=20.0)
        if slot.provider == "groq":

            def broken_before_first_token() -> Iterator[str]:
                yield ""  # empty heartbeat before any real text
                raise LLMQuotaExhaustedError("Groq 429 pre-token", retry_after_seconds=12.0)

            return broken_before_first_token()

        return iter(["Zero-", "downtime ", "stream!"])

    orchestrator = LLMOrchestrator(
        settings,
        telemetry=telemetry,
        stream_invoker=stream_invoker,
        sleeper=lambda s: sleep_calls.append(s),
    )

    chunks = list(orchestrator.stream("Stream answer", role="synthesizer"))
    assert "".join(c.text for c in chunks) == "Zero-downtime stream!"
    assert all(c.provider == "cerebras" for c in chunks)
    assert all(c.failover_count == 2 for c in chunks)
    assert all(c.is_byok is False for c in chunks)
    assert sleep_calls == []


def test_byok_non_strict_prefers_user_keys_and_falls_back_to_platform() -> None:
    """strict_byok=False tries BYOK keys first, then seamlessly falls back to platform keys on 429."""
    settings = Settings(
        gemini_api_key="AIzaSyPlatformFallbackKey001",
        groq_api_keys=["gsk_PlatformFallbackGroq001"],
    )
    user_groq_key = "gsk_VisitorProvidedByokKey99"

    # 1. When BYOK key is healthy, BYOK slot wins with is_byok=True
    orchestrator_ok = LLMOrchestrator(
        settings,
        provider_invoker=lambda slot, req: RawProviderResult(
            text=f"via:{slot.provider}:byok={slot.is_byok}",
            input_tokens=10,
            output_tokens=10,
        ),
    )
    byok = BYOKContext(keys={"groq": [user_groq_key]}, strict_byok=False)
    first = orchestrator_ok.generate("hello", role="synthesizer", byok=byok)
    assert first.is_byok is True
    assert first.provider == "groq"

    # 2. When BYOK key hits 429 on both quality and fast tiers, seamlessly fall back to platform!
    def byok_429_invoker(slot: LLMSlot, req: GenerationRequest) -> RawProviderResult:
        if slot.is_byok:
            raise LLMQuotaExhaustedError("User BYOK key exhausted", retry_after_seconds=45.0)
        return RawProviderResult(text="Platform saved request", input_tokens=8, output_tokens=12)

    orchestrator_fallback = LLMOrchestrator(
        settings,
        provider_invoker=byok_429_invoker,
        sleeper=lambda _: None,
    )
    fallback_resp = orchestrator_fallback.generate("hello", role="synthesizer", byok=byok)
    assert fallback_resp.is_byok is False
    assert fallback_resp.text == "Platform saved request"
    assert fallback_resp.failover_count == 2  # BYOK groq quality + BYOK groq fast -> platform


def test_byok_strict_mode_never_touches_platform_keys() -> None:
    """strict_byok=True strictly isolates requests from platform server keys under all failure modes."""
    platform_touched = False

    def invoker(slot: LLMSlot, req: GenerationRequest) -> RawProviderResult:
        nonlocal platform_touched
        if not slot.is_byok:
            platform_touched = True
            return RawProviderResult(text="LEAKED TO PLATFORM!")
        raise LLMQuotaExhaustedError("BYOK quota hit", retry_after_seconds=30.0)

    settings = Settings(
        gemini_api_key="AIzaSyPlatformMustNeverTouch1",
        groq_api_keys=["gsk_PlatformMustNeverTouch01"],
    )
    orchestrator = LLMOrchestrator(
        settings,
        provider_invoker=invoker,
        sleeper=lambda _: None,
    )

    strict_byok = BYOKContext(
        keys={"groq": ["gsk_StrictUserByokKey000001"]},
        strict_byok=True,
    )
    with pytest.raises(LLMQuotaExhaustedError) as exc_info:
        orchestrator.generate("strict test", role="qa", byok=strict_byok)
    assert exc_info.value.code == 429
    assert platform_touched is False

    # Empty keys with strict_byok=True must reject with 401 and never touch platform
    empty_strict = BYOKContext(keys={}, strict_byok=True)
    with pytest.raises(LLMProviderError) as empty_exc:
        orchestrator.generate("no keys", role="qa", byok=empty_strict)
    assert empty_exc.value.code == 401
    assert platform_touched is False


def test_embed_texts_sha256_cache_dedup_and_zero_external_calls_on_hit() -> None:
    """embed_texts computes sha256(model:dim:task:text), deduplicates inputs, and skips API on cache hit."""
    settings = Settings(
        gemini_api_key="AIzaSyEmbedCacheKey000000001",
        embedding_batch_size=10,
        embedding_dimension=768,
    )
    cache_db: dict[str, list[float]] = {}
    stored_models: list[str] = []
    api_batches: list[list[str]] = []

    def embed_invoker(
        slot: LLMSlot,
        batch: list[str],
        task: str,
        dimensions: int,
    ) -> list[list[float]]:
        api_batches.append(list(batch))
        return [[float(len(text))] * dimensions for text in batch]

    def cache_lookup(hashes: list[str]) -> dict[str, list[float]]:
        return {h: cache_db[h] for h in hashes if h in cache_db}

    def cache_store(new_entries: dict[str, list[float]], model: str) -> None:
        stored_models.append(model)
        cache_db.update(new_entries)

    orchestrator = LLMOrchestrator(settings, embedding_invoker=embed_invoker)

    # First call has duplicate "alpha" -> API should only embed ["alpha", "bravo"] once!
    inputs = ["alpha", "bravo", "alpha"]
    vectors_1 = orchestrator.embed_texts(
        inputs,
        task="RETRIEVAL_DOCUMENT",
        cache_lookup=cache_lookup,
        cache_store=cache_store,
    )
    assert len(api_batches) == 1
    assert api_batches[0] == ["alpha", "bravo"]
    assert len(vectors_1) == 3
    assert vectors_1[0] == vectors_1[2] == [5.0] * 768
    assert vectors_1[1] == [5.0] * 768
    assert stored_models == [settings.gemini_embedding_model]

    expected_alpha_key = sha256_text(
        f"{settings.gemini_embedding_model}:768:RETRIEVAL_DOCUMENT:alpha"
    )
    assert expected_alpha_key in cache_db

    # Second call with 100% cached items must make ZERO external API calls!
    api_batches.clear()
    vectors_2 = orchestrator.embed_texts(
        ["bravo", "alpha"],
        task="RETRIEVAL_DOCUMENT",
        cache_lookup=cache_lookup,
        cache_store=cache_store,
    )
    assert api_batches == []
    assert len(vectors_2) == 2

    # Partial cache hit ("alpha" cached, "charlie" uncached) embeds ONLY ["charlie"]!
    vectors_3 = orchestrator.embed_texts(
        ["alpha", "charlie", "alpha"],
        task="RETRIEVAL_DOCUMENT",
        cache_lookup=cache_lookup,
        cache_store=cache_store,
    )
    assert api_batches == [["charlie"]]
    assert vectors_3[1] == [7.0] * 768
    assert vectors_3[0] == vectors_3[2] == [5.0] * 768


def test_embed_texts_shards_batches_across_gemini_keys_and_fails_over_on_429() -> None:
    """Uncached embedding batches shard across multiple Gemini keys and fail over instantly on 429."""
    clock = FakeClock()
    telemetry = InMemorySlotTelemetry(clock=clock)
    settings = Settings(
        gemini_api_key="",
        gemini_api_keys=[
            "AIzaSyEmbedShardKeyOne00001",
            "AIzaSyEmbedShardKeyTwo00002",
            "AIzaSyEmbedShardKeyThree003",
        ],
        embedding_batch_size=2,
        embedding_dimension=768,
    )

    used_slot_ids: list[str] = []
    fail_first_key_once = True
    first_slot_id = f"gemini:{settings.gemini_embedding_model}:{sha256_text('AIzaSyEmbedShardKeyOne00001')[:8]}"

    def embed_invoker(
        slot: LLMSlot,
        batch: list[str],
        task: str,
        dimensions: int,
    ) -> list[list[float]]:
        nonlocal fail_first_key_once
        used_slot_ids.append(slot.slot_id)
        if fail_first_key_once and slot.slot_id == first_slot_id:
            fail_first_key_once = False
            raise LLMQuotaExhaustedError("Embedding RPM reached", retry_after_seconds=20.0)
        return [[float(idx + 1)] * dimensions for idx in range(len(batch))]

    orchestrator = LLMOrchestrator(
        settings,
        telemetry=telemetry,
        embedding_invoker=embed_invoker,
        sleeper=lambda _: pytest.fail("Should not sleep during multi-key embedding failover"),
    )

    texts = [f"chunk-{i}" for i in range(6)]  # 3 batches of 2
    vectors = orchestrator.embed_texts(texts, task="RETRIEVAL_DOCUMENT")
    assert len(vectors) == 6
    assert all(len(v) == 768 for v in vectors)
    # Batch 1 hit Key 1 (429) -> failed over to Key 2; subsequent batches rotated across healthy keys
    assert first_slot_id in used_slot_ids
    assert len(set(used_slot_ids)) == 3


def test_json_mode_strips_markdown_fences_and_validates_pydantic_schema() -> None:
    """JSON mode strips ```json fences from Groq/Cerebras/OpenRouter and fails over on invalid JSON."""
    assert strip_json_fences('```json\n{"title": "Clean", "score": 9}\n```') == (
        '{"title": "Clean", "score": 9}'
    )
    assert strip_json_fences('Here is the output:\n```\n{"a": 1}\n```') == '{"a": 1}'

    settings = Settings(
        gemini_api_key="",
        groq_api_keys=["gsk_JsonFenceGroqKey0000001"],
        cerebras_api_keys=["csk_JsonFenceCerebrasKey001"],
    )

    def invoker(slot: LLMSlot, req: GenerationRequest) -> RawProviderResult:
        if slot.provider == "groq":
            # Simulate malformed JSON from first slot -> should fail over to Cerebras
            return RawProviderResult(text="not json at all")
        return RawProviderResult(
            text='```json\n{"title": "Transformer Survey", "score": 95}\n```',
            input_tokens=30,
            output_tokens=15,
        )

    orchestrator = LLMOrchestrator(settings, provider_invoker=invoker)
    response = orchestrator.generate(
        "Return structured evaluation",
        role="synthesizer",
        json_schema=SampleStructuredOutput,
    )
    assert response.provider == "cerebras"
    assert response.failover_count == 1
    assert response.text == '{"title": "Transformer Survey", "score": 95}'
    parsed = SampleStructuredOutput.model_validate_json(response.text)
    assert parsed.title == "Transformer Survey"
    assert parsed.score == 95


def test_zero_raw_secret_leakage_in_health_snapshot_repr_callbacks_and_verify_key() -> None:
    """Raw API keys NEVER appear in pool_health_snapshot, LLMSlot repr, telemetry callbacks, or key verification."""
    raw_secrets = [
        "AIzaSySuperSecretGeminiKey987654",
        "gsk_SuperSecretGroqKey987654321",
        "csk_SuperSecretCerebrasKey98765",
        "sk-or-v1-SuperSecretOpenRouter9",
        "sk-proj-UserByokProbeSecret9999",
    ]
    recorded_events: list[tuple[str, int, float, int | None]] = []

    telemetry = InMemorySlotTelemetry(
        on_record=lambda slot_id, tokens, latency, err: recorded_events.append(
            (slot_id, tokens, latency, err)
        )
    )
    settings = Settings(
        gemini_api_key="",
        gemini_api_keys=[raw_secrets[0]],
        groq_api_keys=[raw_secrets[1]],
        cerebras_api_keys=[raw_secrets[2]],
        openrouter_api_keys=[raw_secrets[3]],
    )

    def invoker(slot: LLMSlot, req: GenerationRequest) -> RawProviderResult:
        if slot.is_byok:
            # Simulate upstream SDK echoing raw key inside exception message!
            raise LLMProviderError(
                f"Invalid API key provided: {slot.api_key}",
                code=401,
            )
        return RawProviderResult(text="ok", input_tokens=12, output_tokens=8)

    orchestrator = LLMOrchestrator(
        settings,
        telemetry=telemetry,
        provider_invoker=invoker,
    )

    orchestrator.generate("test telemetry", role="qa")
    snapshot = orchestrator.pool_health_snapshot()
    serialized_snapshot = json.dumps(snapshot)

    for secret in raw_secrets:
        assert secret not in serialized_snapshot
        for slot in orchestrator.platform_slots:
            assert secret not in repr(slot)

    assert snapshot["total_slots"] == len(orchestrator.platform_slots)
    assert snapshot["total_healthy_slots"] == len(orchestrator.platform_slots)
    assert snapshot["active_providers"] == ["cerebras", "gemini", "groq", "openrouter"]
    assert len(recorded_events) == 1
    assert recorded_events[0][1] == 20  # 12 + 8 tokens
    assert recorded_events[0][3] is None

    # Verify verify_single_key scrubs raw secret even when upstream error contains it
    probe_fail = orchestrator.verify_single_key("openai", raw_secrets[4])
    assert probe_fail["valid"] is False
    assert probe_fail["status_code"] == 401
    assert raw_secrets[4] not in json.dumps(probe_fail)
    assert probe_fail["masked_key"] == "sk-p••••9999"


def test_sliding_window_expiration_and_verify_single_key_success() -> None:
    """60s RPM/TPM windows expire cleanly while 24h RPD persists until 86,400s; verify_single_key succeeds."""
    clock = FakeClock()
    telemetry = InMemorySlotTelemetry(clock=clock)
    extra_slots = json.dumps(
        [
            {
                "provider": "openai",
                "api_key": "sk-proj-CustomExtraOpenAISlot01",
                "model": "gpt-4o-mini",
                "tier": "fast",
                "rpm_limit": 15,
            }
        ]
    )
    settings = Settings(
        gemini_api_key="AIzaSyWindowTestKey00000001",
        extra_llm_slots_json=extra_slots,
    )
    orchestrator = LLMOrchestrator(
        settings,
        telemetry=telemetry,
        provider_invoker=lambda slot, req: RawProviderResult(
            text="OK", input_tokens=100, output_tokens=50
        ),
    )

    resp = orchestrator.generate("window check", role="planner")
    snap_t0 = telemetry.snapshot_slot(resp.slot_id)
    assert snap_t0.rpm_used == 1
    assert snap_t0.tpm_used == 150
    assert snap_t0.rpd_used == 1

    # Advance 61s -> 60s RPM & TPM reset to 0, 24h RPD stays 1
    clock.advance(61.0)
    snap_t61 = telemetry.snapshot_slot(resp.slot_id)
    assert snap_t61.rpm_used == 0
    assert snap_t61.tpm_used == 0
    assert snap_t61.rpd_used == 1

    # Advance past 24h -> RPD also resets to 0
    clock.advance(86_400.0)
    snap_t24h = telemetry.snapshot_slot(resp.slot_id)
    assert snap_t24h.rpd_used == 0

    # Test valid key verification + invalid provider / empty key checks
    ok_probe = orchestrator.verify_single_key("gemini", "AIzaSyValidUserByokKey12345")
    assert ok_probe["valid"] is True
    assert ok_probe["status_code"] == 200
    assert ok_probe["error"] is None

    bad_provider = orchestrator.verify_single_key("unknown_llm", "somekey12345")
    assert bad_provider["valid"] is False
    assert bad_provider["status_code"] == 400

    empty_key = orchestrator.verify_single_key("groq", "   ")
    assert empty_key["valid"] is False
    assert empty_key["status_code"] == 400


def test_concurrent_multithreaded_subagents_distribute_load_thread_safely() -> None:
    """Concurrent sub-agent threads safely divide requests across slots with zero race conditions."""
    from concurrent.futures import ThreadPoolExecutor

    settings = _multi_provider_settings(llm_default_rpm_limit=50)
    orchestrator = LLMOrchestrator(
        settings,
        provider_invoker=lambda slot, req: RawProviderResult(
            text=f"{req.role}:{slot.slot_id}",
            input_tokens=25,
            output_tokens=25,
        ),
    )

    roles = [
        "planner",
        "triage",
        "reflector",
        "judge",
        "synthesizer",
        "qa",
        "planner",
        "synthesizer",
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda r: orchestrator.generate(f"concurrent-{r}", role=r),  # type: ignore[arg-type]
                roles,
            )
        )

    assert len(results) == 8
    assert len({r.slot_id for r in results}) >= 5
    health = orchestrator.pool_health_snapshot()
    assert health["summary"]["total_calls"] == 8


def test_live_gemini_embed_and_json_schema_over_mock_transport() -> None:
    """Real google.genai embed_content (768-dim) and structured JSON schema work via httpx.MockTransport."""
    gemini_key = "AIzaSyLiveTransportEmbedJson1"

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8"))
        if ":embedContent" in path or ":batchEmbedContents" in path:
            if "requests" in body:
                count = len(body["requests"])
                return httpx.Response(
                    200,
                    json={
                        "embeddings": [
                            {"values": [0.25] * 768} for _ in range(count)
                        ]
                    },
                )
            return httpx.Response(200, json={"embedding": {"values": [0.25] * 768}})

        # Verify responseMimeType == application/json was sent to Gemini v1beta
        gen_cfg = body.get("generationConfig", {})
        assert gen_cfg.get("responseMimeType") == "application/json"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": '{"title": "Verified", "score": 100}'}],
                            "role": "model",
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 9},
            },
        )

    settings = Settings(
        gemini_api_key=gemini_key,
        embedding_dimension=768,
        embedding_batch_size=4,
    )
    orchestrator = LLMOrchestrator(
        settings,
        transport=httpx.MockTransport(handler),
    )

    structured = orchestrator.generate(
        "Evaluate paper",
        role="synthesizer",
        json_schema=SampleStructuredOutput,
    )
    assert json.loads(structured.text) == {"title": "Verified", "score": 100}

    vectors = orchestrator.embed_texts(["doc one", "doc two"], task="RETRIEVAL_DOCUMENT")
    assert len(vectors) == 2
    assert len(vectors[0]) == 768
    assert vectors[0][0] == pytest.approx(0.25)
