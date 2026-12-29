from __future__ import annotations

import base64
import json
import logging
import re
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from threading import Lock, RLock
from typing import Any, Literal, Protocol

import httpx
import openai
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.core.crypto import mask_api_key, sha256_text

logger = logging.getLogger(__name__)

AgentRole = Literal[
    "planner",
    "triage",
    "reflector",
    "synthesizer",
    "qa",
    "visual",
    "judge",
    "embedding",
]
SlotTier = Literal["fast", "quality", "vision", "embedding"]
SlotHealthStatus = Literal["healthy", "warming", "near_limit", "cooldown"]

SUPPORTED_PROVIDERS: frozenset[str] = frozenset(
    {
        "gemini",
        "groq",
        "cerebras",
        "github_models",
        "mistral",
        "sambanova",
        "openrouter",
        "cloudflare_ai",
        "voyage",
        "jina",
        "cohere",
        "openai",
    }
)

GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
OPENAI_DEFAULT_QUALITY_MODEL = "gpt-4o"
OPENAI_DEFAULT_FAST_MODEL = "gpt-4o-mini"

DEFAULT_429_COOLDOWN_SECONDS = 30.0
AUTH_ERROR_COOLDOWN_SECONDS = 300.0
SHORT_COOLDOWN_WAIT_CEILING_SECONDS = 2.0
WARMING_UTILIZATION_RATIO = 0.60
MAX_CACHED_CLIENTS = 128

_FAST_PREFERRED_ROLES: frozenset[str] = frozenset(
    {"planner", "triage", "reflector", "judge"}
)
_QUALITY_PREFERRED_ROLES: frozenset[str] = frozenset({"synthesizer", "qa"})

_ROLE_AFFINITY_OFFSETS: dict[str, int] = {
    "planner": 0,
    "triage": 1,
    "reflector": 2,
    "judge": 3,
    "synthesizer": 0,
    "qa": 1,
    "visual": 0,
    "embedding": 0,
}

_FENCED_BLOCK_RE = re.compile(
    r"```(?:json)?\s*([\s\S]*?)\s*```",
    re.IGNORECASE,
)
_DURATION_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)?", re.IGNORECASE)


class LLMQuotaExhaustedError(Exception):
    """Raised when all eligible LLM slots are rate-limited / out of quota (HTTP 429)."""

    code: int = 429

    def __init__(
        self,
        message: str = "All eligible LLM slots have exhausted their rate-limit quota.",
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        self.code = 429
        self.retry_after_seconds = retry_after_seconds
        super().__init__(message)


class LLMProviderError(Exception):
    """Raised when LLM provider invocations fail with a non-quota error."""

    def __init__(
        self,
        message: str,
        code: int = 500,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        self.code = int(code)
        self.retry_after_seconds = retry_after_seconds
        super().__init__(message)


@dataclass
class BYOKContext:
    """Request-scoped user Bring-Your-Own-Key configuration."""

    keys: dict[str, list[str]] = field(default_factory=dict)
    strict_byok: bool = False

    def normalized_keys(self) -> dict[str, list[str]]:
        normalized: dict[str, list[str]] = {}
        for raw_provider, raw_list in self.keys.items():
            provider = raw_provider.strip().lower()
            if provider not in SUPPORTED_PROVIDERS:
                continue
            deduped: list[str] = []
            for raw_key in raw_list:
                cleaned = raw_key.strip()
                if cleaned and cleaned not in deduped:
                    deduped.append(cleaned)
            if deduped:
                normalized[provider] = deduped
        return normalized


def make_slot_id(provider: str, model: str, api_key: str) -> str:
    """Create a deterministic, secret-safe slot identifier."""
    provider_clean = provider.strip().lower()
    model_clean = model.strip()
    digest_prefix = sha256_text(api_key.strip())[:8]
    return f"{provider_clean}:{model_clean}:{digest_prefix}"


def _fit_and_normalize_vector(raw: list[float], dimensions: int) -> list[float]:
    """Slice/pad Matryoshka vectors to `dimensions` and L2-normalize for cosine HNSW."""
    if len(raw) >= dimensions:
        trimmed = [float(v) for v in raw[:dimensions]]
    else:
        trimmed = [float(v) for v in raw] + [0.0] * (dimensions - len(raw))
    norm_sq = sum(v * v for v in trimmed)
    if norm_sq <= 1e-16:
        return trimmed
    inv_norm = norm_sq ** -0.5
    return [v * inv_norm for v in trimmed]


def compute_local_hash_embedding(text: str, dimensions: int = 768) -> list[float]:
    """Zero-API-key, zero-429 deterministic signed word + char n-gram embedding."""
    vec = [0.0] * dimensions
    normalized = re.sub(r"\s+", " ", text.casefold()).strip()
    if not normalized:
        return vec
    words = re.findall(r"[a-z0-9]{2,}", normalized)
    features: list[tuple[str, float]] = []
    for idx, word in enumerate(words):
        features.append((f"w:{word}", 1.5))
        if idx + 1 < len(words):
            features.append((f"bg:{word}_{words[idx + 1]}", 1.1))
        if len(word) >= 4:
            padded = f"<{word}>"
            for i in range(len(padded) - 2):
                features.append((f"c3:{padded[i : i + 3]}", 0.45))

    for feat, weight in features:
        digest = sha256_text(feat)
        bucket = int(digest[:8], 16) % dimensions
        sign = 1.0 if (int(digest[8:10], 16) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    return _fit_and_normalize_vector(vec, dimensions)


@dataclass
class LLMSlot:
    """Configuration for a single (provider, model, api_key) execution slot."""

    slot_id: str
    provider: str
    model: str
    api_key: str = field(repr=False)
    base_url: str
    tier: SlotTier
    rpm_limit: int
    tpm_limit: int
    rpd_limit: int
    supports_vision: bool = False
    supports_json: bool = True
    is_byok: bool = False
    masked_key: str = ""

    def __post_init__(self) -> None:
        self.provider = self.provider.strip().lower()
        self.model = self.model.strip()
        self.api_key = self.api_key.strip()
        if not self.slot_id:
            self.slot_id = make_slot_id(self.provider, self.model, self.api_key)
        if not self.masked_key:
            self.masked_key = mask_api_key(self.api_key)


@dataclass
class OrchestratorResponse:
    text: str
    provider: str
    model: str
    slot_id: str
    input_tokens: int
    output_tokens: int
    is_byok: bool
    failover_count: int
    latency_ms: float


@dataclass
class OrchestratorStreamChunk:
    text: str
    provider: str
    model: str
    slot_id: str
    is_byok: bool
    failover_count: int


@dataclass
class GenerationRequest:
    prompt: str
    role: AgentRole = "qa"
    system_instruction: str | None = None
    images: list[tuple[bytes, str]] = field(default_factory=list)
    json_schema: type[BaseModel] | bool | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None


@dataclass
class RawProviderResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class SlotMetricsSnapshot:
    rpm_used: int
    tpm_used: int
    rpd_used: int
    cooldown_until: float
    cooldown_remaining_seconds: float
    ewma_latency_ms: float
    total_calls: int
    total_429s: int
    total_errors: int


class SlotTelemetryStore(Protocol):
    """Protocol for thread-safe per-slot sliding-window rate & latency telemetry."""

    def now(self) -> float: ...

    def snapshot_slot(self, slot_id: str) -> SlotMetricsSnapshot: ...

    def register_attempt(self, slot_id: str) -> None: ...

    def record_success(
        self,
        slot_id: str,
        tokens: int,
        latency_ms: float,
        *,
        attempt_already_counted: bool = False,
    ) -> None: ...

    def record_error(
        self,
        slot_id: str,
        error_code: int,
        latency_ms: float,
        *,
        retry_after_seconds: float | None = None,
        attempt_already_counted: bool = False,
    ) -> None: ...

    def mark_cooldown(self, slot_id: str, retry_seconds: float) -> None: ...


@dataclass
class _MutableSlotState:
    requests_60s: deque[float] = field(default_factory=deque)
    tokens_60s: deque[tuple[float, int]] = field(default_factory=deque)
    requests_24h: deque[float] = field(default_factory=deque)
    cooldown_until: float = 0.0
    ewma_latency_ms: float = 0.0
    has_latency_sample: bool = False
    total_calls: int = 0
    total_429s: int = 0
    total_errors: int = 0


class InMemorySlotTelemetry:
    """Thread-safe in-memory sliding-window telemetry tracker for LLM slots."""

    def __init__(
        self,
        *,
        on_record: Callable[[str, int, float, int | None], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        ewma_alpha: float = 0.3,
    ) -> None:
        self._lock = RLock()
        self._states: dict[str, _MutableSlotState] = {}
        self._on_record = on_record
        self._clock = clock
        self._ewma_alpha = ewma_alpha

    def now(self) -> float:
        return float(self._clock())

    def _get_and_prune(self, slot_id: str, current_time: float) -> _MutableSlotState:
        state = self._states.get(slot_id)
        if state is None:
            state = _MutableSlotState()
            self._states[slot_id] = state
            return state

        cutoff_60s = current_time - 60.0
        cutoff_24h = current_time - 86_400.0

        while state.requests_60s and state.requests_60s[0] <= cutoff_60s:
            state.requests_60s.popleft()
        while state.tokens_60s and state.tokens_60s[0][0] <= cutoff_60s:
            state.tokens_60s.popleft()
        while state.requests_24h and state.requests_24h[0] <= cutoff_24h:
            state.requests_24h.popleft()

        return state

    def snapshot_slot(self, slot_id: str) -> SlotMetricsSnapshot:
        with self._lock:
            current_time = self.now()
            state = self._get_and_prune(slot_id, current_time)
            tpm_used = sum(tokens for _, tokens in state.tokens_60s)
            cooldown_remaining = max(0.0, state.cooldown_until - current_time)
            return SlotMetricsSnapshot(
                rpm_used=len(state.requests_60s),
                tpm_used=tpm_used,
                rpd_used=len(state.requests_24h),
                cooldown_until=state.cooldown_until,
                cooldown_remaining_seconds=cooldown_remaining,
                ewma_latency_ms=state.ewma_latency_ms,
                total_calls=state.total_calls,
                total_429s=state.total_429s,
                total_errors=state.total_errors,
            )

    def register_attempt(self, slot_id: str) -> None:
        with self._lock:
            current_time = self.now()
            state = self._get_and_prune(slot_id, current_time)
            state.requests_60s.append(current_time)
            state.requests_24h.append(current_time)
            state.total_calls += 1

    def record_success(
        self,
        slot_id: str,
        tokens: int,
        latency_ms: float,
        *,
        attempt_already_counted: bool = False,
    ) -> None:
        safe_tokens = max(0, int(tokens))
        safe_latency = max(0.0, float(latency_ms))
        with self._lock:
            current_time = self.now()
            state = self._get_and_prune(slot_id, current_time)
            if not attempt_already_counted:
                state.requests_60s.append(current_time)
                state.requests_24h.append(current_time)
                state.total_calls += 1
            if safe_tokens > 0:
                state.tokens_60s.append((current_time, safe_tokens))
            if not state.has_latency_sample:
                state.ewma_latency_ms = safe_latency
                state.has_latency_sample = True
            else:
                state.ewma_latency_ms = (
                    self._ewma_alpha * safe_latency
                    + (1.0 - self._ewma_alpha) * state.ewma_latency_ms
                )
        self._emit_callback(slot_id, safe_tokens, safe_latency, None)

    def record_error(
        self,
        slot_id: str,
        error_code: int,
        latency_ms: float,
        *,
        retry_after_seconds: float | None = None,
        attempt_already_counted: bool = False,
    ) -> None:
        safe_latency = max(0.0, float(latency_ms))
        code = int(error_code)
        with self._lock:
            current_time = self.now()
            state = self._get_and_prune(slot_id, current_time)
            if not attempt_already_counted:
                state.requests_60s.append(current_time)
                state.requests_24h.append(current_time)
                state.total_calls += 1
            state.total_errors += 1
            if code == 429:
                state.total_429s += 1
            if retry_after_seconds is not None and retry_after_seconds > 0:
                state.cooldown_until = max(
                    state.cooldown_until,
                    current_time + float(retry_after_seconds),
                )
        self._emit_callback(slot_id, 0, safe_latency, code)

    def mark_cooldown(self, slot_id: str, retry_seconds: float) -> None:
        duration = max(0.0, float(retry_seconds))
        if duration <= 0.0:
            return
        with self._lock:
            current_time = self.now()
            state = self._get_and_prune(slot_id, current_time)
            state.cooldown_until = max(state.cooldown_until, current_time + duration)

    def _emit_callback(
        self,
        slot_id: str,
        tokens: int,
        latency_ms: float,
        error_code: int | None,
    ) -> None:
        if self._on_record is None:
            return
        try:
            self._on_record(slot_id, tokens, latency_ms, error_code)
        except Exception:
            logger.warning(
                "Telemetry persistence callback failed for slot %s",
                slot_id,
                exc_info=True,
            )


def strip_json_fences(raw_text: str) -> str:
    """Strip accidental Markdown ```json ... ``` wrappers around JSON payloads."""
    cleaned = raw_text.strip()
    if not cleaned:
        return cleaned

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        return cleaned.strip()

    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError:
        match = _FENCED_BLOCK_RE.search(cleaned)
        if match:
            return match.group(1).strip()
        return cleaned


def _parse_duration_header(raw_value: str) -> float | None:
    stripped = raw_value.strip()
    if not stripped:
        return None
    try:
        return max(0.0, float(stripped))
    except ValueError:
        pass

    # Support composite durations such as "2m30s", "1500ms", "6.5s"
    tokens = list(_DURATION_TOKEN_RE.finditer(stripped))
    if tokens and "".join(m.group(0) for m in tokens).replace(" ", "") == stripped.replace(
        " ", ""
    ):
        total_seconds = 0.0
        for match in tokens:
            amount = float(match.group(1))
            unit = (match.group(2) or "s").lower()
            if unit == "ms":
                total_seconds += amount / 1000.0
            elif unit == "s":
                total_seconds += amount
            elif unit == "m":
                total_seconds += amount * 60.0
            elif unit == "h":
                total_seconds += amount * 3600.0
        return max(0.0, total_seconds)

    try:
        parsed_dt = parsedate_to_datetime(stripped)
        delta = parsed_dt.timestamp() - time.time()
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return None


def _extract_retry_delay_from_payload(payload: Any) -> float | None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "retryDelay" and isinstance(value, str):
                parsed = _parse_duration_header(value)
                if parsed is not None:
                    return parsed
            nested = _extract_retry_delay_from_payload(value)
            if nested is not None:
                return nested
    elif isinstance(payload, list):
        for item in payload:
            nested = _extract_retry_delay_from_payload(item)
            if nested is not None:
                return nested
    return None


def extract_retry_after_seconds(
    *,
    headers: httpx.Headers | dict[str, str] | None = None,
    payload: Any = None,
    default: float = DEFAULT_429_COOLDOWN_SECONDS,
) -> float:
    if headers:
        lowered = {str(k).lower(): str(v) for k, v in headers.items()}
        if "retry-after-ms" in lowered:
            try:
                return max(0.0, float(lowered["retry-after-ms"]) / 1000.0)
            except ValueError:
                pass
        if "retry-after" in lowered:
            parsed = _parse_duration_header(lowered["retry-after"])
            if parsed is not None:
                return parsed
        for reset_header in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
            if reset_header in lowered:
                parsed = _parse_duration_header(lowered[reset_header])
                if parsed is not None and parsed <= 3600.0:
                    return parsed

    payload_delay = _extract_retry_delay_from_payload(payload)
    if payload_delay is not None:
        return payload_delay

    return default


def _sanitize_secrets(message: str, secrets: list[str]) -> str:
    sanitized = message
    for secret in secrets:
        cleaned = secret.strip()
        if cleaned and cleaned in sanitized:
            sanitized = sanitized.replace(cleaned, mask_api_key(cleaned))
    return sanitized


ProviderInvoker = Callable[
    [LLMSlot, GenerationRequest],
    RawProviderResult | dict[str, Any] | str,
]
StreamInvoker = Callable[[LLMSlot, GenerationRequest], Iterator[str]]
EmbeddingInvoker = Callable[[LLMSlot, list[str], str, int], list[list[float]]]


class LLMOrchestrator:
    """Zero-downtime multi-key, multi-provider LLM router with proactive work division."""

    def __init__(
        self,
        settings: Settings,
        *,
        telemetry: SlotTelemetryStore | None = None,
        provider_invoker: ProviderInvoker | None = None,
        stream_invoker: StreamInvoker | None = None,
        embedding_invoker: EmbeddingInvoker | None = None,
        transport: httpx.BaseTransport | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.telemetry: SlotTelemetryStore = telemetry or InMemorySlotTelemetry()
        self._provider_invoker = provider_invoker
        self._stream_invoker = stream_invoker
        self._embedding_invoker = embedding_invoker
        self._transport = transport
        self._sleeper = sleeper

        self._rr_lock = Lock()
        self._role_counters: dict[str, int] = {}

        self._client_lock = Lock()
        self._gemini_clients: OrderedDict[str, genai.Client] = OrderedDict()
        self._openai_clients: OrderedDict[str, openai.OpenAI] = OrderedDict()

        self._platform_slots: list[LLMSlot] = self._build_platform_slots()

    @property
    def platform_slots(self) -> tuple[LLMSlot, ...]:
        return tuple(self._platform_slots)

    def _build_platform_slots(self) -> list[LLMSlot]:
        slots: list[LLMSlot] = []
        seen_slot_ids: set[str] = set()

        def add_slot(slot: LLMSlot) -> None:
            if slot.slot_id not in seen_slot_ids:
                seen_slot_ids.add(slot.slot_id)
                slots.append(slot)

        for key in self.settings.effective_gemini_keys:
            for slot in self._slots_for_provider_key("gemini", key, is_byok=False):
                add_slot(slot)

        for key in self.settings.groq_api_keys:
            for slot in self._slots_for_provider_key("groq", key, is_byok=False):
                add_slot(slot)

        for key in self.settings.cerebras_api_keys:
            for slot in self._slots_for_provider_key("cerebras", key, is_byok=False):
                add_slot(slot)

        for key in self.settings.github_models_api_keys:
            for slot in self._slots_for_provider_key("github_models", key, is_byok=False):
                add_slot(slot)

        for key in self.settings.mistral_api_keys:
            for slot in self._slots_for_provider_key("mistral", key, is_byok=False):
                add_slot(slot)

        for key in self.settings.sambanova_api_keys:
            for slot in self._slots_for_provider_key("sambanova", key, is_byok=False):
                add_slot(slot)

        for key in self.settings.openrouter_api_keys:
            for slot in self._slots_for_provider_key("openrouter", key, is_byok=False):
                add_slot(slot)

        if self.settings.effective_cloudflare_account_id:
            for key in self.settings.cloudflare_ai_api_keys:
                for slot in self._slots_for_provider_key(
                    "cloudflare_ai",
                    key,
                    is_byok=False,
                ):
                    add_slot(slot)

        for key in self.settings.voyage_api_keys:
            for slot in self._slots_for_provider_key("voyage", key, is_byok=False):
                add_slot(slot)

        for key in self.settings.jina_api_keys:
            for slot in self._slots_for_provider_key("jina", key, is_byok=False):
                add_slot(slot)

        if self.settings.extra_llm_slots_json.strip():
            extra_configs = json.loads(self.settings.extra_llm_slots_json)
            for item in extra_configs:
                if not isinstance(item, dict):
                    continue
                provider = str(item.get("provider", "")).strip().lower()
                api_key = str(item.get("api_key", "")).strip()
                if provider not in SUPPORTED_PROVIDERS or not api_key:
                    continue
                tier_raw = str(item.get("tier", "quality")).strip().lower()
                tier: SlotTier = (
                    tier_raw  # type: ignore[assignment]
                    if tier_raw in {"fast", "quality", "vision", "embedding"}
                    else "quality"
                )
                model = str(
                    item.get("model") or self._default_model_for_tier(provider, tier)
                ).strip()
                base_url = str(
                    item.get("base_url") or self._default_base_url(provider)
                ).strip()
                supports_vision = bool(
                    item.get(
                        "supports_vision",
                        tier == "vision"
                        or (provider in {"gemini", "openai"} and tier == "quality"),
                    )
                )
                supports_json = bool(item.get("supports_json", tier != "embedding"))
                add_slot(
                    LLMSlot(
                        slot_id=make_slot_id(provider, model, api_key),
                        provider=provider,
                        model=model,
                        api_key=api_key,
                        base_url=base_url,
                        tier=tier,
                        rpm_limit=int(
                            item.get("rpm_limit", self.settings.llm_default_rpm_limit)
                        ),
                        tpm_limit=int(
                            item.get("tpm_limit", self.settings.llm_default_tpm_limit)
                        ),
                        rpd_limit=int(
                            item.get("rpd_limit", self.settings.llm_default_rpd_limit)
                        ),
                        supports_vision=supports_vision,
                        supports_json=supports_json,
                        is_byok=bool(item.get("is_byok", False)),
                    )
                )

        return slots

    def _default_base_url(self, provider: str) -> str:
        if provider == "gemini":
            return GEMINI_DEFAULT_BASE_URL
        if provider == "groq":
            return self.settings.groq_base_url
        if provider == "cerebras":
            return self.settings.cerebras_base_url
        if provider == "github_models":
            return self.settings.github_models_base_url
        if provider == "mistral":
            return self.settings.mistral_base_url
        if provider == "sambanova":
            return self.settings.sambanova_base_url
        if provider == "openrouter":
            return self.settings.openrouter_base_url
        if provider == "cloudflare_ai":
            acct = self.settings.effective_cloudflare_account_id or "account"
            return f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/v1"
        if provider == "voyage":
            return self.settings.voyage_base_url
        if provider == "jina":
            return self.settings.jina_base_url
        if provider == "cohere":
            return self.settings.cohere_base_url
        if provider == "openai":
            return OPENAI_DEFAULT_BASE_URL
        raise ValueError(f"Unsupported LLM provider: {provider}")

    def _default_model_for_tier(self, provider: str, tier: SlotTier) -> str:
        if provider == "gemini":
            if tier == "embedding":
                return self.settings.gemini_embedding_model
            if tier == "fast":
                return self.settings.gemini_fast_model
            return self.settings.gemini_generation_model
        if provider == "groq":
            if tier == "fast":
                return self.settings.groq_fast_model
            return self.settings.groq_generation_model
        if provider == "cerebras":
            return self.settings.cerebras_generation_model
        if provider == "github_models":
            if tier == "fast":
                return self.settings.github_models_fast_model
            return self.settings.github_models_generation_model
        if provider == "mistral":
            if tier == "vision":
                return self.settings.mistral_vision_model
            return self.settings.mistral_generation_model
        if provider == "sambanova":
            if tier == "fast":
                return self.settings.sambanova_fast_model
            return self.settings.sambanova_generation_model
        if provider == "openrouter":
            return self.settings.openrouter_generation_model
        if provider == "cloudflare_ai":
            if tier == "embedding":
                return self.settings.cloudflare_ai_embedding_model
            return self.settings.cloudflare_ai_generation_model
        if provider == "voyage":
            return self.settings.voyage_embedding_model
        if provider == "jina":
            return self.settings.jina_embedding_model
        if provider == "cohere":
            return self.settings.cohere_rerank_model
        if provider == "openai":
            if tier == "fast":
                return OPENAI_DEFAULT_FAST_MODEL
            return OPENAI_DEFAULT_QUALITY_MODEL
        raise ValueError(f"Unsupported LLM provider: {provider}")

    def _slots_for_provider_key(
        self,
        provider: str,
        api_key: str,
        *,
        is_byok: bool,
    ) -> list[LLMSlot]:
        cleaned_key = api_key.strip()
        if not cleaned_key:
            return []

        rpm = self.settings.llm_default_rpm_limit
        tpm = self.settings.llm_default_tpm_limit
        rpd = self.settings.llm_default_rpd_limit
        base_url = self._default_base_url(provider)
        built: list[LLMSlot] = []

        if provider == "gemini":
            built.append(
                LLMSlot(
                    slot_id=make_slot_id("gemini", self.settings.gemini_generation_model, cleaned_key),
                    provider="gemini",
                    model=self.settings.gemini_generation_model,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="quality",
                    rpm_limit=rpm,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=True,
                    supports_json=True,
                    is_byok=is_byok,
                )
            )
            if (
                self.settings.gemini_fast_model
                and self.settings.gemini_fast_model != self.settings.gemini_generation_model
            ):
                built.append(
                    LLMSlot(
                        slot_id=make_slot_id("gemini", self.settings.gemini_fast_model, cleaned_key),
                        provider="gemini",
                        model=self.settings.gemini_fast_model,
                        api_key=cleaned_key,
                        base_url=base_url,
                        tier="fast",
                        rpm_limit=rpm,
                        tpm_limit=tpm,
                        rpd_limit=rpd,
                        supports_vision=False,
                        supports_json=True,
                        is_byok=is_byok,
                    )
                )
            built.append(
                LLMSlot(
                    slot_id=make_slot_id("gemini", self.settings.gemini_embedding_model, cleaned_key),
                    provider="gemini",
                    model=self.settings.gemini_embedding_model,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="embedding",
                    rpm_limit=self.settings.embedding_requests_per_minute,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=False,
                    supports_json=False,
                    is_byok=is_byok,
                )
            )
            return built

        if provider == "groq":
            built.append(
                LLMSlot(
                    slot_id=make_slot_id("groq", self.settings.groq_generation_model, cleaned_key),
                    provider="groq",
                    model=self.settings.groq_generation_model,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="quality",
                    rpm_limit=rpm,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=False,
                    supports_json=True,
                    is_byok=is_byok,
                )
            )
            if (
                self.settings.groq_fast_model
                and self.settings.groq_fast_model != self.settings.groq_generation_model
            ):
                built.append(
                    LLMSlot(
                        slot_id=make_slot_id("groq", self.settings.groq_fast_model, cleaned_key),
                        provider="groq",
                        model=self.settings.groq_fast_model,
                        api_key=cleaned_key,
                        base_url=base_url,
                        tier="fast",
                        rpm_limit=rpm,
                        tpm_limit=tpm,
                        rpd_limit=rpd,
                        supports_vision=False,
                        supports_json=True,
                        is_byok=is_byok,
                    )
                )
            return built

        if provider == "cerebras":
            built.append(
                LLMSlot(
                    slot_id=make_slot_id(
                        "cerebras",
                        self.settings.cerebras_generation_model,
                        cleaned_key,
                    ),
                    provider="cerebras",
                    model=self.settings.cerebras_generation_model,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="quality",
                    rpm_limit=rpm,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=False,
                    supports_json=True,
                    is_byok=is_byok,
                )
            )
            return built

        if provider == "openrouter":
            built.append(
                LLMSlot(
                    slot_id=make_slot_id(
                        "openrouter",
                        self.settings.openrouter_generation_model,
                        cleaned_key,
                    ),
                    provider="openrouter",
                    model=self.settings.openrouter_generation_model,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="quality",
                    rpm_limit=rpm,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=False,
                    supports_json=True,
                    is_byok=is_byok,
                )
            )
            return built

        if provider == "github_models":
            built.append(
                LLMSlot(
                    slot_id=make_slot_id(
                        "github_models",
                        self.settings.github_models_generation_model,
                        cleaned_key,
                    ),
                    provider="github_models",
                    model=self.settings.github_models_generation_model,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="quality",
                    rpm_limit=rpm,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=True,
                    supports_json=True,
                    is_byok=is_byok,
                )
            )
            if (
                self.settings.github_models_fast_model
                and self.settings.github_models_fast_model
                != self.settings.github_models_generation_model
            ):
                built.append(
                    LLMSlot(
                        slot_id=make_slot_id(
                            "github_models",
                            self.settings.github_models_fast_model,
                            cleaned_key,
                        ),
                        provider="github_models",
                        model=self.settings.github_models_fast_model,
                        api_key=cleaned_key,
                        base_url=base_url,
                        tier="fast",
                        rpm_limit=rpm,
                        tpm_limit=tpm,
                        rpd_limit=rpd,
                        supports_vision=True,
                        supports_json=True,
                        is_byok=is_byok,
                    )
                )
            return built

        if provider == "mistral":
            built.append(
                LLMSlot(
                    slot_id=make_slot_id(
                        "mistral",
                        self.settings.mistral_generation_model,
                        cleaned_key,
                    ),
                    provider="mistral",
                    model=self.settings.mistral_generation_model,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="fast",
                    rpm_limit=rpm,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=False,
                    supports_json=True,
                    is_byok=is_byok,
                )
            )
            if self.settings.mistral_vision_model:
                built.append(
                    LLMSlot(
                        slot_id=make_slot_id(
                            "mistral",
                            self.settings.mistral_vision_model,
                            cleaned_key,
                        ),
                        provider="mistral",
                        model=self.settings.mistral_vision_model,
                        api_key=cleaned_key,
                        base_url=base_url,
                        tier="vision",
                        rpm_limit=rpm,
                        tpm_limit=tpm,
                        rpd_limit=rpd,
                        supports_vision=True,
                        supports_json=True,
                        is_byok=is_byok,
                    )
                )
            return built

        if provider == "sambanova":
            built.append(
                LLMSlot(
                    slot_id=make_slot_id(
                        "sambanova",
                        self.settings.sambanova_generation_model,
                        cleaned_key,
                    ),
                    provider="sambanova",
                    model=self.settings.sambanova_generation_model,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="quality",
                    rpm_limit=rpm,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=False,
                    supports_json=True,
                    is_byok=is_byok,
                )
            )
            if (
                self.settings.sambanova_fast_model
                and self.settings.sambanova_fast_model
                != self.settings.sambanova_generation_model
            ):
                built.append(
                    LLMSlot(
                        slot_id=make_slot_id(
                            "sambanova",
                            self.settings.sambanova_fast_model,
                            cleaned_key,
                        ),
                        provider="sambanova",
                        model=self.settings.sambanova_fast_model,
                        api_key=cleaned_key,
                        base_url=base_url,
                        tier="fast",
                        rpm_limit=rpm,
                        tpm_limit=tpm,
                        rpd_limit=rpd,
                        supports_vision=False,
                        supports_json=True,
                        is_byok=is_byok,
                    )
                )
            return built

        if provider == "cloudflare_ai":
            if self.settings.effective_cloudflare_account_id:
                built.append(
                    LLMSlot(
                        slot_id=make_slot_id(
                            "cloudflare_ai",
                            self.settings.cloudflare_ai_generation_model,
                            cleaned_key,
                        ),
                        provider="cloudflare_ai",
                        model=self.settings.cloudflare_ai_generation_model,
                        api_key=cleaned_key,
                        base_url=base_url,
                        tier="quality",
                        rpm_limit=rpm,
                        tpm_limit=tpm,
                        rpd_limit=rpd,
                        supports_vision=False,
                        supports_json=True,
                        is_byok=is_byok,
                    )
                )
                built.append(
                    LLMSlot(
                        slot_id=make_slot_id(
                            "cloudflare_ai",
                            self.settings.cloudflare_ai_embedding_model,
                            cleaned_key,
                        ),
                        provider="cloudflare_ai",
                        model=self.settings.cloudflare_ai_embedding_model,
                        api_key=cleaned_key,
                        base_url=base_url,
                        tier="embedding",
                        rpm_limit=self.settings.embedding_requests_per_minute,
                        tpm_limit=tpm,
                        rpd_limit=rpd,
                        supports_vision=False,
                        supports_json=False,
                        is_byok=is_byok,
                    )
                )
            return built

        if provider == "voyage":
            built.append(
                LLMSlot(
                    slot_id=make_slot_id(
                        "voyage",
                        self.settings.voyage_embedding_model,
                        cleaned_key,
                    ),
                    provider="voyage",
                    model=self.settings.voyage_embedding_model,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="embedding",
                    rpm_limit=self.settings.embedding_requests_per_minute,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=False,
                    supports_json=False,
                    is_byok=is_byok,
                )
            )
            return built

        if provider == "jina":
            built.append(
                LLMSlot(
                    slot_id=make_slot_id(
                        "jina",
                        self.settings.jina_embedding_model,
                        cleaned_key,
                    ),
                    provider="jina",
                    model=self.settings.jina_embedding_model,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="embedding",
                    rpm_limit=self.settings.embedding_requests_per_minute,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=False,
                    supports_json=False,
                    is_byok=is_byok,
                )
            )
            return built

        if provider == "openai":
            built.append(
                LLMSlot(
                    slot_id=make_slot_id("openai", OPENAI_DEFAULT_QUALITY_MODEL, cleaned_key),
                    provider="openai",
                    model=OPENAI_DEFAULT_QUALITY_MODEL,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="quality",
                    rpm_limit=rpm,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=True,
                    supports_json=True,
                    is_byok=is_byok,
                )
            )
            built.append(
                LLMSlot(
                    slot_id=make_slot_id("openai", OPENAI_DEFAULT_FAST_MODEL, cleaned_key),
                    provider="openai",
                    model=OPENAI_DEFAULT_FAST_MODEL,
                    api_key=cleaned_key,
                    base_url=base_url,
                    tier="fast",
                    rpm_limit=rpm,
                    tpm_limit=tpm,
                    rpd_limit=rpd,
                    supports_vision=True,
                    supports_json=True,
                    is_byok=is_byok,
                )
            )
            return built

        return built

    def _build_byok_slots(self, byok: BYOKContext | None) -> list[LLMSlot]:
        if byok is None:
            return []
        normalized = byok.normalized_keys()
        if not normalized:
            return []

        slots: list[LLMSlot] = []
        seen: set[str] = set()
        provider_order = [
            "gemini",
            "groq",
            "cerebras",
            "github_models",
            "mistral",
            "sambanova",
            "openrouter",
            "cloudflare_ai",
            "voyage",
            "jina",
            "openai",
        ]
        for provider in provider_order:
            for key in normalized.get(provider, ()):
                for slot in self._slots_for_provider_key(provider, key, is_byok=True):
                    if slot.slot_id not in seen:
                        seen.add(slot.slot_id)
                        slots.append(slot)
        return slots

    def _next_role_sequence(self, role: AgentRole) -> int:
        with self._rr_lock:
            seq = self._role_counters.get(role, 0)
            self._role_counters[role] = seq + 1
            return seq

    def slot_utilization(self, slot: LLMSlot, snap: SlotMetricsSnapshot | None = None) -> float:
        metrics = snap or self.telemetry.snapshot_slot(slot.slot_id)
        rpm_ratio = metrics.rpm_used / max(slot.rpm_limit, 1)
        tpm_ratio = metrics.tpm_used / max(slot.tpm_limit, 1)
        rpd_ratio = metrics.rpd_used / max(slot.rpd_limit, 1)
        return max(rpm_ratio, tpm_ratio, rpd_ratio)

    def _rank_bucket(
        self,
        bucket: list[LLMSlot],
        *,
        role: AgentRole,
        role_seq: int,
    ) -> tuple[list[LLMSlot], list[tuple[LLMSlot, float]]]:
        """Partition bucket into ranked active slots and cooling-down slots."""
        if not bucket:
            return [], []

        offset = _ROLE_AFFINITY_OFFSETS.get(role, 0)
        count = len(bucket)
        start_idx = (role_seq + offset) % count
        threshold = self.settings.llm_slot_headroom_threshold

        active_scored: list[tuple[int, float, int, LLMSlot]] = []
        cooling: list[tuple[LLMSlot, float]] = []

        for index, slot in enumerate(bucket):
            snap = self.telemetry.snapshot_slot(slot.slot_id)
            if snap.cooldown_remaining_seconds > 0.0:
                cooling.append((slot, snap.cooldown_remaining_seconds))
                continue

            utilization = self.slot_utilization(slot, snap)
            if utilization < threshold:
                band = 0
            elif utilization < 1.0:
                band = 1
            else:
                band = 2

            ring_rank = (index - start_idx) % count
            headroom = 1.0 - utilization
            combined_score = headroom - 0.25 * (ring_rank / max(count, 1))
            active_scored.append((band, -combined_score, ring_rank, slot))

        active_scored.sort(key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in active_scored], cooling

    def _partition_pool_for_role(
        self,
        pool: list[LLMSlot],
        *,
        role: AgentRole,
        require_vision: bool,
        require_json: bool,
    ) -> tuple[list[LLMSlot], list[LLMSlot]]:
        if role == "embedding":
            target_emb_provider = (
                "cloudflare_ai"
                if self.settings.embedding_provider == "cloudflare"
                else self.settings.embedding_provider
            )
            emb_slots = [
                s
                for s in pool
                if s.tier == "embedding" and s.provider == target_emb_provider
            ]
            return emb_slots, []

        eligible = [
            s
            for s in pool
            if s.tier != "embedding"
            and (not require_vision or s.supports_vision)
            and (not require_json or s.supports_json)
        ]

        if role == "visual" or require_vision:
            primary = [s for s in eligible if s.tier in {"vision", "quality"}]
            fallback = [s for s in eligible if s not in primary]
            return primary, fallback

        if role in _FAST_PREFERRED_ROLES:
            primary = [
                s
                for s in eligible
                if s.tier == "fast" or s.provider == "cerebras"
            ]
            fallback = [s for s in eligible if s not in primary]
            return primary, fallback

        if role in _QUALITY_PREFERRED_ROLES:
            primary = [
                s
                for s in eligible
                if s.tier in {"quality", "vision"} or s.provider == "cerebras"
            ]
            fallback = [s for s in eligible if s not in primary]
            return primary, fallback

        return eligible, []

    def select_candidates(
        self,
        *,
        role: AgentRole,
        byok: BYOKContext | None = None,
        require_vision: bool = False,
        require_json: bool = False,
    ) -> tuple[list[LLMSlot], list[tuple[LLMSlot, float]], int]:
        """Return `(ordered_active_slots, cooling_slots, total_eligible_count)`."""
        role_seq = self._next_role_sequence(role)
        byok_slots = self._build_byok_slots(byok)
        strict_byok = bool(byok and byok.strict_byok)

        pools: list[list[LLMSlot]] = []
        if byok_slots:
            pools.append(byok_slots)
        if not strict_byok:
            pools.append(self._platform_slots)

        ordered_active: list[LLMSlot] = []
        cooling_all: list[tuple[LLMSlot, float]] = []
        seen_ids: set[str] = set()
        total_eligible = 0

        for pool in pools:
            primary, fallback = self._partition_pool_for_role(
                pool,
                role=role,
                require_vision=require_vision,
                require_json=require_json,
            )
            for bucket in (primary, fallback):
                deduped_bucket = [s for s in bucket if s.slot_id not in seen_ids]
                for s in deduped_bucket:
                    seen_ids.add(s.slot_id)
                total_eligible += len(deduped_bucket)
                ranked, cooling = self._rank_bucket(
                    deduped_bucket,
                    role=role,
                    role_seq=role_seq,
                )
                ordered_active.extend(ranked)
                cooling_all.extend(cooling)

        return ordered_active, cooling_all, total_eligible

    @staticmethod
    def _normalize_images(
        images: list[tuple[bytes, str] | bytes | dict[str, Any]] | None,
    ) -> list[tuple[bytes, str]]:
        if not images:
            return []
        normalized: list[tuple[bytes, str]] = []
        for item in images:
            if isinstance(item, bytes):
                normalized.append((item, "image/png"))
            elif isinstance(item, tuple) and len(item) == 2:
                data, mime = item
                normalized.append((bytes(data), str(mime or "image/png")))
            elif isinstance(item, dict) and "data" in item:
                normalized.append(
                    (bytes(item["data"]), str(item.get("mime_type") or "image/png"))
                )
            else:
                raise ValueError("Unsupported image input; expected bytes or (bytes, mime_type)")
        return normalized

    @staticmethod
    def _validate_and_clean_json(
        raw_text: str,
        json_schema: type[BaseModel] | bool | None,
    ) -> str:
        if not json_schema:
            return raw_text
        cleaned = strip_json_fences(raw_text)
        if not cleaned:
            raise LLMProviderError("Provider returned empty JSON response", code=502)
        try:
            json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMProviderError(
                f"Provider returned malformed JSON output: {exc.msg}",
                code=502,
            ) from exc

        if isinstance(json_schema, type) and issubclass(json_schema, BaseModel):
            try:
                json_schema.model_validate_json(cleaned)
            except ValidationError as exc:
                raise LLMProviderError(
                    f"Provider JSON failed schema validation for {json_schema.__name__}",
                    code=502,
                ) from exc

        return cleaned

    def generate(
        self,
        prompt: str,
        *,
        role: AgentRole = "qa",
        system_instruction: str | None = None,
        images: list[tuple[bytes, str] | bytes | dict[str, Any]] | None = None,
        json_schema: type[BaseModel] | bool | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        byok: BYOKContext | None = None,
    ) -> OrchestratorResponse:
        normalized_images = self._normalize_images(images)
        require_vision = role == "visual" or bool(normalized_images)
        require_json = bool(json_schema)

        request = GenerationRequest(
            prompt=prompt,
            role=role,
            system_instruction=system_instruction,
            images=normalized_images,
            json_schema=json_schema,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )

        candidates, cooling, total_eligible = self.select_candidates(
            role=role,
            byok=byok,
            require_vision=require_vision,
            require_json=require_json,
        )
        if total_eligible == 0:
            code = 401 if (byok and byok.strict_byok) else 503
            raise LLMProviderError(
                f"No eligible LLM slots configured for role '{role}'",
                code=code,
            )

        failover_count = 0
        last_provider_error: LLMProviderError | None = None
        saw_rate_limit = bool(cooling)
        retry_delays: list[float] = [rem for _, rem in cooling]

        # If every eligible slot is currently cooling down, wait only when shortest < 2.0s
        if not candidates and cooling:
            shortest_slot, shortest_wait = min(cooling, key=lambda item: item[1])
            if shortest_wait < SHORT_COOLDOWN_WAIT_CEILING_SECONDS:
                self._sleeper(shortest_wait)
                candidates = [shortest_slot]
            else:
                raise LLMQuotaExhaustedError(
                    "All eligible LLM slots are currently cooling down.",
                    retry_after_seconds=round(shortest_wait, 3),
                )

        attempted_after_short_wait = False
        idx = 0
        while idx < len(candidates):
            slot = candidates[idx]
            idx += 1

            # Re-check cooldown in case a concurrent thread just marked this slot on cooldown
            snap = self.telemetry.snapshot_slot(slot.slot_id)
            if snap.cooldown_remaining_seconds > 0.0 and not attempted_after_short_wait:
                saw_rate_limit = True
                retry_delays.append(snap.cooldown_remaining_seconds)
                continue

            started_at = time.monotonic()
            self.telemetry.register_attempt(slot.slot_id)
            try:
                raw_result = self._invoke_slot(slot, request)
                cleaned_text = self._validate_and_clean_json(raw_result.text, json_schema)
                latency_ms = (time.monotonic() - started_at) * 1000.0
                total_tokens = max(0, raw_result.input_tokens) + max(
                    0, raw_result.output_tokens
                )
                self.telemetry.record_success(
                    slot.slot_id,
                    total_tokens,
                    latency_ms,
                    attempt_already_counted=True,
                )
                return OrchestratorResponse(
                    text=cleaned_text,
                    provider=slot.provider,
                    model=slot.model,
                    slot_id=slot.slot_id,
                    input_tokens=raw_result.input_tokens,
                    output_tokens=raw_result.output_tokens,
                    is_byok=slot.is_byok,
                    failover_count=failover_count,
                    latency_ms=round(latency_ms, 3),
                )
            except LLMQuotaExhaustedError as exc:
                latency_ms = (time.monotonic() - started_at) * 1000.0
                retry_sec = (
                    exc.retry_after_seconds
                    if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0
                    else DEFAULT_429_COOLDOWN_SECONDS
                )
                self.telemetry.mark_cooldown(slot.slot_id, retry_sec)
                self.telemetry.record_error(
                    slot.slot_id,
                    429,
                    latency_ms,
                    retry_after_seconds=retry_sec,
                    attempt_already_counted=True,
                )
                saw_rate_limit = True
                retry_delays.append(retry_sec)
                failover_count += 1
                logger.warning(
                    {
                        "event": "llm_slot_rate_limited_failover",
                        "slot_id": slot.slot_id,
                        "provider": slot.provider,
                        "model": slot.model,
                        "retry_after_seconds": round(retry_sec, 2),
                        "failover_count": failover_count,
                    }
                )
            except LLMProviderError as exc:
                latency_ms = (time.monotonic() - started_at) * 1000.0
                if exc.code == 429:
                    retry_sec = (
                        exc.retry_after_seconds
                        if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0
                        else DEFAULT_429_COOLDOWN_SECONDS
                    )
                    self.telemetry.mark_cooldown(slot.slot_id, retry_sec)
                    self.telemetry.record_error(
                        slot.slot_id,
                        429,
                        latency_ms,
                        retry_after_seconds=retry_sec,
                        attempt_already_counted=True,
                    )
                    saw_rate_limit = True
                    retry_delays.append(retry_sec)
                else:
                    if exc.code in {401, 403}:
                        self.telemetry.mark_cooldown(
                            slot.slot_id, AUTH_ERROR_COOLDOWN_SECONDS
                        )
                    self.telemetry.record_error(
                        slot.slot_id,
                        exc.code,
                        latency_ms,
                        attempt_already_counted=True,
                    )
                    last_provider_error = exc
                failover_count += 1
                logger.warning(
                    {
                        "event": "llm_slot_error_failover",
                        "slot_id": slot.slot_id,
                        "provider": slot.provider,
                        "model": slot.model,
                        "status_code": exc.code,
                        "failover_count": failover_count,
                    }
                )

            # Only if every candidate has failed and all slots are on a very short (<2s) cooldown,
            # perform a single bounded wait and try the soonest-available slot once.
            if (
                idx >= len(candidates)
                and not attempted_after_short_wait
                and saw_rate_limit
                and last_provider_error is None
            ):
                all_pool_slots = [*candidates, *[s for s, _ in cooling]]
                remaining_waits = [
                    (s, self.telemetry.snapshot_slot(s.slot_id).cooldown_remaining_seconds)
                    for s in all_pool_slots
                ]
                positive_waits = [(s, w) for s, w in remaining_waits if w > 0.0]
                if positive_waits:
                    soonest_slot, soonest_wait = min(positive_waits, key=lambda item: item[1])
                    if soonest_wait < SHORT_COOLDOWN_WAIT_CEILING_SECONDS:
                        attempted_after_short_wait = True
                        self._sleeper(soonest_wait)
                        candidates.append(soonest_slot)

        if saw_rate_limit and last_provider_error is None:
            min_retry = min(retry_delays) if retry_delays else DEFAULT_429_COOLDOWN_SECONDS
            raise LLMQuotaExhaustedError(
                "All eligible LLM slots exhausted rate-limit quota.",
                retry_after_seconds=round(min_retry, 3),
            )
        if last_provider_error is not None:
            raise last_provider_error
        raise LLMQuotaExhaustedError(
            "All eligible LLM slots are unavailable.",
            retry_after_seconds=DEFAULT_429_COOLDOWN_SECONDS,
        )

    def stream(
        self,
        prompt: str,
        *,
        role: AgentRole = "qa",
        system_instruction: str | None = None,
        images: list[tuple[bytes, str] | bytes | dict[str, Any]] | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        byok: BYOKContext | None = None,
    ) -> Iterator[OrchestratorStreamChunk]:
        normalized_images = self._normalize_images(images)
        require_vision = role == "visual" or bool(normalized_images)

        request = GenerationRequest(
            prompt=prompt,
            role=role,
            system_instruction=system_instruction,
            images=normalized_images,
            json_schema=None,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )

        candidates, cooling, total_eligible = self.select_candidates(
            role=role,
            byok=byok,
            require_vision=require_vision,
            require_json=False,
        )
        if total_eligible == 0:
            code = 401 if (byok and byok.strict_byok) else 503
            raise LLMProviderError(
                f"No eligible LLM slots configured for streaming role '{role}'",
                code=code,
            )

        if not candidates and cooling:
            shortest_slot, shortest_wait = min(cooling, key=lambda item: item[1])
            if shortest_wait < SHORT_COOLDOWN_WAIT_CEILING_SECONDS:
                self._sleeper(shortest_wait)
                candidates = [shortest_slot]
            else:
                raise LLMQuotaExhaustedError(
                    "All eligible streaming LLM slots are currently cooling down.",
                    retry_after_seconds=round(shortest_wait, 3),
                )

        failover_count = 0
        last_provider_error: LLMProviderError | None = None
        saw_rate_limit = bool(cooling)
        retry_delays: list[float] = [rem for _, rem in cooling]
        attempted_after_short_wait = False

        idx = 0
        while idx < len(candidates):
            slot = candidates[idx]
            idx += 1

            snap = self.telemetry.snapshot_slot(slot.slot_id)
            if snap.cooldown_remaining_seconds > 0.0 and not attempted_after_short_wait:
                saw_rate_limit = True
                retry_delays.append(snap.cooldown_remaining_seconds)
                continue

            started_at = time.monotonic()
            self.telemetry.register_attempt(slot.slot_id)
            try:
                raw_iter = iter(self._stream_slot(slot, request))
                first_text: str | None = None
                for piece in raw_iter:
                    if piece:
                        first_text = piece
                        break

                if first_text is None:
                    latency_ms = (time.monotonic() - started_at) * 1000.0
                    self.telemetry.record_success(
                        slot.slot_id,
                        0,
                        latency_ms,
                        attempt_already_counted=True,
                    )
                    return iter(())

                captured_failover = failover_count

                def _chunk_generator(
                    chosen_slot: LLMSlot,
                    initial_text: str,
                    remaining_iter: Iterator[str],
                    stream_start: float,
                    failovers: int,
                ) -> Iterator[OrchestratorStreamChunk]:
                    char_count = len(initial_text)
                    completed_ok = False
                    try:
                        yield OrchestratorStreamChunk(
                            text=initial_text,
                            provider=chosen_slot.provider,
                            model=chosen_slot.model,
                            slot_id=chosen_slot.slot_id,
                            is_byok=chosen_slot.is_byok,
                            failover_count=failovers,
                        )
                        for chunk_text in remaining_iter:
                            if chunk_text:
                                char_count += len(chunk_text)
                                yield OrchestratorStreamChunk(
                                    text=chunk_text,
                                    provider=chosen_slot.provider,
                                    model=chosen_slot.model,
                                    slot_id=chosen_slot.slot_id,
                                    is_byok=chosen_slot.is_byok,
                                    failover_count=failovers,
                                )
                        completed_ok = True
                    except Exception as exc:
                        normalized_exc = self._normalize_provider_exception(exc, chosen_slot)
                        elapsed_ms = (time.monotonic() - stream_start) * 1000.0
                        if isinstance(normalized_exc, LLMQuotaExhaustedError):
                            retry_sec = (
                                normalized_exc.retry_after_seconds
                                or DEFAULT_429_COOLDOWN_SECONDS
                            )
                            self.telemetry.mark_cooldown(chosen_slot.slot_id, retry_sec)
                            self.telemetry.record_error(
                                chosen_slot.slot_id,
                                429,
                                elapsed_ms,
                                retry_after_seconds=retry_sec,
                                attempt_already_counted=True,
                            )
                        else:
                            self.telemetry.record_error(
                                chosen_slot.slot_id,
                                normalized_exc.code,
                                elapsed_ms,
                                attempt_already_counted=True,
                            )
                        raise normalized_exc from exc
                    finally:
                        if completed_ok:
                            elapsed_ms = (time.monotonic() - stream_start) * 1000.0
                            est_tokens = max(1, (len(prompt) + char_count) // 4)
                            self.telemetry.record_success(
                                chosen_slot.slot_id,
                                est_tokens,
                                elapsed_ms,
                                attempt_already_counted=True,
                            )

                return _chunk_generator(
                    slot,
                    first_text,
                    raw_iter,
                    started_at,
                    captured_failover,
                )
            except LLMQuotaExhaustedError as exc:
                latency_ms = (time.monotonic() - started_at) * 1000.0
                retry_sec = (
                    exc.retry_after_seconds
                    if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0
                    else DEFAULT_429_COOLDOWN_SECONDS
                )
                self.telemetry.mark_cooldown(slot.slot_id, retry_sec)
                self.telemetry.record_error(
                    slot.slot_id,
                    429,
                    latency_ms,
                    retry_after_seconds=retry_sec,
                    attempt_already_counted=True,
                )
                saw_rate_limit = True
                retry_delays.append(retry_sec)
                failover_count += 1
            except LLMProviderError as exc:
                latency_ms = (time.monotonic() - started_at) * 1000.0
                if exc.code == 429:
                    retry_sec = (
                        exc.retry_after_seconds
                        if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0
                        else DEFAULT_429_COOLDOWN_SECONDS
                    )
                    self.telemetry.mark_cooldown(slot.slot_id, retry_sec)
                    self.telemetry.record_error(
                        slot.slot_id,
                        429,
                        latency_ms,
                        retry_after_seconds=retry_sec,
                        attempt_already_counted=True,
                    )
                    saw_rate_limit = True
                    retry_delays.append(retry_sec)
                else:
                    if exc.code in {401, 403}:
                        self.telemetry.mark_cooldown(
                            slot.slot_id, AUTH_ERROR_COOLDOWN_SECONDS
                        )
                    self.telemetry.record_error(
                        slot.slot_id,
                        exc.code,
                        latency_ms,
                        attempt_already_counted=True,
                    )
                    last_provider_error = exc
                failover_count += 1

            if (
                idx >= len(candidates)
                and not attempted_after_short_wait
                and saw_rate_limit
                and last_provider_error is None
            ):
                all_pool_slots = [*candidates, *[s for s, _ in cooling]]
                positive_waits = [
                    (s, self.telemetry.snapshot_slot(s.slot_id).cooldown_remaining_seconds)
                    for s in all_pool_slots
                ]
                positive_waits = [(s, w) for s, w in positive_waits if w > 0.0]
                if positive_waits:
                    soonest_slot, soonest_wait = min(positive_waits, key=lambda item: item[1])
                    if soonest_wait < SHORT_COOLDOWN_WAIT_CEILING_SECONDS:
                        attempted_after_short_wait = True
                        self._sleeper(soonest_wait)
                        candidates.append(soonest_slot)

        if saw_rate_limit and last_provider_error is None:
            min_retry = min(retry_delays) if retry_delays else DEFAULT_429_COOLDOWN_SECONDS
            raise LLMQuotaExhaustedError(
                "All eligible streaming LLM slots exhausted rate-limit quota.",
                retry_after_seconds=round(min_retry, 3),
            )
        if last_provider_error is not None:
            raise last_provider_error
        raise LLMQuotaExhaustedError(
            "All eligible streaming LLM slots are unavailable.",
            retry_after_seconds=DEFAULT_429_COOLDOWN_SECONDS,
        )

    def embed_texts(
        self,
        texts: list[str],
        task: str = "RETRIEVAL_DOCUMENT",
        byok: BYOKContext | None = None,
        cache_lookup: Callable[[list[str]], dict[str, list[float]]] | None = None,
        cache_store: Callable[[dict[str, list[float]], str], None] | None = None,
        *,
        stage: str | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []

        dim = self.settings.embedding_dimension
        if self.settings.embedding_provider == "local_hash":
            return [compute_local_hash_embedding(text, dim) for text in texts]

        provider_key = self.settings.embedding_provider
        model = {
            "gemini": self.settings.gemini_embedding_model,
            "voyage": self.settings.voyage_embedding_model,
            "jina": self.settings.jina_embedding_model,
            "cloudflare": self.settings.cloudflare_ai_embedding_model,
        }.get(provider_key, self.settings.gemini_embedding_model)

        ordered_hashes: list[str] = []
        unique_hash_to_text: dict[str, str] = {}
        for text in texts:
            text_hash = sha256_text(f"{model}:{dim}:{task}:{text}")
            ordered_hashes.append(text_hash)
            if text_hash not in unique_hash_to_text:
                unique_hash_to_text[text_hash] = text

        cached: dict[str, list[float]] = {}
        if cache_lookup is not None:
            looked_up = cache_lookup(list(unique_hash_to_text.keys()))
            if looked_up:
                cached = {
                    h: list(vec)
                    for h, vec in looked_up.items()
                    if h in unique_hash_to_text and vec
                }

        uncached_items = [
            (text_hash, text)
            for text_hash, text in unique_hash_to_text.items()
            if text_hash not in cached
        ]
        if not uncached_items:
            return [list(cached[h]) for h in ordered_hashes]

        batch_size = self.settings.embedding_batch_size
        newly_computed: dict[str, list[float]] = {}

        for start in range(0, len(uncached_items), batch_size):
            batch_pairs = uncached_items[start : start + batch_size]
            batch_hashes = [pair[0] for pair in batch_pairs]
            batch_texts = [pair[1] for pair in batch_pairs]

            batch_vectors = self._embed_single_batch(
                batch_texts,
                task=task,
                dimensions=dim,
                byok=byok,
                stage=stage,
            )
            for text_hash, vector in zip(batch_hashes, batch_vectors, strict=True):
                newly_computed[text_hash] = list(vector)

        if newly_computed and cache_store is not None:
            cache_store(newly_computed, model)

        resolved = {**cached, **newly_computed}
        return [list(resolved[h]) for h in ordered_hashes]

    def _embed_single_batch(
        self,
        batch_texts: list[str],
        *,
        task: str,
        dimensions: int,
        byok: BYOKContext | None,
        stage: str | None = None,
    ) -> list[list[float]]:
        candidates, cooling, total_eligible = self.select_candidates(
            role="embedding",
            byok=byok,
        )
        if total_eligible == 0:
            code = 401 if (byok and byok.strict_byok) else 503
            raise LLMProviderError(
                "No Gemini API keys configured for canonical 768-dim embeddings.",
                code=code,
            )

        if not candidates and cooling:
            shortest_slot, shortest_wait = min(cooling, key=lambda item: item[1])
            if shortest_wait < SHORT_COOLDOWN_WAIT_CEILING_SECONDS:
                self._sleeper(shortest_wait)
                candidates = [shortest_slot]
            else:
                raise LLMQuotaExhaustedError(
                    "All Gemini embedding keys are currently cooling down.",
                    retry_after_seconds=round(shortest_wait, 3),
                )

        last_provider_error: LLMProviderError | None = None
        saw_rate_limit = bool(cooling)
        retry_delays: list[float] = [rem for _, rem in cooling]
        attempted_after_short_wait = False

        idx = 0
        while idx < len(candidates):
            slot = candidates[idx]
            idx += 1

            snap = self.telemetry.snapshot_slot(slot.slot_id)
            if snap.cooldown_remaining_seconds > 0.0 and not attempted_after_short_wait:
                saw_rate_limit = True
                retry_delays.append(snap.cooldown_remaining_seconds)
                continue

            started_at = time.monotonic()
            self.telemetry.register_attempt(slot.slot_id)
            try:
                vectors = self._invoke_embedding_slot(
                    slot,
                    batch_texts,
                    task=task,
                    dimensions=dimensions,
                )
                if len(vectors) != len(batch_texts):
                    raise LLMProviderError(
                        "Gemini returned an incomplete embedding batch.",
                        code=502,
                    )
                for vector in vectors:
                    if len(vector) != dimensions:
                        raise LLMProviderError(
                            f"Expected {dimensions}-dim embedding vector, got {len(vector)}.",
                            code=502,
                        )
                latency_ms = (time.monotonic() - started_at) * 1000.0
                est_tokens = max(1, sum(len(t) for t in batch_texts) // 4)
                self.telemetry.record_success(
                    slot.slot_id,
                    est_tokens,
                    latency_ms,
                    attempt_already_counted=True,
                )
                return vectors
            except LLMQuotaExhaustedError as exc:
                latency_ms = (time.monotonic() - started_at) * 1000.0
                retry_sec = (
                    exc.retry_after_seconds
                    if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0
                    else DEFAULT_429_COOLDOWN_SECONDS
                )
                self.telemetry.mark_cooldown(slot.slot_id, retry_sec)
                self.telemetry.record_error(
                    slot.slot_id,
                    429,
                    latency_ms,
                    retry_after_seconds=retry_sec,
                    attempt_already_counted=True,
                )
                saw_rate_limit = True
                retry_delays.append(retry_sec)
            except LLMProviderError as exc:
                latency_ms = (time.monotonic() - started_at) * 1000.0
                if exc.code == 429:
                    retry_sec = (
                        exc.retry_after_seconds
                        if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0
                        else DEFAULT_429_COOLDOWN_SECONDS
                    )
                    self.telemetry.mark_cooldown(slot.slot_id, retry_sec)
                    self.telemetry.record_error(
                        slot.slot_id,
                        429,
                        latency_ms,
                        retry_after_seconds=retry_sec,
                        attempt_already_counted=True,
                    )
                    saw_rate_limit = True
                    retry_delays.append(retry_sec)
                else:
                    if exc.code in {401, 403}:
                        self.telemetry.mark_cooldown(
                            slot.slot_id, AUTH_ERROR_COOLDOWN_SECONDS
                        )
                    self.telemetry.record_error(
                        slot.slot_id,
                        exc.code,
                        latency_ms,
                        attempt_already_counted=True,
                    )
                    last_provider_error = exc

            if (
                idx >= len(candidates)
                and not attempted_after_short_wait
                and saw_rate_limit
                and last_provider_error is None
            ):
                all_pool_slots = [*candidates, *[s for s, _ in cooling]]
                positive_waits = [
                    (s, self.telemetry.snapshot_slot(s.slot_id).cooldown_remaining_seconds)
                    for s in all_pool_slots
                ]
                positive_waits = [(s, w) for s, w in positive_waits if w > 0.0]
                if positive_waits:
                    soonest_slot, soonest_wait = min(positive_waits, key=lambda item: item[1])
                    if soonest_wait < SHORT_COOLDOWN_WAIT_CEILING_SECONDS:
                        attempted_after_short_wait = True
                        self._sleeper(soonest_wait)
                        candidates.append(soonest_slot)

        if saw_rate_limit and last_provider_error is None:
            min_retry = min(retry_delays) if retry_delays else DEFAULT_429_COOLDOWN_SECONDS
            raise LLMQuotaExhaustedError(
                f"All Gemini embedding keys exhausted quota (stage={stage or task}).",
                retry_after_seconds=round(min_retry, 3),
            )
        if last_provider_error is not None:
            raise last_provider_error
        raise LLMQuotaExhaustedError(
            "All Gemini embedding keys are unavailable.",
            retry_after_seconds=DEFAULT_429_COOLDOWN_SECONDS,
        )

    def pool_health_snapshot(self) -> dict[str, Any]:
        """Return sanitized live pool telemetry with strictly zero raw secrets."""
        slot_entries: list[dict[str, Any]] = []
        healthy_count = 0
        warming_count = 0
        near_limit_count = 0
        cooldown_count = 0
        threshold = self.settings.llm_slot_headroom_threshold

        for slot in self._platform_slots:
            snap = self.telemetry.snapshot_slot(slot.slot_id)
            utilization = self.slot_utilization(slot, snap)

            status: SlotHealthStatus
            if snap.cooldown_remaining_seconds > 0.0:
                status = "cooldown"
                cooldown_count += 1
            elif utilization >= threshold:
                status = "near_limit"
                near_limit_count += 1
            elif utilization >= WARMING_UTILIZATION_RATIO:
                status = "warming"
                warming_count += 1
                healthy_count += 1
            else:
                status = "healthy"
                healthy_count += 1

            slot_entries.append(
                {
                    "slot_id": slot.slot_id,
                    "provider": slot.provider,
                    "model": slot.model,
                    "tier": slot.tier,
                    "masked_key": slot.masked_key,
                    "supports_vision": slot.supports_vision,
                    "supports_json": slot.supports_json,
                    "rpm_used": snap.rpm_used,
                    "rpm_limit": slot.rpm_limit,
                    "tpm_used": snap.tpm_used,
                    "tpm_limit": slot.tpm_limit,
                    "rpd_used": snap.rpd_used,
                    "rpd_limit": slot.rpd_limit,
                    "utilization_pct": round(utilization * 100.0, 2),
                    "status": status,
                    "cooldown_remaining_seconds": round(
                        snap.cooldown_remaining_seconds, 2
                    ),
                    "ewma_latency_ms": round(snap.ewma_latency_ms, 2),
                    "total_calls": snap.total_calls,
                    "total_429s": snap.total_429s,
                    "total_errors": snap.total_errors,
                }
            )

        active_providers = sorted({slot.provider for slot in self._platform_slots})
        healthy_providers = sorted(
            {
                entry["provider"]
                for entry in slot_entries
                if entry["status"] in {"healthy", "warming"}
            }
        )

        return {
            "total_slots": len(slot_entries),
            "total_healthy_slots": healthy_count,
            "healthy_slots": healthy_count,
            "warming_slots": warming_count,
            "near_limit_slots": near_limit_count,
            "cooldown_slots": cooldown_count,
            "active_providers": active_providers,
            "healthy_providers": healthy_providers,
            "headroom_threshold": threshold,
            "summary": {
                "total_slots": len(slot_entries),
                "total_healthy_slots": healthy_count,
                "warming_slots": warming_count,
                "near_limit_slots": near_limit_count,
                "cooldown_slots": cooldown_count,
                "total_calls": sum(item["total_calls"] for item in slot_entries),
                "total_429s": sum(item["total_429s"] for item in slot_entries),
                "total_errors": sum(item["total_errors"] for item in slot_entries),
            },
            "slots": slot_entries,
        }

    def verify_single_key(
        self,
        provider: str,
        api_key: str,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Lightweight single-key verification probe for the UI 'Test BYOK Key' button."""
        provider_norm = provider.strip().lower()
        cleaned_key = api_key.strip()
        masked = mask_api_key(cleaned_key) if cleaned_key else ""

        if provider_norm not in SUPPORTED_PROVIDERS:
            return {
                "valid": False,
                "provider": provider_norm,
                "model": model or "",
                "masked_key": masked,
                "latency_ms": 0.0,
                "status_code": 400,
                "error": f"Unsupported provider '{provider_norm}'.",
            }
        if not cleaned_key:
            return {
                "valid": False,
                "provider": provider_norm,
                "model": model or "",
                "masked_key": "",
                "latency_ms": 0.0,
                "status_code": 400,
                "error": "API key must not be empty.",
            }

        target_model = (
            model.strip()
            if model and model.strip()
            else self._default_model_for_tier(provider_norm, "fast")
        )
        probe_slot = LLMSlot(
            slot_id=make_slot_id(provider_norm, target_model, cleaned_key),
            provider=provider_norm,
            model=target_model,
            api_key=cleaned_key,
            base_url=self._default_base_url(provider_norm),
            tier="fast",
            rpm_limit=self.settings.llm_default_rpm_limit,
            tpm_limit=self.settings.llm_default_tpm_limit,
            rpd_limit=self.settings.llm_default_rpd_limit,
            supports_vision=False,
            supports_json=True,
            is_byok=True,
        )
        probe_request = GenerationRequest(
            prompt="Reply with OK.",
            role="triage",
            max_output_tokens=8,
            temperature=0.0,
        )

        started_at = time.monotonic()
        try:
            self._invoke_slot(probe_slot, probe_request)
            latency_ms = (time.monotonic() - started_at) * 1000.0
            return {
                "valid": True,
                "provider": provider_norm,
                "model": probe_slot.model,
                "slot_id": probe_slot.slot_id,
                "masked_key": probe_slot.masked_key,
                "latency_ms": round(latency_ms, 2),
                "status_code": 200,
                "error": None,
            }
        except (LLMQuotaExhaustedError, LLMProviderError) as exc:
            latency_ms = (time.monotonic() - started_at) * 1000.0
            safe_msg = _sanitize_secrets(str(exc), [cleaned_key])
            return {
                "valid": False,
                "provider": provider_norm,
                "model": probe_slot.model,
                "slot_id": probe_slot.slot_id,
                "masked_key": probe_slot.masked_key,
                "latency_ms": round(latency_ms, 2),
                "status_code": exc.code,
                "error": safe_msg,
            }

    # ------------------------------------------------------------------
    # Provider Adapters & Client Management
    # ------------------------------------------------------------------

    def _get_gemini_client(self, slot: LLMSlot) -> genai.Client:
        cache_key = f"gemini:{slot.base_url}:{sha256_text(slot.api_key)}"
        with self._client_lock:
            existing = self._gemini_clients.get(cache_key)
            if existing is not None:
                self._gemini_clients.move_to_end(cache_key)
                return existing

            http_kwargs: dict[str, Any] = {
                "api_version": "v1beta",
                "timeout": self.settings.gemini_timeout_ms,
                "retry_options": types.HttpRetryOptions(attempts=1),
            }
            if slot.base_url and slot.base_url != GEMINI_DEFAULT_BASE_URL:
                http_kwargs["base_url"] = slot.base_url
            if self._transport is not None:
                http_kwargs["httpx_client"] = httpx.Client(
                    transport=self._transport,
                    timeout=self.settings.gemini_timeout_ms / 1000.0,
                )

            client = genai.Client(
                api_key=slot.api_key,
                http_options=types.HttpOptions(**http_kwargs),
            )
            self._gemini_clients[cache_key] = client
            while len(self._gemini_clients) > MAX_CACHED_CLIENTS:
                self._gemini_clients.popitem(last=False)
            return client

    def _get_openai_client(self, slot: LLMSlot) -> openai.OpenAI:
        cache_key = f"{slot.provider}:{slot.base_url}:{sha256_text(slot.api_key)}"
        timeout_sec = self.settings.gemini_timeout_ms / 1000.0
        with self._client_lock:
            existing = self._openai_clients.get(cache_key)
            if existing is not None:
                self._openai_clients.move_to_end(cache_key)
                return existing

            kwargs: dict[str, Any] = {
                "api_key": slot.api_key,
                "base_url": slot.base_url,
                "max_retries": 0,
                "timeout": timeout_sec,
            }
            if self._transport is not None:
                kwargs["http_client"] = httpx.Client(
                    transport=self._transport,
                    timeout=timeout_sec,
                )
            client = openai.OpenAI(**kwargs)
            self._openai_clients[cache_key] = client
            while len(self._openai_clients) > MAX_CACHED_CLIENTS:
                self._openai_clients.popitem(last=False)
            return client

    def _normalize_provider_exception(
        self,
        exc: Exception,
        slot: LLMSlot,
    ) -> LLMQuotaExhaustedError | LLMProviderError:
        if isinstance(exc, (LLMQuotaExhaustedError, LLMProviderError)):
            sanitized = _sanitize_secrets(str(exc), [slot.api_key])
            if isinstance(exc, LLMQuotaExhaustedError):
                return LLMQuotaExhaustedError(
                    sanitized,
                    retry_after_seconds=exc.retry_after_seconds,
                )
            return LLMProviderError(
                sanitized,
                code=exc.code,
                retry_after_seconds=exc.retry_after_seconds,
            )

        if isinstance(exc, APIError):
            code = int(exc.code or 500)
            headers = exc.response.headers if exc.response is not None else None
            safe_msg = _sanitize_secrets(str(exc), [slot.api_key])
            if code == 429:
                retry_after = extract_retry_after_seconds(
                    headers=headers,
                    payload=exc.details,
                )
                return LLMQuotaExhaustedError(
                    safe_msg,
                    retry_after_seconds=retry_after,
                )
            return LLMProviderError(safe_msg, code=code)

        if isinstance(exc, openai.APIStatusError):
            code = int(exc.status_code or 500)
            headers = exc.response.headers if exc.response is not None else None
            safe_msg = _sanitize_secrets(str(exc), [slot.api_key])
            if code == 429:
                retry_after = extract_retry_after_seconds(
                    headers=headers,
                    payload=exc.body,
                )
                return LLMQuotaExhaustedError(
                    safe_msg,
                    retry_after_seconds=retry_after,
                )
            return LLMProviderError(safe_msg, code=code)

        if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException, TimeoutError)):
            return LLMProviderError(
                f"Provider '{slot.provider}' timed out.",
                code=504,
            )

        if isinstance(exc, (openai.APIConnectionError, httpx.RequestError)):
            return LLMProviderError(
                f"Provider '{slot.provider}' connection failed.",
                code=503,
            )

        safe_msg = _sanitize_secrets(str(exc), [slot.api_key])
        return LLMProviderError(
            f"Unexpected provider failure on '{slot.provider}': {safe_msg}",
            code=502,
        )

    @staticmethod
    def _coerce_raw_result(
        value: RawProviderResult | dict[str, Any] | str,
    ) -> RawProviderResult:
        if isinstance(value, RawProviderResult):
            return value
        if isinstance(value, str):
            return RawProviderResult(text=value)
        if isinstance(value, dict):
            return RawProviderResult(
                text=str(value.get("text", "")),
                input_tokens=int(value.get("input_tokens", 0)),
                output_tokens=int(value.get("output_tokens", 0)),
            )
        raise TypeError(f"Unsupported provider_invoker return type: {type(value)!r}")

    def _invoke_slot(
        self,
        slot: LLMSlot,
        request: GenerationRequest,
    ) -> RawProviderResult:
        try:
            if self._provider_invoker is not None:
                return self._coerce_raw_result(self._provider_invoker(slot, request))

            if slot.provider == "gemini":
                return self._invoke_gemini(slot, request)
            return self._invoke_openai_compatible(slot, request)
        except Exception as exc:
            raise self._normalize_provider_exception(exc, slot) from exc

    def _stream_slot(
        self,
        slot: LLMSlot,
        request: GenerationRequest,
    ) -> Iterator[str]:
        try:
            if self._stream_invoker is not None:
                return self._stream_invoker(slot, request)
            if self._provider_invoker is not None:
                result = self._coerce_raw_result(self._provider_invoker(slot, request))
                return iter([result.text] if result.text else [])

            if slot.provider == "gemini":
                return self._stream_gemini(slot, request)
            return self._stream_openai_compatible(slot, request)
        except Exception as exc:
            raise self._normalize_provider_exception(exc, slot) from exc

    def _invoke_embedding_slot(
        self,
        slot: LLMSlot,
        texts: list[str],
        *,
        task: str,
        dimensions: int,
    ) -> list[list[float]]:
        try:
            if self._embedding_invoker is not None:
                return self._embedding_invoker(slot, texts, task, dimensions)

            if slot.provider == "gemini":
                client = self._get_gemini_client(slot)
                response = client.models.embed_content(
                    model=slot.model,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task,
                        output_dimensionality=dimensions,
                    ),
                )
                embeddings = response.embeddings or []
                return [list(item.values or []) for item in embeddings]

            timeout_sec = self.settings.gemini_timeout_ms / 1000.0
            if slot.provider == "voyage":
                input_type = "query" if "QUERY" in task.upper() else "document"
                req_dim = 1024 if dimensions == 768 else dimensions
                payload: dict[str, Any] = {
                    "model": slot.model,
                    "input": texts,
                    "input_type": input_type,
                }
                if req_dim in {256, 512, 1024, 2048}:
                    payload["output_dimension"] = req_dim
                with httpx.Client(transport=self._transport, timeout=timeout_sec) as http_client:
                    resp = http_client.post(
                        f"{slot.base_url.rstrip('/')}/embeddings",
                        headers={
                            "Authorization": f"Bearer {slot.api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                if resp.status_code == 429:
                    raise LLMQuotaExhaustedError(
                        "Voyage embedding quota reached",
                        retry_after_seconds=extract_retry_after_seconds(
                            headers=resp.headers,
                            payload=resp.text,
                        ),
                    )
                if resp.status_code >= 400:
                    raise LLMProviderError(
                        f"Voyage embeddings returned HTTP {resp.status_code}",
                        code=resp.status_code,
                    )
                items = sorted(resp.json().get("data", []), key=lambda x: int(x.get("index", 0)))
                return [_fit_and_normalize_vector(item["embedding"], dimensions) for item in items]

            if slot.provider == "jina":
                jina_task = "retrieval.query" if "QUERY" in task.upper() else "retrieval.passage"
                payload = {
                    "model": slot.model,
                    "input": texts,
                    "dimensions": dimensions,
                    "task": jina_task,
                }
                with httpx.Client(transport=self._transport, timeout=timeout_sec) as http_client:
                    resp = http_client.post(
                        f"{slot.base_url.rstrip('/')}/embeddings",
                        headers={
                            "Authorization": f"Bearer {slot.api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                if resp.status_code == 429:
                    raise LLMQuotaExhaustedError(
                        "Jina embedding quota reached",
                        retry_after_seconds=extract_retry_after_seconds(
                            headers=resp.headers,
                            payload=resp.text,
                        ),
                    )
                if resp.status_code >= 400:
                    raise LLMProviderError(
                        f"Jina embeddings returned HTTP {resp.status_code}",
                        code=resp.status_code,
                    )
                items = sorted(resp.json().get("data", []), key=lambda x: int(x.get("index", 0)))
                return [_fit_and_normalize_vector(item["embedding"], dimensions) for item in items]

            if slot.provider == "cloudflare_ai":
                acct = self.settings.effective_cloudflare_account_id
                cf_url = (
                    f"https://api.cloudflare.com/client/v4/accounts/{acct}"
                    f"/ai/run/{slot.model}"
                )
                with httpx.Client(transport=self._transport, timeout=timeout_sec) as http_client:
                    resp = http_client.post(
                        cf_url,
                        headers={
                            "Authorization": f"Bearer {slot.api_key}",
                            "Content-Type": "application/json",
                        },
                        json={"text": texts},
                    )
                if resp.status_code == 429:
                    raise LLMQuotaExhaustedError(
                        "Cloudflare Workers AI embedding quota reached",
                        retry_after_seconds=extract_retry_after_seconds(
                            headers=resp.headers,
                            payload=resp.text,
                        ),
                    )
                if resp.status_code >= 400:
                    raise LLMProviderError(
                        f"Cloudflare Workers AI embeddings returned HTTP {resp.status_code}",
                        code=resp.status_code,
                    )
                raw_vectors = resp.json().get("result", {}).get("data", [])
                return [_fit_and_normalize_vector(vec, dimensions) for vec in raw_vectors]

            raise LLMProviderError(
                f"Unsupported embedding provider '{slot.provider}'",
                code=400,
            )
        except Exception as exc:
            raise self._normalize_provider_exception(exc, slot) from exc

    def _build_gemini_config_and_contents(
        self,
        request: GenerationRequest,
    ) -> tuple[Any, types.GenerateContentConfig]:
        contents: Any
        if request.images:
            parts: list[Any] = [request.prompt]
            for image_bytes, mime_type in request.images:
                parts.append(types.Part.from_bytes(data=image_bytes, mime_type=mime_type))
            contents = parts
        else:
            contents = request.prompt

        cfg_kwargs: dict[str, Any] = {}
        if request.system_instruction:
            cfg_kwargs["system_instruction"] = request.system_instruction
        if request.max_output_tokens is not None:
            cfg_kwargs["max_output_tokens"] = request.max_output_tokens
        if request.temperature is not None:
            cfg_kwargs["temperature"] = request.temperature
        if request.json_schema:
            cfg_kwargs["response_mime_type"] = "application/json"
            if isinstance(request.json_schema, type) and issubclass(
                request.json_schema, BaseModel
            ):
                cfg_kwargs["response_schema"] = request.json_schema

        return contents, types.GenerateContentConfig(**cfg_kwargs)

    def _invoke_gemini(
        self,
        slot: LLMSlot,
        request: GenerationRequest,
    ) -> RawProviderResult:
        client = self._get_gemini_client(slot)
        contents, config = self._build_gemini_config_and_contents(request)
        response = client.models.generate_content(
            model=slot.model,
            contents=contents,
            config=config,
        )
        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        return RawProviderResult(
            text=response.text or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def _stream_gemini(
        self,
        slot: LLMSlot,
        request: GenerationRequest,
    ) -> Iterator[str]:
        client = self._get_gemini_client(slot)
        contents, config = self._build_gemini_config_and_contents(request)
        response_stream = client.models.generate_content_stream(
            model=slot.model,
            contents=contents,
            config=config,
        )

        def _iter_chunks() -> Iterator[str]:
            for chunk in response_stream:
                if chunk.text:
                    yield chunk.text

        return _iter_chunks()

    @staticmethod
    def _build_openai_messages(request: GenerationRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        system_parts: list[str] = []
        if request.system_instruction:
            system_parts.append(request.system_instruction)
        if request.json_schema:
            if isinstance(request.json_schema, type) and issubclass(
                request.json_schema, BaseModel
            ):
                schema_json = json.dumps(request.json_schema.model_json_schema())
                system_parts.append(
                    "Respond strictly with a valid JSON object matching this JSON Schema: "
                    f"{schema_json}"
                )
            elif "json" not in request.prompt.lower() and not any(
                "json" in part.lower() for part in system_parts
            ):
                system_parts.append("Respond strictly with a valid JSON object.")

        if system_parts:
            messages.append({"role": "system", "content": "\n\n".join(system_parts)})

        if request.images:
            user_content: list[dict[str, Any]] = [
                {"type": "text", "text": request.prompt}
            ]
            for image_bytes, mime_type in request.images:
                encoded = base64.b64encode(image_bytes).decode("ascii")
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                    }
                )
            messages.append({"role": "user", "content": user_content})
        else:
            messages.append({"role": "user", "content": request.prompt})

        return messages

    def _invoke_openai_compatible(
        self,
        slot: LLMSlot,
        request: GenerationRequest,
    ) -> RawProviderResult:
        client = self._get_openai_client(slot)
        messages = self._build_openai_messages(request)
        kwargs: dict[str, Any] = {
            "model": slot.model,
            "messages": messages,
        }
        if request.max_output_tokens is not None:
            kwargs["max_tokens"] = request.max_output_tokens
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.json_schema:
            kwargs["response_format"] = {"type": "json_object"}

        completion = client.chat.completions.create(**kwargs)
        choice_text = ""
        if completion.choices:
            choice_text = completion.choices[0].message.content or ""
        usage = getattr(completion, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return RawProviderResult(
            text=choice_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def _stream_openai_compatible(
        self,
        slot: LLMSlot,
        request: GenerationRequest,
    ) -> Iterator[str]:
        client = self._get_openai_client(slot)
        messages = self._build_openai_messages(request)
        kwargs: dict[str, Any] = {
            "model": slot.model,
            "messages": messages,
            "stream": True,
        }
        if request.max_output_tokens is not None:
            kwargs["max_tokens"] = request.max_output_tokens
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature

        stream = client.chat.completions.create(**kwargs)

        def _iter_chunks() -> Iterator[str]:
            for event in stream:
                if not event.choices:
                    continue
                delta = event.choices[0].delta
                if delta and delta.content:
                    yield delta.content

        return _iter_chunks()
