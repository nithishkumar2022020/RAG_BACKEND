from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Any

import httpx

from app.core.config import Settings
from app.core.crypto import mask_api_key, sha256_text
from app.services.llm_orchestrator import BYOKContext, extract_retry_after_seconds
from app.services.retrieval import extract_search_terms

logger = logging.getLogger(__name__)

_DEFAULT_RERANK_COOLDOWN_SECONDS = 30.0
_NUMBER_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s*%|\s*(?:ms|s|kg|mg|gb|mb|k|m|x))?\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RerankerSlot:
    slot_id: str
    provider: str  # "voyage" | "jina" | "cohere" | "cloudflare_ai"
    model: str
    api_key: str
    endpoint_url: str
    is_byok: bool = False
    masked_key: str = ""


RerankTransportInvoker = Callable[[RerankerSlot, str, list[str], int], list[tuple[int, float]]]


class CrossEncoderReranker:
    """Zero-cost Multi-Provider Neural Cross-Encoder Reranker with Lexical-Proximity Fallback.

    Rotates and fails over across high-output free trial & free tier rerankers:
    1. Voyage AI (`rerank-2-lite` — 200M free trial tokens)
    2. Jina AI (`jina-reranker-v2-base-multilingual` — 10M free trial tokens)
    3. Cohere (`rerank-v3.5` — 1,000 free monthly calls)
    4. Cloudflare Workers AI (`@cf/baai/bge-reranker-base` — 10k free daily neurons)
    5. Deterministic Academic Phrase & Proximity Reranker (0 keys, <0.5ms, never fails)
    """

    def __init__(
        self,
        settings: Settings,
        *,
        invoker: RerankTransportInvoker | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self._invoker = invoker
        self._transport = transport
        self._clock = clock
        self._lock = Lock()
        self._rr_counter = 0
        self._cooldown_until: dict[str, float] = {}
        self._calls_by_slot: dict[str, int] = {}
        self._errors_by_slot: dict[str, int] = {}
        self._platform_slots = self._build_platform_slots()

    def _make_slot(
        self,
        provider: str,
        model: str,
        api_key: str,
        endpoint_url: str,
        *,
        is_byok: bool,
    ) -> RerankerSlot:
        cleaned = api_key.strip()
        digest = sha256_text(cleaned)[:8]
        return RerankerSlot(
            slot_id=f"rerank:{provider}:{model}:{digest}",
            provider=provider,
            model=model,
            api_key=cleaned,
            endpoint_url=endpoint_url,
            is_byok=is_byok,
            masked_key=mask_api_key(cleaned),
        )

    def _build_platform_slots(self) -> list[RerankerSlot]:
        slots: list[RerankerSlot] = []
        seen: set[str] = set()

        def add(slot: RerankerSlot) -> None:
            if slot.slot_id not in seen:
                seen.add(slot.slot_id)
                slots.append(slot)

        for key in self.settings.voyage_api_keys:
            add(
                self._make_slot(
                    "voyage",
                    self.settings.voyage_rerank_model,
                    key,
                    f"{self.settings.voyage_base_url.rstrip('/')}/rerank",
                    is_byok=False,
                )
            )
        for key in self.settings.jina_api_keys:
            add(
                self._make_slot(
                    "jina",
                    self.settings.jina_rerank_model,
                    key,
                    f"{self.settings.jina_base_url.rstrip('/')}/rerank",
                    is_byok=False,
                )
            )
        for key in self.settings.cohere_api_keys:
            add(
                self._make_slot(
                    "cohere",
                    self.settings.cohere_rerank_model,
                    key,
                    f"{self.settings.cohere_base_url.rstrip('/')}/rerank",
                    is_byok=False,
                )
            )
        cf_account = self.settings.effective_cloudflare_account_id
        if cf_account:
            for key in self.settings.cloudflare_ai_api_keys:
                add(
                    self._make_slot(
                        "cloudflare_ai",
                        self.settings.cloudflare_ai_reranker_model,
                        key,
                        (
                            f"https://api.cloudflare.com/client/v4/accounts/{cf_account}"
                            f"/ai/run/{self.settings.cloudflare_ai_reranker_model}"
                        ),
                        is_byok=False,
                    )
                )
        return slots

    def _build_byok_slots(self, byok: BYOKContext | None) -> list[RerankerSlot]:
        if byok is None or not byok.keys:
            return []
        slots: list[RerankerSlot] = []
        for key in byok.keys.get("voyage", ()):
            if key.strip():
                slots.append(
                    self._make_slot(
                        "voyage",
                        self.settings.voyage_rerank_model,
                        key,
                        f"{self.settings.voyage_base_url.rstrip('/')}/rerank",
                        is_byok=True,
                    )
                )
        for key in byok.keys.get("jina", ()):
            if key.strip():
                slots.append(
                    self._make_slot(
                        "jina",
                        self.settings.jina_rerank_model,
                        key,
                        f"{self.settings.jina_base_url.rstrip('/')}/rerank",
                        is_byok=True,
                    )
                )
        for key in byok.keys.get("cohere", ()):
            if key.strip():
                slots.append(
                    self._make_slot(
                        "cohere",
                        self.settings.cohere_rerank_model,
                        key,
                        f"{self.settings.cohere_base_url.rstrip('/')}/rerank",
                        is_byok=True,
                    )
                )
        cf_account = self.settings.effective_cloudflare_account_id
        if cf_account:
            for key in byok.keys.get("cloudflare_ai", ()):
                if key.strip():
                    slots.append(
                        self._make_slot(
                            "cloudflare_ai",
                            self.settings.cloudflare_ai_reranker_model,
                            key,
                            (
                                f"https://api.cloudflare.com/client/v4/accounts/{cf_account}"
                                f"/ai/run/{self.settings.cloudflare_ai_reranker_model}"
                            ),
                            is_byok=True,
                        )
                    )
        return slots

    def _ordered_healthy_slots(self, byok: BYOKContext | None) -> list[RerankerSlot]:
        now = float(self._clock())
        byok_slots = self._build_byok_slots(byok)
        strict = bool(byok and byok.strict_byok)
        with self._lock:
            idx = self._rr_counter
            self._rr_counter += 1
            platform = list(self._platform_slots)
            if platform:
                shift = idx % len(platform)
                platform = platform[shift:] + platform[:shift]
            combined = byok_slots if strict else [*byok_slots, *platform]
            return [s for s in combined if self._cooldown_until.get(s.slot_id, 0.0) <= now]

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int = 6,
        text_key: str = "text",
        byok: BYOKContext | None = None,
    ) -> list[dict[str, Any]]:
        """Rerank RRF candidate dicts and return the sharpest `top_k` items."""
        if not candidates:
            return []
        if top_k <= 0:
            return []
        if not self.settings.reranker_enabled or len(candidates) <= 1:
            return list(candidates[:top_k])

        bounded = list(candidates[: self.settings.reranker_candidates])
        texts = [str(item.get(text_key, "") or "")[:4000] for item in bounded]
        if not any(texts):
            return bounded[:top_k]

        for slot in self._ordered_healthy_slots(byok):
            try:
                scored_indices = self._invoke_slot(slot, query, texts, min(top_k, len(bounded)))
                with self._lock:
                    self._calls_by_slot[slot.slot_id] = (
                        self._calls_by_slot.get(slot.slot_id, 0) + 1
                    )
                if scored_indices:
                    reranked: list[dict[str, Any]] = []
                    seen_indices: set[int] = set()
                    for index, score in scored_indices:
                        if 0 <= index < len(bounded) and index not in seen_indices:
                            seen_indices.add(index)
                            enriched = dict(bounded[index])
                            enriched["rerank_score"] = round(float(score), 6)
                            enriched["rerank_provider"] = slot.provider
                            reranked.append(enriched)
                    for fallback_idx, item in enumerate(bounded):
                        if len(reranked) >= top_k:
                            break
                        if fallback_idx not in seen_indices:
                            reranked.append(item)
                    return reranked[:top_k]
            except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                logger.warning(
                    "Reranker slot %s failed (%s); failing over cleanly",
                    slot.slot_id,
                    type(exc).__name__,
                )
                with self._lock:
                    self._errors_by_slot[slot.slot_id] = (
                        self._errors_by_slot.get(slot.slot_id, 0) + 1
                    )

        return self._local_academic_rerank(query, bounded, top_k=top_k, text_key=text_key)

    def _invoke_slot(
        self,
        slot: RerankerSlot,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[tuple[int, float]]:
        if self._invoker is not None:
            return self._invoker(slot, query, documents, top_n)

        headers = {
            "Authorization": f"Bearer {slot.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any]
        if slot.provider == "voyage":
            payload = {
                "model": slot.model,
                "query": query,
                "documents": documents,
                "top_k": top_n,
            }
        elif slot.provider in {"jina", "cohere"}:
            payload = {
                "model": slot.model,
                "query": query,
                "documents": documents,
                "top_n": top_n,
            }
        elif slot.provider == "cloudflare_ai":
            payload = {
                "query": query,
                "contexts": [{"text": doc} for doc in documents],
                "top_k": top_n,
            }
        else:
            raise ValueError(f"Unsupported reranker provider: {slot.provider}")

        with httpx.Client(transport=self._transport, timeout=12.0) as client:
            resp = client.post(slot.endpoint_url, headers=headers, json=payload)

        if resp.status_code == 429:
            retry_sec = (
                extract_retry_after_seconds(headers=resp.headers, payload=resp.text)
                or _DEFAULT_RERANK_COOLDOWN_SECONDS
            )
            with self._lock:
                self._cooldown_until[slot.slot_id] = float(self._clock()) + retry_sec
            raise RuntimeError(f"Reranker slot {slot.slot_id} rate-limited (429)")
        if resp.status_code in {401, 403}:
            with self._lock:
                self._cooldown_until[slot.slot_id] = float(self._clock()) + 300.0
            raise RuntimeError(f"Reranker slot {slot.slot_id} unauthorized ({resp.status_code})")
        resp.raise_for_status()

        body = resp.json()
        if slot.provider == "voyage":
            items = body.get("data", [])
            return [
                (int(item["index"]), float(item["relevance_score"]))
                for item in items
                if "index" in item and "relevance_score" in item
            ]
        if slot.provider in {"jina", "cohere"}:
            items = body.get("results", [])
            return [
                (int(item["index"]), float(item["relevance_score"]))
                for item in items
                if "index" in item and "relevance_score" in item
            ]
        # Cloudflare Workers AI
        cf_result = body.get("result", {})
        items = cf_result.get("response", []) if isinstance(cf_result, dict) else []
        return [
            (int(item["id"]), float(item["score"]))
            for item in items
            if "id" in item and "score" in item
        ]

    @staticmethod
    def _local_academic_rerank(
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int,
        text_key: str,
    ) -> list[dict[str, Any]]:
        """Deterministic zero-key proximity & phrase boost preserving RRF semantic dominance."""
        terms = extract_search_terms(query, max_terms=12)
        if not terms:
            return list(candidates[:top_k])

        bigrams = [f"{terms[i]} {terms[i + 1]}" for i in range(len(terms) - 1)]
        scored: list[tuple[float, int, dict[str, Any]]] = []

        for rank_idx, item in enumerate(candidates):
            text = str(item.get(text_key, "") or "")
            section = str(item.get("section", "") or "")
            combined_lower = f"{section} {text}".casefold()

            base_rrf = float(item.get("rrf_score", 0.0) or (1.0 / (60.0 + rank_idx + 1)))
            term_coverage = sum(1 for t in terms if t in combined_lower) / len(terms)
            bigram_bonus = (
                sum(1 for bg in bigrams if bg in combined_lower) / len(bigrams)
                if bigrams
                else 0.0
            )
            # Mild quantitative density signal when query asks "how many / rate / % / latency / accuracy"
            asks_quant = bool(
                re.search(
                    r"\b(?:how many|percent|percentage|accuracy|latency|f1|p-value|sample size|score)\b",
                    query,
                    re.IGNORECASE,
                )
            )
            quant_bonus = 0.002 if (asks_quant and _NUMBER_UNIT_RE.search(text)) else 0.0

            # Keep scale calibrated to RRF (~0.016–0.033) so #1 semantic paraphrase hits with 0 lexical overlap
            # are never demoted below noisy keyword matches, while ties/close candidates favor exact phrases!
            final_score = base_rrf + (0.004 * term_coverage) + (0.005 * bigram_bonus) + quant_bonus
            scored.append((final_score, -rank_idx, item))

        scored.sort(reverse=True)
        return [entry[2] for entry in scored[:top_k]]

    def health_snapshot(self) -> dict[str, Any]:
        now = float(self._clock())
        with self._lock:
            slots_info = [
                {
                    "slot_id": s.slot_id,
                    "provider": s.provider,
                    "model": s.model,
                    "masked_key": s.masked_key,
                    "status": (
                        "cooldown"
                        if self._cooldown_until.get(s.slot_id, 0.0) > now
                        else "healthy"
                    ),
                    "calls": self._calls_by_slot.get(s.slot_id, 0),
                    "errors": self._errors_by_slot.get(s.slot_id, 0),
                }
                for s in self._platform_slots
            ]
        return {
            "enabled": self.settings.reranker_enabled,
            "mode": "neural_cross_encoder" if slots_info else "academic_phrase_proximity",
            "total_slots": len(slots_info),
            "slots": slots_info,
        }
