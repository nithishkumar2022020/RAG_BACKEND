from __future__ import annotations

import base64
import logging
from typing import Any

import httpx

from app.core.config import Settings
from app.services.llm_orchestrator import BYOKContext

logger = logging.getLogger(__name__)


def extract_pdf_with_mistral_ocr(
    content: bytes,
    settings: Settings,
    *,
    byok: BYOKContext | None = None,
    max_pages: int | None = None,
    transport: httpx.BaseTransport | None = None,
) -> list[tuple[int, str]] | None:
    """High-precision LaTeX formula, multi-row table & 2-column scientific OCR via Mistral OCR.

    Uses Mistral's `mistral-ocr-latest` endpoint (available on La Plateforme free experiment tier
    or user BYOK `mistral` key). Returns `[(page_num, markdown_text), ...]` or `None` if no
    Mistral key is configured or the upstream service is temporarily unavailable, allowing
    callers to fall back seamlessly to local `pypdf` 2-column layout extraction.
    """
    keys: list[str] = []
    if byok and byok.keys.get("mistral"):
        keys.extend(k.strip() for k in byok.keys["mistral"] if k.strip())
    if not (byok and byok.strict_byok):
        keys.extend(k.strip() for k in settings.mistral_api_keys if k.strip())

    if not keys:
        return None

    encoded_pdf = base64.b64encode(content).decode("ascii")
    payload: dict[str, Any] = {
        "model": settings.mistral_ocr_model,
        "document": {
            "type": "document_url",
            "document_url": f"data:application/pdf;base64,{encoded_pdf}",
        },
    }
    if max_pages is not None and max_pages > 0:
        payload["pages"] = list(range(max_pages))

    url = f"{settings.mistral_base_url.rstrip('/')}/ocr"
    timeout_sec = min(120.0, settings.gemini_timeout_ms / 1000.0)

    for api_key in keys:
        try:
            with httpx.Client(transport=transport, timeout=timeout_sec) as client:
                resp = client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            if resp.status_code >= 400:
                logger.warning(
                    "Mistral OCR returned HTTP %s; trying next key or local 2-column parser",
                    resp.status_code,
                )
                continue
            body = resp.json()
            raw_pages = body.get("pages", [])
            if not isinstance(raw_pages, list) or not raw_pages:
                continue
            extracted: list[tuple[int, str]] = []
            for idx, page_obj in enumerate(raw_pages, start=1):
                if not isinstance(page_obj, dict):
                    continue
                page_num = int(page_obj.get("index", idx - 1)) + 1
                md_text = str(page_obj.get("markdown", "") or "").strip()
                extracted.append((page_num, md_text))
            if extracted:
                return extracted
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            logger.warning("Mistral OCR request failed; falling back to local 2-column parser")
            continue

    return None
