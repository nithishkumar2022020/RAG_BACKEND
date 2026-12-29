from __future__ import annotations

import argparse
import logging
import signal
import socket
import threading
from os import getpid
from time import monotonic
from typing import Any, Self
from uuid import UUID, uuid4

from cryptography.exceptions import InvalidTag
from google.genai.errors import APIError, ClientError

from app.core.azure_monitor import configure_azure_monitor
from app.core.config import Settings, get_settings
from app.core.telemetry import emit_research_metric
from app.research.fetcher import SafePageFetcher
from app.research.runner import ResearchExecutionError, ResearchRunExecutor
from app.research.store import ResearchRepository
from app.services.llm_orchestrator import (
    BYOKContext,
    LLMOrchestrator,
    LLMProviderError,
    LLMQuotaExhaustedError,
)
from app.services.pdf_ingestion import validate_pdf_upload
from app.services.rag import RagService, parse_encrypted_byok_payload
from app.stores.document_storage import create_document_storage

logger = logging.getLogger(__name__)
LEASE_SECONDS = 120
POLL_INTERVAL_SECONDS = 2


class ResearchJobCancelled(Exception):
    pass


class _LeaseHeartbeat:
    def __init__(self, repository: ResearchRepository, job_id: UUID, worker_id: str) -> None:
        self.repository = repository
        self.job_id = job_id
        self.worker_id = worker_id
        self.stop_event = threading.Event()
        self.failure: Exception | None = None
        self.thread = threading.Thread(
            target=self._renew_until_stopped,
            name=f"research-lease-{str(job_id)[:8]}",
            daemon=True,
        )

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5)

    def check(self) -> None:
        if self.failure is not None:
            raise ResearchExecutionError("lease_renewal_failed", retryable=True) from self.failure
        if self.repository.is_cancel_requested(self.job_id, self.worker_id):
            self.repository.finish_job(self.job_id, self.worker_id)
            raise ResearchJobCancelled

    def _renew_until_stopped(self) -> None:
        interval = LEASE_SECONDS / 3
        while not self.stop_event.wait(interval):
            try:
                self.repository.renew_job_lease(
                    self.job_id,
                    self.worker_id,
                    lease_seconds=LEASE_SECONDS,
                )
            except Exception as error:
                self.failure = error
                logger.exception("Research worker lost lease renewal for job %s", self.job_id)
                self.stop_event.set()


class ResearchWorker:
    def __init__(
        self,
        settings: Settings,
        repository: ResearchRepository | None = None,
        orchestrator: LLMOrchestrator | None = None,
        worker_id: str | None = None,
    ) -> None:
        if not (settings.has_any_platform_llm_key or settings.allow_visitor_byok):
            raise ValueError(
                "Configure at least one platform LLM key or enable allow_visitor_byok for the worker"
            )
        self.settings = settings
        self.repository = repository or ResearchRepository(settings.research_database_url)
        self.orchestrator = orchestrator or LLMOrchestrator(settings)
        self.worker_id = worker_id or (
            f"{socket.gethostname()}:{getpid()}:{uuid4().hex[:12]}"
        )
        self.rag = RagService(settings, self.repository, orchestrator=self.orchestrator)
        self.executor = ResearchRunExecutor(
            settings,
            self.repository,
            SafePageFetcher(
                timeout_seconds=settings.research_fetch_timeout_seconds,
                max_duration_seconds=settings.research_fetch_max_duration_seconds,
                max_bytes=settings.research_fetch_max_bytes,
                max_redirects=settings.research_fetch_max_redirects,
                max_concurrency=settings.research_fetch_concurrency,
                host_delay_seconds=settings.research_fetch_host_delay_seconds,
            ),
            self.rag,
            orchestrator=self.orchestrator,
        )

    def run_once(self) -> bool:
        claim_pdf_fn = getattr(self.repository, "claim_next_pdf_job", None)
        if callable(claim_pdf_fn):
            pdf_job = claim_pdf_fn(self.worker_id, lease_seconds=LEASE_SECONDS)
            if pdf_job is not None:
                self._execute_pdf_job(pdf_job)
                return True

        job = self.repository.claim_next_job(
            self.worker_id,
            lease_seconds=LEASE_SECONDS,
        )
        if job is None:
            return False

        started_at = monotonic()
        logger.info(
            "Research run started: run_id=%s attempt=%s",
            job.run_id,
            job.attempt,
        )
        outcome = "completed"
        try:
            with _LeaseHeartbeat(self.repository, job.job_id, self.worker_id) as lease:
                self.executor.execute(job, lease.check)
        except ResearchJobCancelled:
            outcome = "cancelled"
            logger.info("Research run cancelled: run_id=%s", job.run_id)
        except ResearchExecutionError as error:
            outcome = "failed"
            if error.retryable:
                emit_research_metric("RetryableFailures", 1, "Count", "worker")
            logger.warning(
                "Research run failed: run_id=%s error_code=%s retryable=%s",
                job.run_id,
                error.code,
                error.retryable,
            )
            self._finish_failed(job.job_id, error.code, error.retryable)
        except LLMQuotaExhaustedError:
            outcome = "failed"
            emit_research_metric("RetryableFailures", 1, "Count", "worker")
            logger.warning("Research run exhausted LLM quota: run_id=%s", job.run_id)
            self._finish_failed(job.job_id, "llm_quota_exhausted", retryable=True)
        except (LLMProviderError, ClientError, APIError) as error:
            outcome = "failed"
            code = getattr(error, "code", 500)
            retryable = code == 429 or (isinstance(code, int) and 500 <= code < 600)
            logger.exception("Research model request failed: run_id=%s", job.run_id)
            if retryable:
                emit_research_metric("RetryableFailures", 1, "Count", "worker")
            self._finish_failed(job.job_id, "model_provider_error", retryable)
        except Exception:
            outcome = "failed"
            logger.exception("Unexpected research worker error: run_id=%s", job.run_id)
            self._finish_failed(job.job_id, "worker_internal_error", retryable=False)
        finally:
            duration_seconds = monotonic() - started_at
            logger.info(
                "Research run processing ended: run_id=%s duration_seconds=%.3f",
                job.run_id,
                duration_seconds,
            )
            emit_research_metric(
                "RunDuration",
                duration_seconds * 1000,
                "Milliseconds",
                "worker",
            )
            emit_research_metric(
                {
                    "completed": "RunCompleted",
                    "cancelled": "RunCancelled",
                    "failed": "RunFailed",
                }[outcome],
                1,
                "Count",
                "worker",
            )
        return True

    def drain_until_empty(self, max_jobs: int = 100) -> int:
        count = 0
        while count < max_jobs and self.run_once():
            count += 1
        return count

    def _resolve_pdf_job_byok(self, pdf_job: Any) -> BYOKContext | None:
        header_byok: BYOKContext | None = None
        encrypted_value = (
            pdf_job.get("encrypted_byok")
            if isinstance(pdf_job, dict)
            else getattr(pdf_job, "encrypted_byok", None)
        )
        job_id = (
            pdf_job.get("job_id")
            if isinstance(pdf_job, dict)
            else getattr(pdf_job, "job_id", "")
        )
        owner_sub = (
            pdf_job.get("owner_sub")
            if isinstance(pdf_job, dict)
            else getattr(pdf_job, "owner_sub", "local-development")
        ) or "local-development"

        if isinstance(encrypted_value, BYOKContext):
            header_byok = encrypted_value
        elif isinstance(encrypted_value, str) and encrypted_value.strip():
            for aad_candidate in (str(job_id), str(owner_sub), ""):
                try:
                    parsed = parse_encrypted_byok_payload(
                        encrypted_value,
                        self.settings.byok_master_key,
                        aad=aad_candidate,
                    )
                    if isinstance(parsed, BYOKContext):
                        header_byok = parsed
                        break
                except (ValueError, InvalidTag):
                    logger.debug(
                        "BYOK decryption probe did not match AAD candidate for PDF job %s",
                        job_id,
                    )

        resolve_fn = getattr(self.repository, "resolve_byok_context", None)
        if callable(resolve_fn):
            return resolve_fn(
                str(owner_sub),
                self.settings.byok_master_key,
                header_byok=header_byok,
            )
        return header_byok

    def _execute_pdf_job(self, pdf_job: Any) -> None:
        def _field(name: str, default: Any = None) -> Any:
            if isinstance(pdf_job, dict):
                return pdf_job.get(name, default)
            return getattr(pdf_job, name, default)

        job_id = _field("job_id")
        source_id = _field("source_id") or _field("document_id")
        workspace_id = _field("workspace_id")
        if workspace_id is not None and not isinstance(workspace_id, UUID):
            workspace_id = UUID(str(workspace_id))
        owner_sub = str(_field("owner_sub") or _field("owner_id") or "local-development")
        raw_filename = str(_field("filename") or _field("title") or f"{source_id}.pdf")
        filename = (
            raw_filename
            if raw_filename.lower().endswith(".pdf")
            else f"{raw_filename}.pdf"
        )
        semantic_chunking = _field("semantic_chunking", None)
        analyze_visuals = bool(_field("analyze_visuals", False))

        started_at = monotonic()
        logger.info(
            "PDF ingestion job started: job_id=%s source_id=%s",
            job_id,
            source_id,
        )
        try:
            byok = self._resolve_pdf_job_byok(pdf_job)
            storage = create_document_storage(self.settings)
            try:
                content = storage.load(str(source_id))
            finally:
                storage.close()

            pages = validate_pdf_upload(
                filename,
                content,
                self.settings.max_upload_bytes,
                max_pages=self.settings.max_pdf_pages,
                max_extracted_characters=self.settings.max_extracted_characters,
            )

            if analyze_visuals:
                visual_descriptions = dict(
                    self.rag.analyze_pdf_visuals(
                        content,
                        extracted_pages=pages,
                        byok=byok,
                        smart_filter=True,
                    )
                )
                pages = [
                    (
                        page_number,
                        "\n\n".join(
                            part
                            for part in (
                                text,
                                f"[Visual analysis]\n{visual_descriptions[page_number]}"
                                if page_number in visual_descriptions
                                else "",
                            )
                            if part
                        ),
                    )
                    for page_number, text in pages
                ]
                if (
                    sum(len(text) for _, text in pages)
                    > self.settings.max_extracted_characters
                ):
                    raise ValueError(
                        "PDF exceeds the "
                        f"{self.settings.max_extracted_characters}-character combined text "
                        "and visual-analysis limit"
                    )

            if not any(text.strip() for _, text in pages):
                raise ValueError("PDF contains no extractable text or visual content")

            chunk_count = self.rag.ingest(
                str(source_id),
                raw_filename,
                pages,
                semantic_chunking=semantic_chunking,
                owner_id=owner_sub,
                workspace_id=workspace_id,
                byok=byok,
            )
            self._complete_pdf_job(job_id, chunk_count=chunk_count)
        except ValueError as error:
            logger.info("PDF ingestion validation failed for job %s: %s", job_id, error)
            self._complete_pdf_job(job_id, error_detail=str(error), retryable=False)
        except LLMQuotaExhaustedError:
            logger.warning("PDF ingestion LLM quota exhausted for job %s", job_id)
            self._complete_pdf_job(
                job_id,
                error_detail="LLM API quota exhausted during PDF ingestion; wait and retry.",
                retryable=True,
            )
        except (LLMProviderError, ClientError, APIError) as error:
            code = getattr(error, "code", 500)
            retryable = code == 429 or (isinstance(code, int) and 500 <= code < 600)
            logger.exception("PDF ingestion model provider error for job %s", job_id)
            detail = (
                "LLM API quota exhausted during PDF ingestion; wait and retry."
                if code == 429
                else "Document ingestion failed due to a model provider error."
            )
            self._complete_pdf_job(job_id, error_detail=detail, retryable=retryable)
        except Exception:
            logger.exception("Unexpected PDF ingestion failure for job %s", job_id)
            self._complete_pdf_job(
                job_id,
                error_detail="Document ingestion failed unexpectedly.",
                retryable=False,
            )
        finally:
            logger.info(
                "PDF ingestion job ended: job_id=%s duration_seconds=%.3f",
                job_id,
                monotonic() - started_at,
            )

    def _complete_pdf_job(
        self,
        job_id: Any,
        *,
        chunk_count: int = 0,
        error_detail: str | None = None,
        retryable: bool = False,
    ) -> None:
        complete_fn = getattr(self.repository, "complete_pdf_job", None)
        if not callable(complete_fn):
            return
        job_key: Any = str(job_id)
        try:
            complete_fn(
                job_key,
                self.worker_id,
                chunks=chunk_count if error_detail is None else None,
                error_detail=error_detail,
                retryable=retryable,
            )
        except TypeError:
            job_uuid = job_id if isinstance(job_id, UUID) else UUID(str(job_id))
            try:
                complete_fn(
                    job_uuid,
                    self.worker_id,
                    chunk_count=chunk_count,
                    error_detail=error_detail,
                    retryable=retryable,
                )
            except TypeError:
                if error_detail is None:
                    complete_fn(job_key, self.worker_id, chunks=chunk_count)
                else:
                    complete_fn(
                        job_key,
                        self.worker_id,
                        error_detail=error_detail,
                    )

    def _finish_failed(self, job_id: UUID, error_code: str, retryable: bool) -> None:
        try:
            self.repository.finish_job(
                job_id,
                self.worker_id,
                error_code=error_code,
                retryable=retryable,
            )
        except ValueError:
            logger.exception("Could not record research job failure for job %s", job_id)

    def run_forever(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            try:
                claimed = self.run_once()
            except Exception:
                logger.exception("Research worker poll failed")
                claimed = False
            if not claimed:
                stop_event.wait(POLL_INTERVAL_SECONDS)

    def close(self) -> None:
        self.repository.close()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SYNQRA Scholar dual-queue background worker."
    )
    parser.add_argument(
        "--drain-and-exit",
        action="store_true",
        help="Drain all queued PDF and research jobs, then exit 0 for scale-to-zero.",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=100,
        help="Maximum jobs to drain before exiting when --drain-and-exit is set.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = _build_arg_parser().parse_args(argv)
    settings = get_settings()
    configure_azure_monitor(settings)
    worker = ResearchWorker(settings)
    try:
        if args.drain_and_exit:
            drained = worker.drain_until_empty(max_jobs=max(1, args.max_jobs))
            logger.info("Worker drained %s job(s) and is exiting cleanly.", drained)
            return 0

        stop_event = threading.Event()
        signal.signal(signal.SIGTERM, lambda _signal, _frame: stop_event.set())
        signal.signal(signal.SIGINT, lambda _signal, _frame: stop_event.set())
        worker.run_forever(stop_event)
        return 0
    finally:
        worker.close()


if __name__ == "__main__":
    raise SystemExit(main())
