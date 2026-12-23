import logging
import signal
import socket
import threading
from os import getpid
from time import monotonic
from typing import Self
from uuid import uuid4

from google.genai.errors import ClientError

from app.core.azure_monitor import configure_azure_monitor
from app.core.config import Settings, get_settings
from app.core.telemetry import emit_research_metric
from app.research.fetcher import SafePageFetcher
from app.research.runner import ResearchExecutionError, ResearchRunExecutor
from app.research.store import ResearchRepository
from app.services.azure_openai import ModelProviderError
from app.services.rag import RagService
from app.stores.vector_store_factory import (
    create_document_vector_store,
    create_research_vector_store,
)

logger = logging.getLogger(__name__)
LEASE_SECONDS = 120
POLL_INTERVAL_SECONDS = 2


class ResearchJobCancelled(Exception):
    pass


class _LeaseHeartbeat:
    def __init__(self, repository: ResearchRepository, job_id, worker_id: str) -> None:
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

    def __exit__(self, *_exc_info) -> None:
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
        worker_id: str | None = None,
    ) -> None:
        if settings.model_provider == "azure_openai":
            if not (
                settings.azure_openai_endpoint
                and settings.azure_openai_generation_deployment
                and settings.azure_openai_embedding_deployment
                and (
                    settings.azure_openai_api_key
                    or settings.azure_openai_use_managed_identity
                )
            ):
                raise ValueError("Azure OpenAI configuration is required for the research worker")
        elif not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required for the research worker")
        self.settings = settings
        self.repository = repository or ResearchRepository(settings.research_database_url)
        self.worker_id = worker_id or (
            f"{socket.gethostname()}:{getpid()}:{uuid4().hex[:12]}"
        )
        self.rag = RagService(settings, create_document_vector_store(settings))
        self.vector_store = create_research_vector_store(settings)
        self.executor = ResearchRunExecutor(
            settings,
            self.repository,
            self.vector_store,
            SafePageFetcher(
                timeout_seconds=settings.research_fetch_timeout_seconds,
                max_duration_seconds=settings.research_fetch_max_duration_seconds,
                max_bytes=settings.research_fetch_max_bytes,
                max_redirects=settings.research_fetch_max_redirects,
                max_concurrency=settings.research_fetch_concurrency,
                host_delay_seconds=settings.research_fetch_host_delay_seconds,
            ),
            self.rag,
        )

    def run_once(self) -> bool:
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
        except (ClientError, ModelProviderError) as error:
            outcome = "failed"
            retryable = error.code == 429 or (
                isinstance(error.code, int) and 500 <= error.code < 600
            )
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

    def _finish_failed(self, job_id, error_code: str, retryable: bool) -> None:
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
        self._close_resource(self.vector_store)
        self._close_resource(self.rag.store)
        self._close_resource(self.rag.client)

    @staticmethod
    def _close_resource(resource) -> None:
        close = getattr(resource, "close", None)
        if callable(close):
            close()
            return
        client = getattr(resource, "client", None)
        client_close = getattr(client, "close", None)
        if callable(client_close):
            client_close()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    configure_azure_monitor(settings)
    worker = ResearchWorker(settings)
    stop_event = threading.Event()
    signal.signal(signal.SIGTERM, lambda _signal, _frame: stop_event.set())
    signal.signal(signal.SIGINT, lambda _signal, _frame: stop_event.set())
    try:
        worker.run_forever(stop_event)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
