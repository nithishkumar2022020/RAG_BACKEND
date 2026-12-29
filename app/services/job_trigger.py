import logging
import threading
from collections.abc import Callable

import httpx

from app.core.config import Settings

logger = logging.getLogger(__name__)
_AZURE_ARM_SCOPE = "https://management.azure.com/.default"
_ACA_JOBS_API_VERSION = "2024-03-01"


class WorkerJobDispatcher:
    """Triggers scale-to-zero background execution without keeping idle workers running 24/7.

    Modes:
    - `aca_job`: Uses Azure Managed Identity to start the Azure Container Apps Manual Job
      (`Microsoft.App/jobs/{jobName}/start`), which drains all queued Postgres jobs and
      terminates to 0 replicas ($0.00 idle cost).
    - `in_process`: Spawns a bounded non-blocking local drain thread (local dev / tests).
    - `manual_only`: No automatic trigger (used when tests call `worker.run_once()` directly).
    """

    def __init__(
        self,
        settings: Settings,
        local_drain_fn: Callable[[], None] | None = None,
    ) -> None:
        self.settings = settings
        self.local_drain_fn = local_drain_fn
        self._in_process_lock = threading.Lock()
        self._in_process_active = False

    def notify_work_queued(self) -> None:
        mode = self.settings.worker_dispatch_mode
        if mode == "manual_only":
            return
        if mode == "aca_job":
            self._trigger_aca_job()
            return
        self._trigger_in_process()

    def _trigger_in_process(self) -> None:
        if self.local_drain_fn is None:
            return
        with self._in_process_lock:
            if self._in_process_active:
                return
            self._in_process_active = True

        def _run() -> None:
            try:
                self.local_drain_fn()
            except Exception:
                logger.exception("In-process background worker drain failed")
            finally:
                with self._in_process_lock:
                    self._in_process_active = False

        thread = threading.Thread(target=_run, name="synqra-local-worker", daemon=True)
        thread.start()

    def _trigger_aca_job(self) -> None:
        try:
            from azure.identity import DefaultAzureCredential

            credential = DefaultAzureCredential()
            try:
                token = credential.get_token(_AZURE_ARM_SCOPE).token
            finally:
                credential.close()

            url = (
                f"https://management.azure.com/subscriptions/{self.settings.azure_subscription_id}"
                f"/resourceGroups/{self.settings.azure_resource_group}"
                f"/providers/Microsoft.App/jobs/{self.settings.azure_worker_job_name}"
                f"/start?api-version={_ACA_JOBS_API_VERSION}"
            )
            response = httpx.post(
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                json={},
                timeout=10.0,
            )
            if response.status_code not in {200, 202}:
                logger.warning(
                    "ACA worker job trigger returned HTTP %s: %s",
                    response.status_code,
                    response.text[:300],
                )
        except Exception:
            logger.exception("Failed to trigger on-demand ACA worker job; job remains safely queued in Postgres")
