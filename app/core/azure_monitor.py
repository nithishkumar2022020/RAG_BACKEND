from functools import lru_cache

from app.core.config import Settings


@lru_cache(maxsize=4)
def _configure(connection_string: str) -> None:
    from azure.monitor.opentelemetry import configure_azure_monitor

    configure_azure_monitor(
        connection_string=connection_string,
        logger_name="app",
        instrumentation_options={
            "azure_sdk": {"enabled": True},
            "fastapi": {"enabled": True},
            "requests": {"enabled": True},
            "urllib": {"enabled": True},
        },
    )


def configure_azure_monitor(settings: Settings) -> None:
    if not settings.azure_monitor_enabled:
        return
    if not settings.azure_monitor_connection_string:
        raise ValueError(
            "AZURE_MONITOR_CONNECTION_STRING is required when Azure Monitor is enabled"
        )
    _configure(settings.azure_monitor_connection_string)
