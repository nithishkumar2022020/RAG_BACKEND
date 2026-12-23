import json
from unittest.mock import Mock, patch

import pytest

from app.core.azure_monitor import configure_azure_monitor
from app.core.config import Settings
from app.core.telemetry import emit_research_metric


def test_research_metrics_record_opentelemetry_count_and_redacted_log():
    instrument = Mock()
    with (
        patch("app.core.telemetry._instrument", return_value=instrument),
        patch("app.core.telemetry.logger.info") as log_info,
    ):
        emit_research_metric("EvidenceRetrieved", 8, "Count", "retrieval")

    instrument.add.assert_called_once_with(8, {"stage": "retrieval"})
    event = json.loads(log_info.call_args.args[0])
    assert event["stage"] == "retrieval"
    assert event["metric"] == "EvidenceRetrieved"
    assert event["value"] == 8
    assert "text" not in event


def test_research_metrics_reject_invalid_names_and_units():
    with pytest.raises(ValueError, match="Invalid research metric"):
        emit_research_metric("bad metric", 1, "Count", "retrieval")


def test_azure_monitor_is_opt_in_and_requires_connection_string():
    configure_azure_monitor(Settings(_env_file=None))
    with pytest.raises(ValueError, match="AZURE_MONITOR_CONNECTION_STRING"):
        configure_azure_monitor(
            Settings(azure_monitor_enabled=True, _env_file=None)
        )


def test_azure_monitor_configures_once_for_a_connection_string():
    settings = Settings(
        azure_monitor_enabled=True,
        azure_monitor_connection_string="InstrumentationKey=test",
        _env_file=None,
    )
    with patch("app.core.azure_monitor._configure") as configure:
        configure_azure_monitor(settings)
    configure.assert_called_once_with("InstrumentationKey=test")
