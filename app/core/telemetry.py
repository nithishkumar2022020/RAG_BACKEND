import json
import logging
from functools import lru_cache

from opentelemetry import metrics

logger = logging.getLogger(__name__)
meter = metrics.get_meter("synqra.research")


@lru_cache(maxsize=64)
def _instrument(name: str, unit: str):
    if unit == "Count":
        return meter.create_counter(name, unit=unit)
    return meter.create_histogram(name, unit=unit)


def emit_research_metric(
    name: str,
    value: float,
    unit: str,
    stage: str,
) -> None:
    if not name.isidentifier() or unit not in {"Count", "Milliseconds", "Bytes"}:
        raise ValueError("Invalid research metric name or unit")
    instrument = _instrument(name, unit)
    if unit == "Count":
        instrument.add(value, {"stage": stage})
    else:
        instrument.record(value, {"stage": stage})
    event = {
        "event": "research_metric",
        "stage": stage,
        "metric": name,
        "value": value,
        "unit": unit,
    }
    logger.info(json.dumps(event, separators=(",", ":"), sort_keys=True))
