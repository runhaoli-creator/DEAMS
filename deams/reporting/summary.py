from __future__ import annotations

from deams.evaluation.metrics import communication_efficiency, expected_calibration_error, success_rate
from deams.types import MetricRecord


def summarize_records(records: list[MetricRecord]) -> dict[str, float]:
    return {
        "success_rate": success_rate(records),
        "communication_efficiency": communication_efficiency(records),
        "expected_calibration_error": expected_calibration_error(records),
    }
