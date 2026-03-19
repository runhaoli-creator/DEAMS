from deams.evaluation.metrics import (
    communication_efficiency,
    expected_calibration_error,
    success_rate,
)
from deams.types import MetricRecord


def test_success_rate_and_communication_efficiency() -> None:
    records = [
        MetricRecord(success=True, tokens_used=100, confidence=0.8, correct=True),
        MetricRecord(success=False, tokens_used=300, confidence=0.4, correct=False),
        MetricRecord(success=True, tokens_used=200, confidence=0.9, correct=True),
    ]

    assert success_rate(records) == 2 / 3
    assert communication_efficiency(records) == 150


def test_expected_calibration_error_is_bounded() -> None:
    records = [
        MetricRecord(success=True, tokens_used=120, confidence=0.9, correct=True),
        MetricRecord(success=True, tokens_used=140, confidence=0.8, correct=True),
        MetricRecord(success=False, tokens_used=160, confidence=0.7, correct=False),
        MetricRecord(success=False, tokens_used=180, confidence=0.2, correct=False),
    ]

    ece = expected_calibration_error(records, bins=5)
    assert 0.0 <= ece <= 1.0
