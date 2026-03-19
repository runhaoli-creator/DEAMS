from __future__ import annotations

from deams.types import MetricRecord


def success_rate(records: list[MetricRecord]) -> float:
    if not records:
        return 0.0
    return sum(1 for record in records if record.success) / len(records)


def communication_efficiency(records: list[MetricRecord]) -> float:
    successes = [record for record in records if record.success]
    if not successes:
        return 0.0
    total_tokens = sum(record.tokens_used for record in successes)
    return total_tokens / len(successes)


def expected_calibration_error(records: list[MetricRecord], bins: int = 10) -> float:
    if not records:
        return 0.0

    ece = 0.0
    total = len(records)
    for bin_index in range(bins):
        lower = bin_index / bins
        upper = (bin_index + 1) / bins
        bucket = [record for record in records if lower <= record.confidence < upper or (bin_index == bins - 1 and record.confidence == 1.0)]
        if not bucket:
            continue
        avg_confidence = sum(record.confidence for record in bucket) / len(bucket)
        avg_accuracy = sum(1 for record in bucket if record.correct) / len(bucket)
        ece += (len(bucket) / total) * abs(avg_confidence - avg_accuracy)
    return ece
