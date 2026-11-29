import math
from numbers import Real


def _validate_probability(value, field_name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be numeric")

    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{field_name} must be between 0 and 1")


def generate_drift_report(drift_result):
    if not isinstance(drift_result, dict):
        raise ValueError("Drift result must be a dictionary")

    required = [
        "drift_detected",
        "distribution_drift",
        "drift_threshold",
        "reference_distribution",
        "current_distribution"
    ]

    for key in required:
        if key not in drift_result:
            raise ValueError(f"Missing field: {key}")

    detected = drift_result["drift_detected"]

    if not isinstance(detected, bool):
        raise ValueError("Drift status must be boolean")

    score = drift_result["distribution_drift"]
    threshold = drift_result["drift_threshold"]

    _validate_probability(score, "Distribution drift")
    _validate_probability(threshold, "Drift threshold")

    reference = drift_result["reference_distribution"]
    current = drift_result["current_distribution"]

    if not isinstance(reference, (list, tuple)):
        raise ValueError("Reference distribution must be a list or tuple")

    if not isinstance(current, (list, tuple)):
        raise ValueError("Current distribution must be a list or tuple")

    if not reference or len(reference) != len(current):
        raise ValueError(
            "Distributions must have matching non-empty lengths"
        )

    changes = {}

    for index, (old, new) in enumerate(zip(reference, current)):
        _validate_probability(old, "Reference distribution value")
        _validate_probability(new, "Current distribution value")

        changes[index] = round(float(new - old), 4)

    confidence_change = drift_result.get("confidence_change")

    if confidence_change is not None:
        if (
            isinstance(confidence_change, bool)
            or not isinstance(confidence_change, Real)
            or not math.isfinite(confidence_change)
        ):
            raise ValueError(
                "Confidence change must be a finite number"
            )

    for field in ("reference_samples", "current_samples"):
        if field in drift_result:
            value = drift_result[field]

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    f"{field} must be a non-negative integer"
                )

    report = {
        "status": (
            "Drift Detected"
            if detected
            else "No Significant Drift"
        ),
        "distribution_drift": round(float(score), 4),
        "drift_threshold": round(float(threshold), 4),
        "class_changes": changes,
        "recommendation": (
            "Review predictions and investigate possible data changes."
            if detected
            else "Continue monitoring model predictions."
        )
    }

    if confidence_change is not None:
        report["confidence_change"] = round(
            float(confidence_change), 4
        )

    return report