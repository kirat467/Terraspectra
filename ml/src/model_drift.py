import numpy as np
from numbers import Real


def _validate_predictions(values, name):
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid numeric array") from exc

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")

    if len(array) == 0:
        raise ValueError(f"{name} cannot be empty")

    if np.issubdtype(array.dtype, np.bool_):
        raise ValueError(f"{name} must contain integer class labels")

    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must contain numeric values")

    if not np.isrealobj(array):
        raise ValueError(f"{name} must contain real values")

    try:
        numeric = array.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc

    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"{name} must contain finite values")

    if not np.all(numeric == np.floor(numeric)):
        raise ValueError(f"{name} must contain integer class labels")

    return numeric.astype(np.int64)


def _validate_confidences(values, name, expected_length):
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid numeric array") from exc

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")

    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must contain numeric values")

    if not np.isrealobj(array):
        raise ValueError(f"{name} must contain real values")

    try:
        array = array.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc

    if len(array) != expected_length:
        raise ValueError(f"{name} length must match prediction length")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")

    if np.any((array < 0) | (array > 1)):
        raise ValueError(f"{name} must be between 0 and 1")

    return array


def detect_model_drift(
    reference_predictions,
    current_predictions,
    reference_confidences=None,
    current_confidences=None,
    num_classes=None,
    drift_threshold=0.1
):
    reference = _validate_predictions(
        reference_predictions, "Reference predictions"
    )

    current = _validate_predictions(
        current_predictions, "Current predictions"
    )

    if (
        isinstance(drift_threshold, (bool, np.bool_))
        or not isinstance(drift_threshold, Real)
        or not np.isfinite(drift_threshold)
        or not 0 <= drift_threshold <= 1
    ):
        raise ValueError("Drift threshold must be between 0 and 1")

    if np.any(reference < 0) or np.any(current < 0):
        raise ValueError("Class labels cannot be negative")

    if num_classes is None:
        num_classes = int(max(reference.max(), current.max()) + 1)

    if (
        isinstance(num_classes, (bool, np.bool_))
        or not isinstance(num_classes, (int, np.integer))
        or num_classes <= 0
    ):
        raise ValueError("Number of classes must be a positive integer")

    num_classes = int(num_classes)

    if (
        np.any(reference >= num_classes)
        or np.any(current >= num_classes)
    ):
        raise ValueError("Prediction contains an unknown class label")

    reference_distribution = (
        np.bincount(reference, minlength=num_classes) / len(reference)
    )

    current_distribution = (
        np.bincount(current, minlength=num_classes) / len(current)
    )

    class_changes = np.abs(
        current_distribution - reference_distribution
    )

    distribution_drift = float(np.sum(class_changes) / 2)

    confidence_change = None

    if (reference_confidences is None) != (
        current_confidences is None
    ):
        raise ValueError(
            "Provide both confidence arrays or neither"
        )

    if reference_confidences is not None:
        ref_conf = _validate_confidences(
            reference_confidences,
            "Reference confidences",
            len(reference)
        )

        cur_conf = _validate_confidences(
            current_confidences,
            "Current confidences",
            len(current)
        )

        confidence_change = float(
            np.mean(cur_conf) - np.mean(ref_conf)
        )

    drift_detected = distribution_drift > drift_threshold

    return {
        "reference_samples": len(reference),
        "current_samples": len(current),
        "reference_distribution": reference_distribution.tolist(),
        "current_distribution": current_distribution.tolist(),
        "class_distribution_changes": class_changes.tolist(),
        "distribution_drift": distribution_drift,
        "confidence_change": confidence_change,
        "drift_detected": drift_detected,
        "drift_threshold": float(drift_threshold),
        "status": (
            "Drift Detected"
            if drift_detected
            else "No Significant Drift"
        )
    }