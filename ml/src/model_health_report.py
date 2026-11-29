import math
from numbers import Real


def generate_model_health_report(health_data):

    if not isinstance(health_data, dict):
        raise TypeError("Health data must be a dictionary")

    required = [
        "health_status",
        "health_score",
        "performance_metrics",
        "average_confidence",
        "drift_detected",
        "recommendations"
    ]

    for key in required:
        if key not in health_data:
            raise ValueError(f"Missing required field: {key}")

    # Validate health status
    health_status = health_data["health_status"]

    if not isinstance(health_status, str):
        raise TypeError("Health status must be a string")

    if not health_status.strip():
        raise ValueError("Health status cannot be empty")

    # Validate health score
    health_score = health_data["health_score"]

    if isinstance(health_score, bool) or not isinstance(health_score, Real):
        raise TypeError("Health score must be numeric")

    health_score = float(health_score)

    if not math.isfinite(health_score):
        raise ValueError("Health score must be finite")

    if not 0 <= health_score <= 100:
        raise ValueError("Health score must be between 0 and 100")

    # Validate performance metrics
    metrics = health_data["performance_metrics"]

    if not isinstance(metrics, dict):
        raise TypeError("Performance metrics must be a dictionary")

    validated_metrics = {}

    for metric, value in metrics.items():

        if not isinstance(metric, str) or not metric.strip():
            raise ValueError("Metric names must be non-empty strings")

        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("Metric values must be numeric")

        value = float(value)

        if not math.isfinite(value):
            raise ValueError("Metric values must be finite")

        if not 0 <= value <= 1:
            raise ValueError("Metric values must be between 0 and 1")

        validated_metrics[metric] = value

    # Validate average confidence
    average_confidence = health_data["average_confidence"]

    if (
        isinstance(average_confidence, bool)
        or not isinstance(average_confidence, Real)
    ):
        raise TypeError("Average confidence must be numeric")

    average_confidence = float(average_confidence)

    if not math.isfinite(average_confidence):
        raise ValueError("Average confidence must be finite")

    if not 0 <= average_confidence <= 1:
        raise ValueError("Average confidence must be between 0 and 1")

    # Validate drift status
    drift_detected = health_data["drift_detected"]

    if not isinstance(drift_detected, bool):
        raise TypeError("Drift detected must be a boolean")

    # Validate recommendations
    recommendations = health_data["recommendations"]

    if not isinstance(recommendations, list):
        raise TypeError("Recommendations must be a list")

    for recommendation in recommendations:
        if not isinstance(recommendation, str):
            raise TypeError("Every recommendation must be a string")

        if not recommendation.strip():
            raise ValueError("Recommendations cannot be empty")

    # Generate report
    report = []

    report.append("TERRASPECTRA - MODEL HEALTH REPORT")
    report.append("=" * 40)

    report.append(f"Health Status: {health_status}")
    report.append(f"Health Score: {health_score}%")

    report.append("\nPERFORMANCE METRICS")
    report.append("-" * 25)

    for metric, value in validated_metrics.items():
        report.append(f"{metric.replace('_', ' ').title()}: {value}")

    report.append("\nAVERAGE CONFIDENCE")
    report.append(str(average_confidence))

    report.append("\nMODEL DRIFT")
    report.append(
        "Detected" if drift_detected else "Not Detected"
    )

    report.append("\nRECOMMENDATIONS")
    report.append("-" * 25)

    if recommendations:
        for index, recommendation in enumerate(recommendations, 1):
            report.append(f"{index}. {recommendation}")
    else:
        report.append(
            "No recommendations. Model health is satisfactory."
        )

    return "\n".join(report)