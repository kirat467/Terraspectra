import pytest

from model_health import assess_model_health


@pytest.fixture
def metrics():
    return {
        "accuracy": 0.90,
        "precision": 0.85,
        "recall": 0.88,
        "f1_score": 0.86
    }


def test_good_model_health(metrics):
    result = assess_model_health(metrics)

    assert result["health_status"] == "Good"
    assert result["health_score"] == 87.25


def test_low_accuracy(metrics):
    metrics["accuracy"] = 0.50

    result = assess_model_health(metrics)

    assert "Improve model accuracy." in result["recommendations"]


def test_low_precision(metrics):
    metrics["precision"] = 0.5

    result = assess_model_health(metrics)

    assert "Review false positive predictions." in result["recommendations"]


def test_low_recall(metrics):
    metrics["recall"] = 0.5

    result = assess_model_health(metrics)

    assert "Review false negative predictions." in result["recommendations"]


def test_low_f1_score(metrics):
    metrics["f1_score"] = 0.5

    result = assess_model_health(metrics)

    assert (
        "Improve the balance of precision and recall."
        in result["recommendations"]
    )


def test_model_drift(metrics):
    result = assess_model_health(metrics, drift_detected=True)

    assert result["health_status"] == "Needs Attention"
    assert "Investigate model drift." in result["recommendations"]


def test_low_confidence(metrics):
    result = assess_model_health(metrics, average_confidence=0.4)

    assert "Review low-confidence predictions." in result["recommendations"]


def test_missing_metric():
    with pytest.raises(ValueError):
        assess_model_health({"accuracy": 0.9})


def test_invalid_metric(metrics):
    metrics["accuracy"] = 1.5

    with pytest.raises(ValueError):
        assess_model_health(metrics)


def test_invalid_confidence(metrics):
    with pytest.raises(ValueError):
        assess_model_health(metrics, average_confidence=1.5)


def test_invalid_drift_status(metrics):
    with pytest.raises(ValueError):
        assess_model_health(metrics, drift_detected="yes")


def test_invalid_metrics_input():
    with pytest.raises(ValueError):
        assess_model_health([])


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf"), float("-inf"), True, "0.5"]
)
def test_invalid_metric_values(metrics, value):
    metrics["accuracy"] = value

    with pytest.raises(ValueError):
        assess_model_health(metrics)


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf"), float("-inf"), True, "0.5"]
)
def test_invalid_confidence_values(metrics, value):
    with pytest.raises(ValueError):
        assess_model_health(metrics, average_confidence=value)


def test_perfect_model_health(metrics):
    for metric in metrics:
        metrics[metric] = 1.0

    result = assess_model_health(metrics, average_confidence=1.0)

    assert result["health_status"] == "Good"
    assert result["health_score"] == 100.0


def test_zero_model_health(metrics):
    for metric in metrics:
        metrics[metric] = 0.0

    result = assess_model_health(metrics)

    assert result["health_status"] == "Needs Attention"
    assert result["health_score"] == 0.0


def test_moderate_model_health(metrics):
    for metric in metrics:
        metrics[metric] = 0.6

    result = assess_model_health(metrics)

    assert result["health_status"] == "Moderate"
    assert result["health_score"] == 60.0


def test_health_status_boundary(metrics):
    for metric in metrics:
        metrics[metric] = 0.7

    result = assess_model_health(metrics)

    assert result["health_status"] == "Good"
    assert result["health_score"] == 70.0


def test_average_confidence_is_normalized(metrics):
    result = assess_model_health(metrics, average_confidence=0.85)

    assert result["average_confidence"] == 0.85


def test_input_metrics_are_not_modified(metrics):
    original = metrics.copy()

    assess_model_health(metrics)

    assert metrics == original


def test_default_recommendation(metrics):
    result = assess_model_health(metrics)

    assert (
        "Continue monitoring model performance."
        in result["recommendations"]
    )