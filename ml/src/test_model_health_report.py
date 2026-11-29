import pytest

from model_health_report import generate_model_health_report


def sample_health_data():
    return {
        "health_status": "Good",
        "health_score": 87.25,
        "performance_metrics": {
            "accuracy": 0.90,
            "precision": 0.85,
            "recall": 0.88,
            "f1_score": 0.86
        },
        "average_confidence": 0.91,
        "drift_detected": False,
        "recommendations": []
    }


def test_generate_health_report():
    report = generate_model_health_report(sample_health_data())

    assert "TERRASPECTRA" in report
    assert "Health Status: Good" in report
    assert "87.25%" in report


def test_report_contains_all_metrics():
    report = generate_model_health_report(sample_health_data())

    assert "Accuracy: 0.9" in report
    assert "Precision: 0.85" in report
    assert "Recall: 0.88" in report
    assert "F1 Score: 0.86" in report


def test_report_shows_drift():
    data = sample_health_data()
    data["drift_detected"] = True

    report = generate_model_health_report(data)

    assert "Detected" in report


def test_report_shows_recommendations():
    data = sample_health_data()
    data["recommendations"] = ["Improve model accuracy"]

    report = generate_model_health_report(data)

    assert "Improve model accuracy" in report


def test_report_without_recommendations():
    report = generate_model_health_report(sample_health_data())

    assert "No recommendations" in report


def test_missing_field():
    data = sample_health_data()
    del data["health_status"]

    with pytest.raises(ValueError):
        generate_model_health_report(data)


def test_invalid_health_data_type():
    with pytest.raises(TypeError):
        generate_model_health_report([])


@pytest.mark.parametrize("score", [-1, 101, float("inf"), float("nan")])
def test_invalid_health_score(score):
    data = sample_health_data()
    data["health_score"] = score

    with pytest.raises(ValueError):
        generate_model_health_report(data)


def test_boolean_health_score():
    data = sample_health_data()
    data["health_score"] = True

    with pytest.raises(TypeError):
        generate_model_health_report(data)


def test_invalid_health_status():
    data = sample_health_data()
    data["health_status"] = 123

    with pytest.raises(TypeError):
        generate_model_health_report(data)


def test_empty_health_status():
    data = sample_health_data()
    data["health_status"] = " "

    with pytest.raises(ValueError):
        generate_model_health_report(data)


def test_invalid_performance_metrics():
    data = sample_health_data()
    data["performance_metrics"] = []

    with pytest.raises(TypeError):
        generate_model_health_report(data)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("inf"), float("nan")])
def test_invalid_metric_values(value):
    data = sample_health_data()
    data["performance_metrics"]["accuracy"] = value

    with pytest.raises(ValueError):
        generate_model_health_report(data)


def test_boolean_metric_value():
    data = sample_health_data()
    data["performance_metrics"]["accuracy"] = True

    with pytest.raises(TypeError):
        generate_model_health_report(data)


def test_invalid_metric_name():
    data = sample_health_data()
    data["performance_metrics"][123] = 0.9

    with pytest.raises(ValueError):
        generate_model_health_report(data)


def test_invalid_average_confidence():
    data = sample_health_data()
    data["average_confidence"] = 1.5

    with pytest.raises(ValueError):
        generate_model_health_report(data)


def test_boolean_average_confidence():
    data = sample_health_data()
    data["average_confidence"] = True

    with pytest.raises(TypeError):
        generate_model_health_report(data)


def test_invalid_drift_type():
    data = sample_health_data()
    data["drift_detected"] = "False"

    with pytest.raises(TypeError):
        generate_model_health_report(data)


def test_invalid_recommendations_type():
    data = sample_health_data()
    data["recommendations"] = "Improve model"

    with pytest.raises(TypeError):
        generate_model_health_report(data)


def test_invalid_recommendation_item():
    data = sample_health_data()
    data["recommendations"] = [123]

    with pytest.raises(TypeError):
        generate_model_health_report(data)


def test_empty_recommendation():
    data = sample_health_data()
    data["recommendations"] = [" "]

    with pytest.raises(ValueError):
        generate_model_health_report(data)


def test_original_health_data_is_not_modified():
    data = sample_health_data()
    original = data.copy()

    generate_model_health_report(data)

    assert data == original


def test_empty_performance_metrics():
    data = sample_health_data()
    data["performance_metrics"] = {}

    report = generate_model_health_report(data)

    assert "PERFORMANCE METRICS" in report


def test_report_with_multiple_recommendations():
    data = sample_health_data()
    data["recommendations"] = [
        "Improve accuracy",
        "Review model drift"
    ]

    report = generate_model_health_report(data)

    assert "1. Improve accuracy" in report
    assert "2. Review model drift" in report