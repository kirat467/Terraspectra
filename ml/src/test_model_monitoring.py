import pytest

from model_monitoring import generate_model_monitoring


def test_complete_monitoring():
    result = generate_model_monitoring(
        prediction_summary={"total_predictions": 100},
        confidence_analysis={"average_confidence": 0.85},
        drift_report={"status": "No Significant Drift"},
        performance_report={"accuracy": 0.90}
    )

    assert result["monitoring_status"] == "Complete"
    assert result["available_sections"] == 4
    assert result["total_sections"] == 4
    assert result["drift_status"] == "No Significant Drift"


def test_partial_monitoring():
    result = generate_model_monitoring(
        prediction_summary={"total_predictions": 50}
    )

    assert result["monitoring_status"] == "Partial"
    assert result["available_sections"] == 1
    assert len(result["recommendations"]) > 0


def test_missing_data():
    result = generate_model_monitoring()

    assert result["monitoring_status"] == "Partial"
    assert result["available_sections"] == 0
    assert result["drift_status"] == "Unknown"


def test_drift_detected():
    result = generate_model_monitoring(
        drift_report={"status": "Drift Detected"}
    )

    assert result["drift_status"] == "Drift Detected"
    assert any(
        "Investigate" in item
        for item in result["recommendations"]
    )


def test_no_significant_drift():
    result = generate_model_monitoring(
        drift_report={"status": "No Significant Drift"}
    )

    assert result["drift_status"] == "No Significant Drift"
    assert any(
        "Continue monitoring" in item
        for item in result["recommendations"]
    )


def test_unknown_drift_status():
    result = generate_model_monitoring(
        drift_report={"status": "Unknown"}
    )

    assert any(
        "Review the model drift report" in item
        for item in result["recommendations"]
    )


def test_missing_drift_status():
    result = generate_model_monitoring(
        drift_report={}
    )

    assert result["drift_status"] == "Unknown"


def test_invalid_prediction_summary():
    with pytest.raises(ValueError):
        generate_model_monitoring(prediction_summary=[])


def test_invalid_confidence_analysis():
    with pytest.raises(ValueError):
        generate_model_monitoring(confidence_analysis="invalid")


def test_invalid_drift_report():
    with pytest.raises(ValueError):
        generate_model_monitoring(drift_report=[])


def test_invalid_performance_report():
    with pytest.raises(ValueError):
        generate_model_monitoring(performance_report=[])


@pytest.mark.parametrize(
    "invalid_status",
    [None, 123, [], {}, True]
)
def test_invalid_drift_status(invalid_status):
    with pytest.raises(ValueError):
        generate_model_monitoring(
            drift_report={"status": invalid_status}
        )


@pytest.mark.parametrize(
    "invalid_status",
    ["", "   "]
)
def test_empty_drift_status(invalid_status):
    with pytest.raises(ValueError):
        generate_model_monitoring(
            drift_report={"status": invalid_status}
        )


def test_all_sections_are_in_dashboard():
    result = generate_model_monitoring(
        prediction_summary={"total_predictions": 100},
        confidence_analysis={"average_confidence": 0.85},
        drift_report={"status": "No Significant Drift"},
        performance_report={"accuracy": 0.90}
    )

    assert set(result["dashboard_data"].keys()) == {
        "prediction_summary",
        "confidence_analysis",
        "drift_report",
        "performance_report"
    }


def test_dashboard_data_preserves_input():
    prediction_summary = {"total_predictions": 100}

    result = generate_model_monitoring(
        prediction_summary=prediction_summary
    )

    assert result["dashboard_data"]["prediction_summary"] == prediction_summary


def test_original_input_is_not_modified():
    prediction_summary = {"total_predictions": 100}
    original = prediction_summary.copy()

    generate_model_monitoring(
        prediction_summary=prediction_summary
    )

    assert prediction_summary == original


def test_all_sections_missing_recommendations():
    result = generate_model_monitoring()

    assert len(result["recommendations"]) == 4


def test_partial_monitoring_with_two_sections():
    result = generate_model_monitoring(
        prediction_summary={"total_predictions": 50},
        performance_report={"accuracy": 0.80}
    )

    assert result["available_sections"] == 2
    assert result["monitoring_status"] == "Partial"


def test_complete_monitoring_has_four_sections():
    result = generate_model_monitoring(
        prediction_summary={},
        confidence_analysis={},
        drift_report={"status": "No Significant Drift"},
        performance_report={}
    )

    assert result["available_sections"] == 4
    assert result["monitoring_status"] == "Complete"