import pytest

from model_drift_report import generate_drift_report


@pytest.fixture
def sample_result():
    return {
        "reference_samples": 100,
        "current_samples": 100,
        "reference_distribution": [0.5, 0.3, 0.2],
        "current_distribution": [0.3, 0.4, 0.3],
        "class_distribution_changes": [0.2, 0.1, 0.1],
        "distribution_drift": 0.2,
        "confidence_change": -0.05,
        "drift_detected": True,
        "drift_threshold": 0.1,
        "status": "Drift Detected"
    }


def test_generate_report(sample_result):
    report = generate_drift_report(sample_result)

    assert report["status"] == "Drift Detected"
    assert report["distribution_drift"] == 0.2
    assert report["drift_threshold"] == 0.1
    assert report["class_changes"] == {
        0: -0.2,
        1: 0.1,
        2: 0.1
    }
    assert report["confidence_change"] == -0.05


def test_no_drift(sample_result):
    sample_result["drift_detected"] = False

    report = generate_drift_report(sample_result)

    assert report["status"] == "No Significant Drift"
    assert "Continue monitoring" in report["recommendation"]


def test_missing_field(sample_result):
    del sample_result["distribution_drift"]

    with pytest.raises(ValueError):
        generate_drift_report(sample_result)


def test_invalid_input():
    with pytest.raises(ValueError):
        generate_drift_report([])


def test_mismatched_distributions(sample_result):
    sample_result["current_distribution"] = [0.5, 0.5]

    with pytest.raises(ValueError):
        generate_drift_report(sample_result)


def test_empty_distributions(sample_result):
    sample_result["reference_distribution"] = []
    sample_result["current_distribution"] = []

    with pytest.raises(ValueError):
        generate_drift_report(sample_result)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_distribution_values(sample_result, value):
    sample_result["reference_distribution"][0] = value

    with pytest.raises(ValueError):
        generate_drift_report(sample_result)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_drift_score(sample_result, value):
    sample_result["distribution_drift"] = value

    with pytest.raises(ValueError):
        generate_drift_report(sample_result)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_threshold(sample_result, value):
    sample_result["drift_threshold"] = value

    with pytest.raises(ValueError):
        generate_drift_report(sample_result)


@pytest.mark.parametrize("value", [1, "true", None])
def test_invalid_drift_status(sample_result, value):
    sample_result["drift_detected"] = value

    with pytest.raises(ValueError):
        generate_drift_report(sample_result)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "invalid"])
def test_invalid_confidence_change(sample_result, value):
    sample_result["confidence_change"] = value

    with pytest.raises(ValueError):
        generate_drift_report(sample_result)


def test_confidence_not_present(sample_result):
    sample_result["confidence_change"] = None

    report = generate_drift_report(sample_result)

    assert "confidence_change" not in report


@pytest.mark.parametrize("field", ["reference_samples", "current_samples"])
@pytest.mark.parametrize("value", [-1, 1.5, True, "100"])
def test_invalid_sample_counts(sample_result, field, value):
    sample_result[field] = value

    with pytest.raises(ValueError):
        generate_drift_report(sample_result)


def test_valid_zero_sample_counts(sample_result):
    sample_result["reference_samples"] = 0
    sample_result["current_samples"] = 0

    report = generate_drift_report(sample_result)

    assert report["status"] == "Drift Detected"


def test_original_input_is_not_modified(sample_result):
    original = sample_result.copy()

    generate_drift_report(sample_result)

    assert sample_result == original