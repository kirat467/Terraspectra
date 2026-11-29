import pytest
import torch

from model_performance_report import generate_model_performance_report


class SimpleModel(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.layer(x)


def sample_evaluation():
    return {
        "accuracy": 0.9,
        "precision": 0.88,
        "recall": 0.9,
        "f1_score": 0.89,
        "mean_confidence": 0.95
    }


def sample_inference():
    return {
        "total_samples": 10,
        "total_batches": 5,
        "total_inference_time": 0.02,
        "average_batch_time": 0.004,
        "average_sample_time": 0.002,
        "samples_per_second": 500.0,
        "device": "cpu"
    }


def generate_report(
    model=None,
    evaluation=None,
    inference=None,
    model_name="Test CNN"
):
    return generate_model_performance_report(
        model or SimpleModel(),
        evaluation if evaluation is not None else sample_evaluation(),
        inference if inference is not None else sample_inference(),
        model_name
    )


def test_report_contains_model_name():
    result = generate_report()

    assert result["model_name"] == "Test CNN"


def test_report_contains_performance_metrics():
    result = generate_report()

    assert result["performance"]["accuracy"] == 0.9
    assert result["performance"]["precision"] == 0.88
    assert result["performance"]["recall"] == 0.9
    assert result["performance"]["f1_score"] == 0.89


def test_report_contains_mean_confidence():
    result = generate_report()

    assert result["performance"]["mean_confidence"] == 0.95


def test_report_contains_inference_metrics():
    result = generate_report()

    assert result["inference"]["total_samples"] == 10
    assert result["inference"]["samples_per_second"] == 500.0


def test_report_contains_complexity_metrics():
    result = generate_report()

    assert result["complexity"]["total_parameters"] == 10
    assert result["complexity"]["trainable_parameters"] == 10
    assert result["complexity"]["model_size_mb"] >= 0


def test_report_summary():
    result = generate_report()

    assert result["summary"]["total_parameters"] == 10
    assert result["summary"]["evaluation_samples"] == 10
    assert result["summary"]["inference_speed"] == 500.0


def test_missing_evaluation_metric():
    evaluation = sample_evaluation()
    del evaluation["accuracy"]

    with pytest.raises(ValueError):
        generate_report(evaluation=evaluation)


def test_invalid_model_name():
    with pytest.raises(ValueError):
        generate_report(model_name="")


def test_whitespace_model_name():
    with pytest.raises(ValueError):
        generate_report(model_name="   ")


def test_non_string_model_name():
    with pytest.raises(TypeError):
        generate_report(model_name=123)


def test_invalid_inference_results():
    with pytest.raises(TypeError):
        generate_report(inference=[])


def test_invalid_evaluation_results():
    with pytest.raises(TypeError):
        generate_report(evaluation=[])


def test_invalid_model():
    with pytest.raises(TypeError):
        generate_model_performance_report(
            "invalid model",
            sample_evaluation(),
            sample_inference()
        )


@pytest.mark.parametrize(
    "metric",
    ["accuracy", "precision", "recall", "f1_score"]
)
@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("inf"), float("nan")]
)
def test_invalid_evaluation_metric_values(metric, value):
    evaluation = sample_evaluation()
    evaluation[metric] = value

    with pytest.raises(ValueError):
        generate_report(evaluation=evaluation)


@pytest.mark.parametrize(
    "metric",
    ["accuracy", "precision", "recall", "f1_score"]
)
def test_boolean_evaluation_metrics(metric):
    evaluation = sample_evaluation()
    evaluation[metric] = True

    with pytest.raises(TypeError):
        generate_report(evaluation=evaluation)


def test_invalid_mean_confidence():
    evaluation = sample_evaluation()
    evaluation["mean_confidence"] = 1.5

    with pytest.raises(ValueError):
        generate_report(evaluation=evaluation)


def test_boolean_mean_confidence():
    evaluation = sample_evaluation()
    evaluation["mean_confidence"] = True

    with pytest.raises(TypeError):
        generate_report(evaluation=evaluation)


def test_missing_mean_confidence():
    evaluation = sample_evaluation()
    del evaluation["mean_confidence"]

    result = generate_report(evaluation=evaluation)

    assert result["performance"]["mean_confidence"] is None


@pytest.mark.parametrize(
    "field",
    ["total_samples", "total_batches"]
)
def test_invalid_integer_inference_fields(field):
    inference = sample_inference()
    inference[field] = -1

    with pytest.raises(ValueError):
        generate_report(inference=inference)


@pytest.mark.parametrize(
    "field",
    ["total_samples", "total_batches"]
)
def test_non_integer_inference_fields(field):
    inference = sample_inference()
    inference[field] = 2.5

    with pytest.raises(TypeError):
        generate_report(inference=inference)


@pytest.mark.parametrize(
    "field",
    [
        "total_inference_time",
        "average_batch_time",
        "average_sample_time",
        "samples_per_second"
    ]
)
def test_negative_inference_values(field):
    inference = sample_inference()
    inference[field] = -1

    with pytest.raises(ValueError):
        generate_report(inference=inference)


@pytest.mark.parametrize(
    "field",
    [
        "total_inference_time",
        "average_batch_time",
        "average_sample_time",
        "samples_per_second"
    ]
)
def test_non_finite_inference_values(field):
    inference = sample_inference()
    inference[field] = float("inf")

    with pytest.raises(ValueError):
        generate_report(inference=inference)


def test_boolean_inference_value():
    inference = sample_inference()
    inference["samples_per_second"] = True

    with pytest.raises(TypeError):
        generate_report(inference=inference)


def test_invalid_device_type():
    inference = sample_inference()
    inference["device"] = 123

    with pytest.raises(TypeError):
        generate_report(inference=inference)


def test_empty_device():
    inference = sample_inference()
    inference["device"] = " "

    with pytest.raises(ValueError):
        generate_report(inference=inference)


def test_empty_inference_dictionary():
    result = generate_report(inference={})

    assert result["inference"] == {}
    assert result["summary"]["inference_speed"] is None


def test_original_inference_data_is_not_modified():
    inference = sample_inference()
    original = inference.copy()

    generate_report(inference=inference)

    assert inference == original


def test_original_evaluation_data_is_not_modified():
    evaluation = sample_evaluation()
    original = evaluation.copy()

    generate_report(evaluation=evaluation)

    assert evaluation == original


def test_zero_evaluation_metrics():
    evaluation = {
        "accuracy": 0,
        "precision": 0,
        "recall": 0,
        "f1_score": 0
    }

    result = generate_report(evaluation=evaluation)

    assert result["performance"]["accuracy"] == 0
    assert result["performance"]["f1_score"] == 0