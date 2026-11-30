import pytest

from model_comparison import compare_models


@pytest.fixture
def cnn():
    return {
        "accuracy": 0.85,
        "precision": 0.84,
        "recall": 0.83,
        "f1_score": 0.82
    }


@pytest.fixture
def vit():
    return {
        "accuracy": 0.90,
        "precision": 0.89,
        "recall": 0.88,
        "f1_score": 0.87
    }


def test_model_comparison(cnn, vit):
    result = compare_models(cnn, vit)

    assert result["best_model"] == "ViT"
    assert result["selection_metric"] == "f1_score"


def test_cnn_wins(cnn, vit):
    cnn["f1_score"] = 0.98

    result = compare_models(cnn, vit)

    assert result["best_model"] == "3D-CNN"


def test_equal_models(cnn):
    result = compare_models(cnn, cnn.copy())

    assert result["best_model"] == "Tie"


def test_invalid_metric(cnn, vit):
    cnn["accuracy"] = 1.5

    with pytest.raises(ValueError):
        compare_models(cnn, vit)


def test_metric_difference(cnn, vit):
    result = compare_models(cnn, vit)

    assert result["model_comparison"]["accuracy"]["difference"] == -0.05
    assert result["model_comparison"]["accuracy"]["winner"] == "ViT"


def test_missing_metric(cnn, vit):
    del cnn["accuracy"]

    with pytest.raises(ValueError):
        compare_models(cnn, vit)


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf"), float("-inf"), True, "0.5"]
)
def test_invalid_metric_values(cnn, vit, value):
    cnn["accuracy"] = value

    with pytest.raises(ValueError):
        compare_models(cnn, vit)


@pytest.mark.parametrize("invalid_input", [None, [], "invalid", 123])
def test_invalid_model_input(vit, invalid_input):
    with pytest.raises(ValueError):
        compare_models(invalid_input, vit)


def test_invalid_vit_input(cnn):
    with pytest.raises(ValueError):
        compare_models(cnn, None)


def test_all_metrics_are_compared(cnn, vit):
    result = compare_models(cnn, vit)

    assert set(result["model_comparison"]) == {
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    }


def test_zero_scores(cnn, vit):
    for metric in cnn:
        cnn[metric] = 0.0
        vit[metric] = 0.0

    result = compare_models(cnn, vit)

    assert result["best_model"] == "Tie"


def test_perfect_scores(cnn, vit):
    for metric in cnn:
        cnn[metric] = 1.0
        vit[metric] = 1.0

    result = compare_models(cnn, vit)

    assert result["best_model"] == "Tie"


def test_input_results_are_not_modified(cnn, vit):
    original_cnn = cnn.copy()
    original_vit = vit.copy()

    compare_models(cnn, vit)

    assert cnn == original_cnn
    assert vit == original_vit


def test_f1_score_decides_best_model(cnn, vit):
    cnn["accuracy"] = 0.99
    vit["accuracy"] = 0.80

    cnn["f1_score"] = 0.70
    vit["f1_score"] = 0.90

    result = compare_models(cnn, vit)

    assert result["best_model"] == "ViT"