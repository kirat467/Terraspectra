import pytest
import torch

from model_complexity import analyze_model_complexity


class SimpleModel(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.layer1 = torch.nn.Linear(4, 8)
        self.layer2 = torch.nn.Linear(8, 2)

    def forward(self, x):
        x = self.layer1(x)
        return self.layer2(x)


def test_total_parameters():
    result = analyze_model_complexity(SimpleModel())

    assert result["total_parameters"] == 58


def test_trainable_parameters():
    result = analyze_model_complexity(SimpleModel())

    assert result["trainable_parameters"] == 58


def test_non_trainable_parameters():
    result = analyze_model_complexity(SimpleModel())

    assert result["non_trainable_parameters"] == 0


def test_total_layers():
    result = analyze_model_complexity(SimpleModel())

    assert result["total_layers"] == 2


def test_model_size():
    result = analyze_model_complexity(SimpleModel())

    assert result["model_size_mb"] > 0


def test_frozen_parameters():
    model = SimpleModel()
    model.layer1.weight.requires_grad = False

    result = analyze_model_complexity(model)

    assert result["trainable_parameters"] == 26
    assert result["non_trainable_parameters"] == 32


def test_invalid_model():
    with pytest.raises(ValueError):
        analyze_model_complexity(None)


@pytest.mark.parametrize(
    "invalid_model",
    ["model", [], {}, 123]
)
def test_invalid_model_types(invalid_model):
    with pytest.raises(ValueError):
        analyze_model_complexity(invalid_model)


def test_model_without_parameters():

    model = torch.nn.ReLU()

    result = analyze_model_complexity(model)

    assert result["total_parameters"] == 0
    assert result["trainable_parameters"] == 0
    assert result["non_trainable_parameters"] == 0
    assert result["total_layers"] == 1
    assert result["model_size_mb"] == 0.0


def test_sequential_model_layers():

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 2)
    )

    result = analyze_model_complexity(model)

    assert result["total_layers"] == 3


def test_all_parameters_frozen():

    model = SimpleModel()

    for parameter in model.parameters():
        parameter.requires_grad = False

    result = analyze_model_complexity(model)

    assert result["trainable_parameters"] == 0
    assert result["non_trainable_parameters"] == 58


def test_parameter_count_consistency():

    result = analyze_model_complexity(SimpleModel())

    assert (
        result["total_parameters"]
        ==
        result["trainable_parameters"]
        + result["non_trainable_parameters"]
    )


def test_model_size_calculation():

    model = SimpleModel()

    expected_size = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    ) / (1024 * 1024)

    result = analyze_model_complexity(model)

    assert result["model_size_mb"] == round(expected_size, 4)


def test_output_keys():

    result = analyze_model_complexity(SimpleModel())

    assert set(result.keys()) == {
        "total_parameters",
        "trainable_parameters",
        "non_trainable_parameters",
        "total_layers",
        "model_size_mb"
    }


def test_parameter_counts_are_non_negative():

    result = analyze_model_complexity(SimpleModel())

    assert result["total_parameters"] >= 0
    assert result["trainable_parameters"] >= 0
    assert result["non_trainable_parameters"] >= 0
    assert result["total_layers"] >= 0
