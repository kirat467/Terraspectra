import pytest
import torch
from torch.utils.data import TensorDataset, DataLoader

from inference_analysis import analyze_inference_time


class SimpleModel(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.layer(x)


def create_loader(samples=10, batch_size=2):

    images = torch.rand(samples, 4)
    labels = torch.randint(0, 2, (samples,))

    dataset = TensorDataset(images, labels)

    return DataLoader(dataset, batch_size=batch_size)


def test_inference_analysis():

    result = analyze_inference_time(
        SimpleModel(),
        create_loader(),
        device=torch.device("cpu")
    )

    assert result["total_samples"] == 10
    assert result["total_batches"] == 5
    assert result["total_inference_time"] >= 0
    assert result["average_batch_time"] >= 0
    assert result["average_sample_time"] >= 0
    assert result["device"] == "cpu"


def test_samples_per_second():

    result = analyze_inference_time(
        SimpleModel(),
        create_loader(),
        device=torch.device("cpu")
    )

    assert result["samples_per_second"] > 0


def test_empty_dataset():

    loader = create_loader(samples=0)

    with pytest.raises(ValueError):
        analyze_inference_time(
            SimpleModel(),
            loader,
            device=torch.device("cpu")
        )


def test_invalid_warmup():

    with pytest.raises(ValueError):
        analyze_inference_time(
            SimpleModel(),
            create_loader(),
            device=torch.device("cpu"),
            warmup=-1
        )


@pytest.mark.parametrize("warmup", [1.5, "2", True, None])
def test_invalid_warmup_types(warmup):

    with pytest.raises(ValueError):
        analyze_inference_time(
            SimpleModel(),
            create_loader(),
            device=torch.device("cpu"),
            warmup=warmup
        )


def test_model_evaluation_mode():

    model = SimpleModel()
    model.train()

    analyze_inference_time(
        model,
        create_loader(),
        device=torch.device("cpu")
    )

    assert not model.training


def test_model_without_warmup():

    result = analyze_inference_time(
        SimpleModel(),
        create_loader(),
        device="cpu",
        warmup=0
    )

    assert result["total_samples"] == 10


def test_warmup_does_not_count_samples():

    result = analyze_inference_time(
        SimpleModel(),
        create_loader(samples=10),
        device="cpu",
        warmup=3
    )

    assert result["total_samples"] == 10
    assert result["total_batches"] == 5


def test_invalid_model():

    with pytest.raises(ValueError):
        analyze_inference_time(
            None,
            create_loader(),
            device="cpu"
        )


@pytest.mark.parametrize(
    "invalid_model",
    ["model", [], {}, 123]
)
def test_invalid_model_types(invalid_model):

    with pytest.raises(ValueError):
        analyze_inference_time(
            invalid_model,
            create_loader(),
            device="cpu"
        )


def test_invalid_dataloader():

    with pytest.raises(ValueError):
        analyze_inference_time(
            SimpleModel(),
            None,
            device="cpu"
        )


def test_invalid_device():

    with pytest.raises(ValueError):
        analyze_inference_time(
            SimpleModel(),
            create_loader(),
            device="invalid_device"
        )


def test_cpu_device_string():

    result = analyze_inference_time(
        SimpleModel(),
        create_loader(),
        device="cpu"
    )

    assert result["device"] == "cpu"


def test_non_divisible_batch_size():

    result = analyze_inference_time(
        SimpleModel(),
        create_loader(samples=9, batch_size=4),
        device="cpu"
    )

    assert result["total_samples"] == 9
    assert result["total_batches"] == 3


def test_output_keys():

    result = analyze_inference_time(
        SimpleModel(),
        create_loader(),
        device="cpu"
    )

    assert set(result.keys()) == {
        "total_samples",
        "total_batches",
        "total_inference_time",
        "average_batch_time",
        "average_sample_time",
        "samples_per_second",
        "device"
    }


def test_average_batch_time_consistency():

    result = analyze_inference_time(
        SimpleModel(),
        create_loader(),
        device="cpu"
    )

    assert result["average_batch_time"] == round(
        result["total_inference_time"] / result["total_batches"],
        6
    )


def test_average_sample_time_consistency():

    result = analyze_inference_time(
        SimpleModel(),
        create_loader(),
        device="cpu"
    )

    assert result["average_sample_time"] == round(
        result["total_inference_time"] / result["total_samples"],
        6
    )


def test_zero_warmup_with_single_batch():

    result = analyze_inference_time(
        SimpleModel(),
        create_loader(samples=2, batch_size=2),
        device="cpu",
        warmup=0
    )

    assert result["total_samples"] == 2
    assert result["total_batches"] == 1


def test_invalid_batch_images():

    class InvalidDataset(torch.utils.data.Dataset):

        def __len__(self):
            return 2

        def __getitem__(self, index):
            return "invalid", 0

    loader = DataLoader(
        InvalidDataset(),
        batch_size=2
    )

    with pytest.raises(ValueError):
        analyze_inference_time(
            SimpleModel(),
            loader,
            device="cpu",
            warmup=0
        )


def test_model_parameters_remain_unchanged():

    model = SimpleModel()

    original_parameters = [
        parameter.clone()
        for parameter in model.parameters()
    ]

    analyze_inference_time(
        model,
        create_loader(),
        device="cpu"
    )

    for original, current in zip(
        original_parameters,
        model.parameters()
    ):
        assert torch.equal(original, current)
