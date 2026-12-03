import math
import torch


def analyze_model_complexity(model):

    if not isinstance(model, torch.nn.Module):
        raise ValueError("Model must be a PyTorch nn.Module")

    parameters = list(model.parameters())

    total_parameters = sum(
        parameter.numel()
        for parameter in parameters
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in parameters
        if parameter.requires_grad
    )

    non_trainable_parameters = (
        total_parameters - trainable_parameters
    )

    # Count leaf layers only
    total_layers = sum(
        1
        for layer in model.modules()
        if not list(layer.children())
    )

    # Calculate parameter memory usage
    model_size = sum(
        parameter.numel() * parameter.element_size()
        for parameter in parameters
    )

    model_size_mb = model_size / (1024 * 1024)

    if not math.isfinite(model_size_mb):
        raise ValueError("Invalid model size")

    return {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "non_trainable_parameters": non_trainable_parameters,
        "total_layers": total_layers,
        "model_size_mb": round(model_size_mb, 4)
    }
