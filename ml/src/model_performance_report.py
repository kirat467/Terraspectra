import math
from numbers import Real

import torch

from model_complexity import analyze_model_complexity


def generate_model_performance_report(
    model,
    evaluation_results,
    inference_results,
    model_name="TerraSpectra Model"
):

    # Validate model
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Model must be a PyTorch module")

    # Validate model name
    if not isinstance(model_name, str):
        raise TypeError("Model name must be a string")

    if not model_name.strip():
        raise ValueError("Model name cannot be empty")

    # Validate evaluation results
    if not isinstance(evaluation_results, dict):
        raise TypeError("Evaluation results must be a dictionary")

    required_metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]

    validated_metrics = {}

    for metric in required_metrics:

        if metric not in evaluation_results:
            raise ValueError(f"Missing evaluation metric: {metric}")

        value = evaluation_results[metric]

        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{metric} must be numeric")

        value = float(value)

        if not math.isfinite(value):
            raise ValueError(f"{metric} must be finite")

        if not 0 <= value <= 1:
            raise ValueError(f"{metric} must be between 0 and 1")

        validated_metrics[metric] = value

    # Validate optional mean confidence
    mean_confidence = evaluation_results.get("mean_confidence")

    if mean_confidence is not None:

        if (
            isinstance(mean_confidence, bool)
            or not isinstance(mean_confidence, Real)
        ):
            raise TypeError("Mean confidence must be numeric")

        mean_confidence = float(mean_confidence)

        if not math.isfinite(mean_confidence):
            raise ValueError("Mean confidence must be finite")

        if not 0 <= mean_confidence <= 1:
            raise ValueError("Mean confidence must be between 0 and 1")

    validated_metrics["mean_confidence"] = mean_confidence

    # Validate inference results
    if not isinstance(inference_results, dict):
        raise TypeError("Inference results must be a dictionary")

    non_negative_integer_fields = [
        "total_samples",
        "total_batches"
    ]

    non_negative_numeric_fields = [
        "total_inference_time",
        "average_batch_time",
        "average_sample_time",
        "samples_per_second"
    ]

    for field in non_negative_integer_fields:

        if field in inference_results:
            value = inference_results[field]

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an integer")

            if value < 0:
                raise ValueError(f"{field} cannot be negative")

    for field in non_negative_numeric_fields:

        if field in inference_results:
            value = inference_results[field]

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field} must be numeric")

            value = float(value)

            if not math.isfinite(value):
                raise ValueError(f"{field} must be finite")

            if value < 0:
                raise ValueError(f"{field} cannot be negative")

    if "device" in inference_results:
        if not isinstance(inference_results["device"], str):
            raise TypeError("Device must be a string")

        if not inference_results["device"].strip():
            raise ValueError("Device cannot be empty")

    # Analyze model complexity
    complexity = analyze_model_complexity(model)

    return {
        "model_name": model_name,

        "performance": validated_metrics,

        "inference": inference_results.copy(),

        "complexity": complexity,

        "summary": {
            "total_parameters": complexity["total_parameters"],
            "model_size_mb": complexity["model_size_mb"],
            "inference_speed": inference_results.get(
                "samples_per_second"
            ),
            "evaluation_samples": inference_results.get(
                "total_samples"
            )
        }
    }