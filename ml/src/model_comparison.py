import math
from numbers import Real


METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score"
]


def compare_models(cnn_results, vit_results):

    models = {
        "3D-CNN": cnn_results,
        "ViT": vit_results
    }

    validated_models = {}

    # Validate model results
    for model_name, results in models.items():

        if not isinstance(results, dict):
            raise ValueError(f"Invalid results for {model_name}")

        validated_results = {}

        for metric in METRICS:

            if metric not in results:
                raise ValueError(
                    f"Missing {metric} for {model_name}"
                )

            value = results[metric]

            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(
                    f"Invalid {metric} for {model_name}"
                )

            validated_results[metric] = float(value)

        validated_models[model_name] = validated_results

    cnn_results = validated_models["3D-CNN"]
    vit_results = validated_models["ViT"]

    comparison = {}

    # Compare all metrics
    for metric in METRICS:

        cnn_value = cnn_results[metric]
        vit_value = vit_results[metric]

        if cnn_value > vit_value:
            winner = "3D-CNN"
        elif vit_value > cnn_value:
            winner = "ViT"
        else:
            winner = "Tie"

        comparison[metric] = {
            "3D-CNN": cnn_value,
            "ViT": vit_value,
            "difference": round(cnn_value - vit_value, 4),
            "winner": winner
        }

    # Select best model using F1-score
    if cnn_results["f1_score"] > vit_results["f1_score"]:
        best_model = "3D-CNN"

    elif vit_results["f1_score"] > cnn_results["f1_score"]:
        best_model = "ViT"

    else:
        best_model = "Tie"

    return {
        "model_comparison": comparison,
        "best_model": best_model,
        "selection_metric": "f1_score"
    }