import math
import time
import torch


def analyze_inference_time(model, dataloader, device=None, warmup=2):

    if not isinstance(model, torch.nn.Module):
        raise ValueError("Model must be a PyTorch nn.Module")

    if not hasattr(dataloader, "__iter__"):
        raise ValueError("Dataloader must be iterable")

    if (
        not isinstance(warmup, int)
        or isinstance(warmup, bool)
        or warmup < 0
    ):
        raise ValueError("Warmup must be a non-negative integer")

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    try:
        device = torch.device(device)
    except (TypeError, RuntimeError, ValueError):
        raise ValueError("Invalid device")

    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")

    model = model.to(device)
    model.eval()

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def get_images(batch):
        if not isinstance(batch, (tuple, list)) or not batch:
            raise ValueError("Each batch must contain input images")

        images = batch[0]

        if not isinstance(images, torch.Tensor):
            raise ValueError("Batch images must be a tensor")

        if images.ndim == 0:
            raise ValueError("Batch images must have a batch dimension")

        if images.shape[0] == 0:
            raise ValueError("Batch cannot be empty")

        return images.to(device)

    total_samples = 0
    total_batches = 0
    total_time = 0.0

    with torch.inference_mode():

        # Warmup runs are excluded from timing
        iterator = iter(dataloader)

        for _ in range(warmup):
            try:
                batch = next(iterator)
            except StopIteration:
                break

            images = get_images(batch)
            model(images)

        synchronize()

        # Measure actual inference
        for batch in dataloader:

            images = get_images(batch)

            synchronize()
            start = time.perf_counter()

            model(images)

            synchronize()
            elapsed = time.perf_counter() - start

            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Invalid inference time")

            total_time += elapsed
            total_samples += images.shape[0]
            total_batches += 1

    if total_samples == 0:
        raise ValueError("Inference dataset is empty")

    average_batch_time = total_time / total_batches
    average_sample_time = total_time / total_samples

    samples_per_second = (
        total_samples / total_time
        if total_time > 0
        else None
    )

    return {
        "total_samples": total_samples,
        "total_batches": total_batches,
        "total_inference_time": round(total_time, 6),
        "average_batch_time": round(average_batch_time, 6),
        "average_sample_time": round(average_sample_time, 6),
        "samples_per_second": round(samples_per_second, 2)
        if samples_per_second is not None else None,
        "device": str(device)
    }