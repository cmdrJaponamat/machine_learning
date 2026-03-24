import torch


def compute_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> dict:
    errors = predictions - targets
    abs_errors = torch.abs(errors)
    mse = torch.mean(errors * errors).item()
    mae = torch.mean(abs_errors).item()
    rmse = mse ** 0.5
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "max_abs_error": torch.max(abs_errors).item(),
    }
