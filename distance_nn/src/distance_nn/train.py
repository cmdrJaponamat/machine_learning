import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import DATA_CONFIG, MODEL_CONFIG, TRAIN_CONFIG, VISUALIZATION_CONFIG
from distance_nn.data_gen import generate_dataset, save_dataset
from distance_nn.evaluate import compute_metrics
from distance_nn.model import DistanceMLP
from distance_nn.utils import (
    apply_normalization,
    dataframe_to_tensors,
    ensure_parent,
    fit_normalization,
    load_dataframe,
    save_json,
)


def formula_baseline(features: torch.Tensor) -> torch.Tensor:
    deltas = features[:, :3] - features[:, 3:]
    return torch.sqrt(torch.sum(deltas * deltas, dim=1, keepdim=True))


def build_model(model_config: dict) -> DistanceMLP:
    return DistanceMLP(
        input_size=model_config["input_size"],
        hidden_layers=model_config["hidden_layers"],
        output_size=model_config["output_size"],
        activation=model_config["activation"],
    )


def train_torch_model(
    model: nn.Module,
    train_features: torch.Tensor,
    train_targets: torch.Tensor,
    train_config: dict,
    progress_callback=None,
) -> tuple[nn.Module, list[float]]:
    dataset = TensorDataset(train_features, train_targets)
    loader = DataLoader(dataset, batch_size=train_config["batch_size"], shuffle=True)

    optimizer_name = train_config.get("optimizer", "adam")
    momentum = train_config.get("momentum", 0.0)
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=train_config["learning_rate"])
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=train_config["learning_rate"],
            momentum=momentum,
        )
    elif optimizer_name == "rmsprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=train_config["learning_rate"])
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    loss_fn = nn.MSELoss()
    losses: list[float] = []

    model.train()
    total_epochs = train_config["epochs"]
    for epoch_index in range(total_epochs):
        epoch_loss = 0.0
        for batch_features, batch_targets in loader:
            optimizer.zero_grad()
            predictions = model(batch_features)
            loss = loss_fn(predictions, batch_targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        current_loss = epoch_loss / len(loader)
        losses.append(current_loss)
        if progress_callback is not None:
            progress_callback(epoch_index + 1, total_epochs, current_loss)

    return model, losses


def ensure_datasets(data_config: dict, regenerate: bool = False) -> None:
    train_path = data_config["train_path"]
    test_path = data_config["test_path"]
    if regenerate or not train_path.exists() or not test_path.exists():
        train_df = generate_dataset(
            samples=data_config["train_samples"],
            coord_min=data_config["coord_min"],
            coord_max=data_config["coord_max"],
            seed=data_config["seed"],
        )
        test_df = generate_dataset(
            samples=data_config["test_samples"],
            coord_min=data_config["coord_min"],
            coord_max=data_config["coord_max"],
            seed=data_config["seed"] + 1,
        )
        save_dataset(train_df, train_path)
        save_dataset(test_df, test_path)


def build_chart_data(predictions: torch.Tensor, targets: torch.Tensor, losses: list[float]) -> dict:
    flat_predictions = predictions.squeeze(1)
    flat_targets = targets.squeeze(1)
    scatter_limit = min(120, len(flat_targets))
    scatter = [
        {
            "true": float(flat_targets[index].item()),
            "pred": float(flat_predictions[index].item()),
        }
        for index in range(scatter_limit)
    ]
    errors = torch.abs(flat_predictions - flat_targets)
    error_limit = min(160, len(errors))
    error_values = [float(errors[index].item()) for index in range(error_limit)]
    return {
        "losses": losses,
        "scatter": scatter,
        "errors": error_values,
    }


def run_training(
    train_config: dict,
    model_config: dict | None = None,
    data_config: dict | None = None,
    persist_artifacts: bool = True,
    regenerate_data: bool = False,
    progress_callback=None,
) -> dict:
    current_model_config = model_config or MODEL_CONFIG
    current_data_config = data_config or DATA_CONFIG
    effective_train_config = dict(train_config)
    if "model_type" not in effective_train_config and "method" in effective_train_config:
        effective_train_config["model_type"] = effective_train_config["method"]
    effective_train_config.setdefault("optimizer", "adam")
    effective_train_config.setdefault("momentum", 0.0)
    effective_train_config.setdefault("normalize_features", False)

    ensure_datasets(current_data_config, regenerate=regenerate_data)

    train_df = load_dataframe(current_data_config["train_path"])
    test_df = load_dataframe(current_data_config["test_path"])

    train_features, train_targets = dataframe_to_tensors(train_df)
    test_features, test_targets = dataframe_to_tensors(test_df)
    normalization_enabled = bool(effective_train_config.get("normalize_features", False))
    normalization_stats = None

    if normalization_enabled:
        mean, std = fit_normalization(train_features)
        train_features = apply_normalization(train_features, mean, std)
        test_features = apply_normalization(test_features, mean, std)
        normalization_stats = {
            "mean": mean.squeeze(0).tolist(),
            "std": std.squeeze(0).tolist(),
        }

    metrics: dict = {}
    model_type = effective_train_config["model_type"]

    if model_type == "formula":
        predictions = formula_baseline(test_features)
        metrics["model_type"] = "formula"
        metrics["test_metrics"] = compute_metrics(predictions, test_targets)
        losses: list[float] = []
    elif model_type == "linear":
        model = nn.Linear(current_model_config["input_size"], current_model_config["output_size"])
        model, losses = train_torch_model(
            model,
            train_features,
            train_targets,
            effective_train_config,
            progress_callback=progress_callback,
        )
        model.eval()
        with torch.no_grad():
            predictions = model(test_features)
        metrics["model_type"] = "linear"
        metrics["model_config"] = {
            "input_size": current_model_config["input_size"],
            "hidden_layers": [],
            "output_size": current_model_config["output_size"],
            "activation": "none",
        }
        metrics["train_config"] = {
            key: value for key, value in effective_train_config.items() if key not in {"model_path", "metrics_path", "method"}
        }
        metrics["test_metrics"] = compute_metrics(predictions, test_targets)
        metrics["losses"] = losses

        if persist_artifacts:
            ensure_parent(effective_train_config["model_path"])
            torch.save(model.state_dict(), effective_train_config["model_path"])
    elif model_type == "mlp":
        model, losses = train_torch_model(
            build_model(current_model_config),
            train_features,
            train_targets,
            effective_train_config,
            progress_callback=progress_callback,
        )
        model.eval()
        with torch.no_grad():
            predictions = model(test_features)
        metrics["model_type"] = "mlp"
        metrics["model_config"] = current_model_config
        metrics["train_config"] = {
            key: value for key, value in effective_train_config.items() if key not in {"model_path", "metrics_path", "method"}
        }
        metrics["test_metrics"] = compute_metrics(predictions, test_targets)
        metrics["losses"] = losses

        if persist_artifacts:
            ensure_parent(effective_train_config["model_path"])
            torch.save(model.state_dict(), effective_train_config["model_path"])
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    metrics["visualization_paths"] = {key: str(value) for key, value in VISUALIZATION_CONFIG.items()}
    metrics["data_config"] = {
        "train_samples": current_data_config["train_samples"],
        "test_samples": current_data_config["test_samples"],
        "coord_min": current_data_config["coord_min"],
        "coord_max": current_data_config["coord_max"],
        "seed": current_data_config["seed"],
    }
    metrics["normalization"] = {
        "enabled": normalization_enabled,
        "stats": normalization_stats,
    }
    metrics["prediction_preview"] = [
        {
            "true": float(test_targets[index].item()),
            "pred": float(predictions[index].item()),
            "abs_error": float(torch.abs(predictions[index] - test_targets[index]).item()),
        }
        for index in range(min(10, len(test_targets)))
    ]
    metrics["chart_data"] = build_chart_data(predictions, test_targets, losses)

    if persist_artifacts:
        save_json(effective_train_config["metrics_path"], metrics)
        print(f"metrics saved to {effective_train_config['metrics_path']}")
        if model_type in {"mlp", "linear"}:
            print(f"model saved to {effective_train_config['model_path']}")
            print(f"final loss: {losses[-1]:.6f}")
        print(metrics["test_metrics"])

    return metrics


def main() -> None:
    run_training(TRAIN_CONFIG)


if __name__ == "__main__":
    main()
