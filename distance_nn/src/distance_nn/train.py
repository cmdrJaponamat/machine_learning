import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import DATA_CONFIG, MODEL_CONFIG, TRAIN_CONFIG, VISUALIZATION_CONFIG
from distance_nn.data_gen import main as generate_data
from distance_nn.evaluate import compute_metrics
from distance_nn.model import DistanceMLP
from distance_nn.utils import dataframe_to_tensors, ensure_parent, load_dataframe, save_json


def formula_baseline(features: torch.Tensor) -> torch.Tensor:
    deltas = features[:, :3] - features[:, 3:]
    return torch.sqrt(torch.sum(deltas * deltas, dim=1, keepdim=True))


def build_model() -> DistanceMLP:
    return DistanceMLP(
        input_size=MODEL_CONFIG["input_size"],
        hidden_layers=MODEL_CONFIG["hidden_layers"],
        output_size=MODEL_CONFIG["output_size"],
        activation=MODEL_CONFIG["activation"],
    )


def train_torch_model(
    model: nn.Module,
    train_features: torch.Tensor,
    train_targets: torch.Tensor,
    train_config: dict,
) -> tuple[nn.Module, list[float]]:
    dataset = TensorDataset(train_features, train_targets)
    loader = DataLoader(dataset, batch_size=train_config["batch_size"], shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=train_config["learning_rate"])
    loss_fn = nn.MSELoss()
    losses: list[float] = []

    model.train()
    for _ in range(train_config["epochs"]):
        epoch_loss = 0.0
        for batch_features, batch_targets in loader:
            optimizer.zero_grad()
            predictions = model(batch_features)
            loss = loss_fn(predictions, batch_targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        losses.append(epoch_loss / len(loader))

    return model, losses


def ensure_datasets() -> None:
    if not DATA_CONFIG["train_path"].exists() or not DATA_CONFIG["test_path"].exists():
        generate_data()


def run_training(train_config: dict, persist_artifacts: bool = True) -> dict:
    ensure_datasets()

    train_df = load_dataframe(DATA_CONFIG["train_path"])
    test_df = load_dataframe(DATA_CONFIG["test_path"])

    train_features, train_targets = dataframe_to_tensors(train_df)
    test_features, test_targets = dataframe_to_tensors(test_df)

    metrics: dict = {}
    method = train_config["method"]

    if method == "formula":
        predictions = formula_baseline(test_features)
        metrics["method"] = "formula"
        metrics["test_metrics"] = compute_metrics(predictions, test_targets)
        losses: list[float] = []
    elif method == "linear":
        model = nn.Linear(MODEL_CONFIG["input_size"], MODEL_CONFIG["output_size"])
        model, losses = train_torch_model(model, train_features, train_targets, train_config)
        model.eval()
        with torch.no_grad():
            predictions = model(test_features)
        metrics["method"] = "linear"
        metrics["model_config"] = {
            "input_size": MODEL_CONFIG["input_size"],
            "hidden_layers": [],
            "output_size": MODEL_CONFIG["output_size"],
            "activation": "none",
        }
        metrics["train_config"] = {
            key: value for key, value in train_config.items() if key not in {"model_path", "metrics_path"}
        }
        metrics["test_metrics"] = compute_metrics(predictions, test_targets)
        metrics["losses"] = losses

        if persist_artifacts:
            ensure_parent(train_config["model_path"])
            torch.save(model.state_dict(), train_config["model_path"])
    elif method == "mlp":
        model, losses = train_torch_model(build_model(), train_features, train_targets, train_config)
        model.eval()
        with torch.no_grad():
            predictions = model(test_features)
        metrics["method"] = "mlp"
        metrics["model_config"] = MODEL_CONFIG
        metrics["train_config"] = {
            key: value for key, value in train_config.items() if key not in {"model_path", "metrics_path"}
        }
        metrics["test_metrics"] = compute_metrics(predictions, test_targets)
        metrics["losses"] = losses

        if persist_artifacts:
            ensure_parent(train_config["model_path"])
            torch.save(model.state_dict(), train_config["model_path"])
    else:
        raise ValueError(f"Unsupported method: {method}")

    metrics["visualization_paths"] = {key: str(value) for key, value in VISUALIZATION_CONFIG.items()}
    metrics["prediction_preview"] = [
        {
            "true": float(test_targets[index].item()),
            "pred": float(predictions[index].item()),
            "abs_error": float(torch.abs(predictions[index] - test_targets[index]).item()),
        }
        for index in range(min(10, len(test_targets)))
    ]

    if persist_artifacts:
        save_json(train_config["metrics_path"], metrics)
        print(f"metrics saved to {train_config['metrics_path']}")
        if method in {"mlp", "linear"}:
            print(f"model saved to {train_config['model_path']}")
            print(f"final loss: {losses[-1]:.6f}")
        print(metrics["test_metrics"])

    return metrics


def main() -> None:
    run_training(TRAIN_CONFIG)


if __name__ == "__main__":
    main()
