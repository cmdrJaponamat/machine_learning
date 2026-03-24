import argparse

import torch
from torch import nn

from config import TRAIN_CONFIG
from distance_nn.model import DistanceMLP
from distance_nn.utils import apply_normalization, exact_distance, load_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict distance between two 3D points.")
    parser.add_argument("--point1", nargs=3, type=float, required=True)
    parser.add_argument("--point2", nargs=3, type=float, required=True)
    return parser


def load_model() -> tuple[nn.Module, dict]:
    metrics = load_json(TRAIN_CONFIG["metrics_path"])
    model_config = metrics.get("model_config", {})
    model_type = metrics.get("model_type", metrics.get("method"))
    if model_type == "formula":
        raise RuntimeError("Для метода formula отдельная модель не сохраняется. Переключи method на linear или mlp.")
    if model_type == "linear":
        model = nn.Linear(model_config["input_size"], model_config["output_size"])
    else:
        model = DistanceMLP(
            input_size=model_config["input_size"],
            hidden_layers=model_config["hidden_layers"],
            output_size=model_config["output_size"],
            activation=model_config["activation"],
        )
    state_dict = torch.load(TRAIN_CONFIG["model_path"], map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model, metrics


def main() -> None:
    args = build_parser().parse_args()
    features = torch.tensor([args.point1 + args.point2], dtype=torch.float32)
    model, metrics = load_model()
    normalization = metrics.get("normalization", {})
    if normalization.get("enabled") and normalization.get("stats"):
        mean = torch.tensor([normalization["stats"]["mean"]], dtype=torch.float32)
        std = torch.tensor([normalization["stats"]["std"]], dtype=torch.float32)
        features = apply_normalization(features, mean, std)
    with torch.no_grad():
        prediction = model(features).item()
    exact = exact_distance(args.point1, args.point2)
    print(f"predicted distance: {prediction:.6f}")
    print(f"exact distance: {exact:.6f}")
    print(f"absolute error: {abs(prediction - exact):.6f}")


if __name__ == "__main__":
    main()
