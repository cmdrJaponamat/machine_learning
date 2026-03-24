import argparse

import torch
from torch import nn

from config import TRAIN_CONFIG
from distance_nn.model import DistanceMLP
from distance_nn.utils import load_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict distance between two 3D points.")
    parser.add_argument("--point1", nargs=3, type=float, required=True)
    parser.add_argument("--point2", nargs=3, type=float, required=True)
    return parser


def load_model() -> nn.Module:
    metrics = load_json(TRAIN_CONFIG["metrics_path"])
    model_config = metrics.get("model_config", {})
    method = metrics.get("method")
    if method == "formula":
        raise RuntimeError("Для метода formula отдельная модель не сохраняется. Переключи method на linear или mlp.")
    if method == "linear":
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
    return model


def main() -> None:
    args = build_parser().parse_args()
    features = torch.tensor([args.point1 + args.point2], dtype=torch.float32)
    model = load_model()
    with torch.no_grad():
        prediction = model(features).item()
    print(f"predicted distance: {prediction:.6f}")


if __name__ == "__main__":
    main()
