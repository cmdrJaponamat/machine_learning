import json
import math
from pathlib import Path

import pandas as pd
import torch


FEATURE_COLUMNS = ["x1", "y1", "z1", "x2", "y2", "z2"]
TARGET_COLUMN = "distance"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_dataframe(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def dataframe_to_tensors(df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.tensor(df[FEATURE_COLUMNS].values, dtype=torch.float32)
    targets = torch.tensor(df[[TARGET_COLUMN]].values, dtype=torch.float32)
    return features, targets


def save_json(path: Path, payload: dict) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def exact_distance(point1: list[float], point2: list[float]) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(point1, point2)))


def fit_normalization(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = features.mean(dim=0, keepdim=True)
    std = features.std(dim=0, keepdim=True, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    return mean, std


def apply_normalization(features: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (features - mean) / std
