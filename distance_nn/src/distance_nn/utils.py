import json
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
