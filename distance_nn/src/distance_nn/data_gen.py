import math
from pathlib import Path

import pandas as pd
import torch

from config import DATA_CONFIG
from distance_nn.utils import FEATURE_COLUMNS, TARGET_COLUMN, ensure_parent


def generate_dataset(samples: int, coord_min: float, coord_max: float, seed: int) -> pd.DataFrame:
    generator = torch.Generator().manual_seed(seed)
    coords = torch.empty((samples, 6), dtype=torch.float32).uniform_(
        coord_min,
        coord_max,
        generator=generator,
    )
    diffs = coords[:, :3] - coords[:, 3:]
    distances = torch.sqrt(torch.sum(diffs * diffs, dim=1))

    frame = pd.DataFrame(coords.numpy(), columns=FEATURE_COLUMNS)
    frame[TARGET_COLUMN] = distances.numpy()
    return frame


def save_dataset(frame: pd.DataFrame, path: Path) -> None:
    ensure_parent(path)
    frame.to_csv(path, index=False)


def main() -> None:
    train_df = generate_dataset(
        samples=DATA_CONFIG["train_samples"],
        coord_min=DATA_CONFIG["coord_min"],
        coord_max=DATA_CONFIG["coord_max"],
        seed=DATA_CONFIG["seed"],
    )
    test_df = generate_dataset(
        samples=DATA_CONFIG["test_samples"],
        coord_min=DATA_CONFIG["coord_min"],
        coord_max=DATA_CONFIG["coord_max"],
        seed=DATA_CONFIG["seed"] + 1,
    )

    save_dataset(train_df, DATA_CONFIG["train_path"])
    save_dataset(test_df, DATA_CONFIG["test_path"])

    print(f"train dataset saved to {DATA_CONFIG['train_path']}")
    print(f"test dataset saved to {DATA_CONFIG['test_path']}")
    print(f"sample exact distance: {math.sqrt(1**2 + 2**2 + 2**2):.3f}")


if __name__ == "__main__":
    main()
