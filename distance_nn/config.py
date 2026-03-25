from pathlib import Path


def normalize_path(path: Path) -> Path:
    text = str(path)
    if text.startswith("/home/home/"):
        return Path(text.replace("/home/home/", "/home/", 1))
    return path


PROJECT_DIR = normalize_path(Path(__file__).resolve().parent)
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"

DATA_CONFIG = {
    "train_samples": 5000,
    "test_samples": 1000,
    "coord_min": -10.0,
    "coord_max": 10.0,
    "seed": 42,
    "train_path": DATA_DIR / "train.csv",
    "test_path": DATA_DIR / "test.csv",
}

MODEL_CONFIG = {
    "input_size": 6,
    "hidden_layers": [32, 32],
    "output_size": 1,
    "activation": "relu",
}

TRAIN_CONFIG = {
    "epochs": 200,
    "learning_rate": 0.001,
    "batch_size": 64,
    "model_type": "mlp",
    "optimizer": "adam",
    "momentum": 0.0,
    "normalize_features": False,
    "model_path": OUTPUT_DIR / "model.pt",
    "metrics_path": OUTPUT_DIR / "metrics.json",
}

VISUALIZATION_CONFIG = {
    "scatter_path": PLOTS_DIR / "true_vs_pred.png",
    "hist_path": PLOTS_DIR / "error_histogram.png",
    "loss_path": PLOTS_DIR / "loss_curve.png",
}
