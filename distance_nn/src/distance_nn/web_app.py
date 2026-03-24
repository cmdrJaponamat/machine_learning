from copy import deepcopy
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import DATA_CONFIG, MODEL_CONFIG, TRAIN_CONFIG
from distance_nn.predict import load_model
from distance_nn.train import run_training
from distance_nn.utils import apply_normalization, exact_distance


BASE_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = BASE_DIR / "web"

app = FastAPI(title="Distance NN Web")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
JOB_STORE: dict[str, dict] = {}
JOB_LOCK = Lock()


class TrainRequest(BaseModel):
    model_type: str = "mlp"
    optimizer: str = "adam"
    momentum: float = 0.0
    epochs: int = 200
    learning_rate: float = 0.001
    batch_size: int = 64
    hidden_layers: list[int] = Field(default_factory=lambda: [32, 32])
    activation: str = "relu"
    train_samples: int = 5000
    test_samples: int = 1000
    coord_min: float = -10.0
    coord_max: float = 10.0
    regenerate_data: bool = True
    normalize_features: bool = False


class PredictRequest(BaseModel):
    point1: list[float]
    point2: list[float]


def set_job(job_id: str, payload: dict) -> None:
    with JOB_LOCK:
        if job_id not in JOB_STORE:
            JOB_STORE[job_id] = {}
        JOB_STORE[job_id].update(payload)


def run_job(job_id: str, payload: TrainRequest) -> None:
    try:
        train_config, model_config, data_config = build_configs(payload)

        def on_progress(epoch: int, total_epochs: int, loss: float) -> None:
            set_job(
                job_id,
                {
                    "status": "running",
                    "progress": int((epoch / total_epochs) * 100),
                    "current_epoch": epoch,
                    "total_epochs": total_epochs,
                    "current_loss": loss,
                },
            )

        set_job(
            job_id,
            {
                "status": "running",
                "progress": 0,
                "current_epoch": 0,
                "total_epochs": train_config["epochs"],
                "current_loss": None,
            },
        )
        result = run_training(
            train_config=train_config,
            model_config=model_config,
            data_config=data_config,
            persist_artifacts=True,
            regenerate_data=payload.regenerate_data,
            progress_callback=on_progress,
        )
        set_job(job_id, {"status": "done", "progress": 100, "result": result})
    except Exception as exc:
        set_job(job_id, {"status": "error", "error": str(exc)})


def build_configs(payload: TrainRequest) -> tuple[dict, dict, dict]:
    train_config = deepcopy(TRAIN_CONFIG)
    train_config["model_type"] = payload.model_type
    train_config["optimizer"] = payload.optimizer
    train_config["momentum"] = payload.momentum
    train_config["epochs"] = payload.epochs
    train_config["learning_rate"] = payload.learning_rate
    train_config["batch_size"] = payload.batch_size
    train_config["normalize_features"] = payload.normalize_features

    model_config = deepcopy(MODEL_CONFIG)
    model_config["hidden_layers"] = payload.hidden_layers if payload.model_type == "mlp" else []
    model_config["activation"] = payload.activation

    data_config = deepcopy(DATA_CONFIG)
    data_config["train_samples"] = payload.train_samples
    data_config["test_samples"] = payload.test_samples
    data_config["coord_min"] = payload.coord_min
    data_config["coord_max"] = payload.coord_max
    return train_config, model_config, data_config


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/theory")
def theory() -> FileResponse:
    return FileResponse(STATIC_DIR / "theory.html")


@app.get("/api/defaults")
def defaults() -> dict:
    return {
        "train_config": {
            "model_type": TRAIN_CONFIG.get("model_type", "mlp"),
            "optimizer": TRAIN_CONFIG.get("optimizer", "adam"),
            "momentum": TRAIN_CONFIG.get("momentum", 0.0),
            "epochs": TRAIN_CONFIG["epochs"],
            "learning_rate": TRAIN_CONFIG["learning_rate"],
            "batch_size": TRAIN_CONFIG["batch_size"],
            "normalize_features": False,
        },
        "model_config": {
            "hidden_layers": MODEL_CONFIG["hidden_layers"],
            "activation": MODEL_CONFIG["activation"],
        },
        "data_config": {
            "train_samples": DATA_CONFIG["train_samples"],
            "test_samples": DATA_CONFIG["test_samples"],
            "coord_min": DATA_CONFIG["coord_min"],
            "coord_max": DATA_CONFIG["coord_max"],
        },
    }


@app.post("/api/train")
def train_endpoint(payload: TrainRequest) -> dict:
    job_id = str(uuid4())
    set_job(job_id, {"status": "queued", "progress": 0})
    thread = Thread(target=run_job, args=(job_id, payload), daemon=True)
    thread.start()
    return {"job_id": job_id}


@app.get("/api/train-status/{job_id}")
def train_status(job_id: str) -> dict:
    with JOB_LOCK:
        job = JOB_STORE.get(job_id)
    if job is None:
        return {"status": "not_found", "error": "job not found"}
    return job


@app.post("/api/compare")
def compare_endpoint(payload: TrainRequest) -> dict:
    _, _, data_config = build_configs(payload)
    results: dict[str, dict] = {}

    for method in ("formula", "linear", "mlp"):
        method_payload = payload.model_copy(update={"model_type": method})
        train_config, model_config, current_data_config = build_configs(method_payload)
        metrics = run_training(
            train_config=train_config,
            model_config=model_config,
            data_config=current_data_config,
            persist_artifacts=(method == "mlp"),
            regenerate_data=payload.regenerate_data and method == "formula",
        )
        results[method] = metrics["test_metrics"]

    return {
        "results": results,
        "data_config": {
            "train_samples": data_config["train_samples"],
            "test_samples": data_config["test_samples"],
            "coord_min": data_config["coord_min"],
            "coord_max": data_config["coord_max"],
        },
    }


@app.post("/api/compare-normalization")
def compare_normalization_endpoint(payload: TrainRequest) -> dict:
    results: dict[str, dict] = {}

    for normalize_features in (False, True):
        variant_payload = payload.model_copy(update={"normalize_features": normalize_features})
        train_config, model_config, data_config = build_configs(variant_payload)
        metrics = run_training(
            train_config=train_config,
            model_config=model_config,
            data_config=data_config,
            persist_artifacts=normalize_features,
            regenerate_data=payload.regenerate_data and not normalize_features,
        )
        label = "with_normalization" if normalize_features else "without_normalization"
        results[label] = metrics["test_metrics"]

    return {
        "results": results,
        "model_type": payload.model_type,
    }


@app.post("/api/compare-optimizers")
def compare_optimizers_endpoint(payload: TrainRequest) -> dict:
    results: dict[str, dict] = {}
    for optimizer in ("sgd", "adam", "rmsprop"):
        optimizer_payload = payload.model_copy(
            update={
                "optimizer": optimizer,
                "momentum": payload.momentum if optimizer == "sgd" else 0.0,
            }
        )
        train_config, model_config, data_config = build_configs(optimizer_payload)
        metrics = run_training(
            train_config=train_config,
            model_config=model_config,
            data_config=data_config,
            persist_artifacts=(optimizer == payload.optimizer),
            regenerate_data=payload.regenerate_data and optimizer == "sgd",
        )
        results[optimizer] = metrics["test_metrics"]

    return {
        "results": results,
        "model_type": payload.model_type,
    }


@app.post("/api/predict")
def predict_endpoint(payload: PredictRequest) -> dict:
    if len(payload.point1) != 3 or len(payload.point2) != 3:
        return {"error": "Нужно передать ровно три координаты для каждой точки."}

    import torch

    features = torch.tensor([payload.point1 + payload.point2], dtype=torch.float32)
    try:
        model, metrics = load_model()
    except Exception as exc:
        return {"error": str(exc)}
    normalization = metrics.get("normalization", {})
    if normalization.get("enabled") and normalization.get("stats"):
        mean = torch.tensor([normalization["stats"]["mean"]], dtype=torch.float32)
        std = torch.tensor([normalization["stats"]["std"]], dtype=torch.float32)
        features = apply_normalization(features, mean, std)
    with torch.no_grad():
        prediction = model(features).item()
    exact = exact_distance(payload.point1, payload.point2)
    return {
        "prediction": prediction,
        "exact_distance": exact,
        "absolute_error": abs(prediction - exact),
    }
