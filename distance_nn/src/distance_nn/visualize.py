import matplotlib.pyplot as plt
import torch
from torch import nn

from config import DATA_CONFIG, TRAIN_CONFIG, VISUALIZATION_CONFIG
from distance_nn.evaluate import compute_metrics
from distance_nn.model import DistanceMLP
from distance_nn.utils import dataframe_to_tensors, ensure_parent, load_dataframe, load_json


def load_trained_model() -> nn.Module:
    metrics = load_json(TRAIN_CONFIG["metrics_path"])
    model_config = metrics.get("model_config", {})
    model_type = metrics.get("model_type", metrics.get("method"))
    if model_type == "linear":
        model = nn.Linear(
            model_config.get("input_size", 6),
            model_config.get("output_size", 1),
        )
    else:
        model = DistanceMLP(
            input_size=model_config.get("input_size", 6),
            hidden_layers=model_config.get("hidden_layers", [32, 32]),
            output_size=model_config.get("output_size", 1),
            activation=model_config.get("activation", "relu"),
        )
    state_dict = torch.load(TRAIN_CONFIG["model_path"], map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def main() -> None:
    metrics = load_json(TRAIN_CONFIG["metrics_path"])
    model_type = metrics.get("model_type", metrics.get("method"))
    if model_type == "formula":
        print("Для метода formula графики не нужны: это точное вычисление по формуле.")
        return

    test_df = load_dataframe(DATA_CONFIG["test_path"])
    test_features, test_targets = dataframe_to_tensors(test_df)

    model = load_trained_model()
    with torch.no_grad():
        predictions = model(test_features)

    scalar_true = test_targets.squeeze(1).numpy()
    scalar_pred = predictions.squeeze(1).numpy()
    errors = abs(scalar_pred - scalar_true)

    for path in VISUALIZATION_CONFIG.values():
        ensure_parent(path)

    plt.figure(figsize=(7, 7))
    plt.scatter(scalar_true, scalar_pred, alpha=0.5, s=12)
    min_value = min(scalar_true.min(), scalar_pred.min())
    max_value = max(scalar_true.max(), scalar_pred.max())
    plt.plot([min_value, max_value], [min_value, max_value], color="red")
    plt.xlabel("Истинное расстояние")
    plt.ylabel("Предсказанное расстояние")
    plt.title("Истинное значение vs предсказание")
    plt.tight_layout()
    plt.savefig(VISUALIZATION_CONFIG["scatter_path"])
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(errors, bins=30)
    plt.xlabel("Абсолютная ошибка")
    plt.ylabel("Количество примеров")
    plt.title("Гистограмма ошибок")
    plt.tight_layout()
    plt.savefig(VISUALIZATION_CONFIG["hist_path"])
    plt.close()

    losses = metrics.get("losses", [])
    if losses:
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(losses) + 1), losses)
        plt.xlabel("Эпоха")
        plt.ylabel("Loss")
        plt.title("Кривая обучения")
        plt.tight_layout()
        plt.savefig(VISUALIZATION_CONFIG["loss_path"])
        plt.close()

    print("plots saved:")
    for path in VISUALIZATION_CONFIG.values():
        print(path)
    print(compute_metrics(predictions, test_targets))


if __name__ == "__main__":
    main()
