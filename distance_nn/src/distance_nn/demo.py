from copy import deepcopy

from config import DATA_CONFIG, TRAIN_CONFIG
from distance_nn.compare import main as compare_main
from distance_nn.train import run_training


def print_preview(preview: list[dict]) -> None:
    print()
    print("Примеры предсказаний:")
    print(f"{'№':>2} | {'Истина':>10} | {'Прогноз':>10} | {'Ошибка':>10}")
    print("-" * 43)
    for index, row in enumerate(preview, start=1):
        print(
            f"{index:>2} | "
            f"{row['true']:>10.4f} | "
            f"{row['pred']:>10.4f} | "
            f"{row['abs_error']:>10.4f}"
        )


def main() -> None:
    print("=== Сравнение методов ===")
    compare_main()

    print()
    print("=== Текущая модель из config.py ===")
    current_config = deepcopy(TRAIN_CONFIG)
    metrics = run_training(current_config, persist_artifacts=True)
    print()
    print(f"Тип модели: {metrics['model_type']}")
    print(f"Размер train: {DATA_CONFIG['train_samples']}")
    print(f"Размер test: {DATA_CONFIG['test_samples']}")
    print(f"MAE: {metrics['test_metrics']['mae']:.6f}")
    print(f"RMSE: {metrics['test_metrics']['rmse']:.6f}")
    print_preview(metrics["prediction_preview"][:5])


if __name__ == "__main__":
    main()
