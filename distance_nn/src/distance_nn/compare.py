import json
from copy import deepcopy

from config import TRAIN_CONFIG
from distance_nn.train import run_training


def main() -> None:
    base_config = deepcopy(TRAIN_CONFIG)
    base_config.setdefault("model_type", "mlp")
    base_config.setdefault("optimizer", "adam")
    results: dict[str, dict] = {}

    for model_type in ("formula", "linear", "mlp"):
        current_config = deepcopy(base_config)
        current_config["model_type"] = model_type
        metrics = run_training(current_config, persist_artifacts=(model_type != "formula"))
        results[model_type] = metrics["test_metrics"]

    print("Сравнение методов:")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
