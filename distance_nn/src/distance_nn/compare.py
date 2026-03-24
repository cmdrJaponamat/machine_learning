import json
from copy import deepcopy

from config import TRAIN_CONFIG
from distance_nn.train import run_training


def main() -> None:
    base_config = deepcopy(TRAIN_CONFIG)
    results: dict[str, dict] = {}

    for method in ("formula", "linear", "mlp"):
        current_config = deepcopy(base_config)
        current_config["method"] = method
        metrics = run_training(current_config, persist_artifacts=(method != "formula"))
        results[method] = metrics["test_metrics"]

    print("Сравнение методов:")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
