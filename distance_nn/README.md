# distance_nn

Простой учебный проект на `torch`, который приближает расстояние между двумя точками в 3D.

## Что внутри

- `config.py` — все основные настройки в одном месте.
- `src/distance_nn/data_gen.py` — генерация обучающих и тестовых данных.
- `src/distance_nn/model.py` — MLP с настраиваемыми скрытыми слоями.
- `src/distance_nn/train.py` — обучение и сравнение методов.
- `src/distance_nn/predict.py` — ручной прогноз для двух точек.
- `src/distance_nn/visualize.py` — графики точности модели.

## Установка

```bash
cd distance_nn
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Быстрый запуск

```bash
python -m distance_nn.data_gen
python -m distance_nn.train
python -m distance_nn.compare
python -m distance_nn.demo
python -m distance_nn.predict --point1 0 0 0 --point2 1 2 2
python -m distance_nn.visualize
uvicorn distance_nn.web_app:app --reload
```

## Что можно менять

В `config.py` можно менять:

- метод обучения: `formula`, `linear`, `mlp`;
- число скрытых слоев;
- размер каждого слоя;
- функцию активации;
- число эпох;
- размер батча;
- скорость обучения;
- размер датасета.

## Визуализация

После обучения будут строиться графики:

- предсказание против истинного значения;
- гистограмма абсолютной ошибки;
- кривая ошибки по эпохам.

## Методы

- `formula` — точное вычисление по формуле Евклидова расстояния.
- `linear` — линейная модель на `torch`, полезна как слабый baseline.
- `mlp` — полносвязная нейросеть с настраиваемыми скрытыми слоями.
