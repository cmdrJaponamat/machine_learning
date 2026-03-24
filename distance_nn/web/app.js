const form = document.getElementById("train-form");
const predictForm = document.getElementById("predict-form");
const statusEl = document.getElementById("status");
const predictResultEl = document.getElementById("predict-result");
const metricsEl = document.getElementById("metrics");
const previewBody = document.getElementById("preview-body");
const compareResultsEl = document.getElementById("compare-results");
const normalizationResultsEl = document.getElementById("normalization-results");
const optimizerResultsEl = document.getElementById("optimizer-results");
const progressBar = document.getElementById("progress-bar");
const progressValue = document.getElementById("progress-value");
const progressLabel = document.getElementById("progress-label");

const lossChart = document.getElementById("loss-chart");
const scatterChart = document.getElementById("scatter-chart");
const errorChart = document.getElementById("error-chart");
const modelTypeSelect = document.getElementById("model_type");
const optimizerSelect = document.getElementById("optimizer");
const hiddenLayersInput = document.getElementById("hidden_layers");
const activationSelect = document.getElementById("activation");
const presetSelect = document.getElementById("preset");
const compareButton = document.getElementById("compare-button");
const compareNormalizationButton = document.getElementById("compare-normalization-button");
const compareOptimizersButton = document.getElementById("compare-optimizers-button");
let activeJobPoll = null;
let lastChartData = null;

function themeColor(name, fallback) {
  const value = getComputedStyle(document.body).getPropertyValue(name).trim();
  return value || fallback;
}

const presets = {
  linear_reference: {
    model_type: "linear",
    optimizer: "adam",
    momentum: "0.0",
    hidden_layers: "32,32",
    activation: "relu",
    epochs: 80,
    batch_size: 64,
    learning_rate: 0.001,
    train_samples: 2000,
    test_samples: 500,
    normalize_features: "false",
  },
  mlp_intro: {
    model_type: "mlp",
    optimizer: "adam",
    momentum: "0.0",
    hidden_layers: "16,16",
    activation: "relu",
    epochs: 40,
    batch_size: 64,
    learning_rate: 0.001,
    train_samples: 1200,
    test_samples: 300,
    normalize_features: "false",
  },
  mlp_balanced: {
    model_type: "mlp",
    optimizer: "adam",
    momentum: "0.0",
    hidden_layers: "32,32",
    activation: "relu",
    epochs: 120,
    batch_size: 64,
    learning_rate: 0.001,
    train_samples: 3000,
    test_samples: 700,
    normalize_features: "false",
  },
  mlp_refined: {
    model_type: "mlp",
    optimizer: "adam",
    momentum: "0.0",
    hidden_layers: "64,64,32",
    activation: "relu",
    epochs: 180,
    batch_size: 64,
    learning_rate: 0.001,
    train_samples: 4500,
    test_samples: 900,
    normalize_features: "true",
  },
  mlp_high_accuracy: {
    model_type: "mlp",
    optimizer: "adam",
    momentum: "0.0",
    hidden_layers: "128,64,32",
    activation: "relu",
    epochs: 260,
    batch_size: 64,
    learning_rate: 0.0008,
    train_samples: 7000,
    test_samples: 1400,
    normalize_features: "true",
  },
};

function parseLayers(raw) {
  return raw
    .split(",")
    .map((value) => Number(value.trim()))
    .filter((value) => Number.isFinite(value) && value > 0);
}

function setFieldValue(id, value) {
  document.getElementById(id).value = value;
}

function setProgress(percent, label = "Прогресс обучения") {
  const normalized = Math.max(0, Math.min(100, percent));
  progressBar.style.width = `${normalized}%`;
  progressValue.textContent = `${normalized}%`;
  progressLabel.textContent = label;
}

function svgClear(svg) {
  while (svg.firstChild) {
    svg.removeChild(svg.firstChild);
  }
}

function svgEl(name, attrs = {}) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", name);
  Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, value));
  return element;
}

function addText(svg, x, y, text, className = "chart-label", anchor = "start") {
  const label = svgEl("text", { x, y, class: className, "text-anchor": anchor });
  label.textContent = text;
  svg.appendChild(label);
}

function drawAxes(svg, xLabel, yLabel) {
  const left = 52;
  const right = 488;
  const top = 24;
  const bottom = 232;
  const gridColor = themeColor("--chart-grid", "#e3d8ca");
  const axisColor = themeColor("--chart-axis", "#8a7765");

  for (let index = 0; index < 5; index += 1) {
    const y = top + ((bottom - top) * index) / 4;
    svg.appendChild(svgEl("line", {
      x1: left,
      y1: y,
      x2: right,
      y2: y,
      stroke: gridColor,
      "stroke-width": 1,
    }));
  }

  svg.appendChild(svgEl("line", { x1: left, y1: top, x2: left, y2: bottom, stroke: axisColor, "stroke-width": 1.5 }));
  svg.appendChild(svgEl("line", { x1: left, y1: bottom, x2: right, y2: bottom, stroke: axisColor, "stroke-width": 1.5 }));

  addText(svg, (left + right) / 2, 266, xLabel, "chart-label", "middle");
  addText(svg, 18, (top + bottom) / 2, yLabel, "chart-label", "middle");
  svg.lastChild.setAttribute("transform", `rotate(-90 18 ${(top + bottom) / 2})`);

  return { left, right, top, bottom };
}

function drawMessage(svg, message) {
  svgClear(svg);
  svg.appendChild(svgEl("rect", { x: 0, y: 0, width: 520, height: 280, rx: 18, fill: "transparent" }));
  const text = svgEl("text", { x: 260, y: 145, "text-anchor": "middle", fill: themeColor("--chart-empty", "#67717f"), "font-size": 16 });
  text.textContent = message;
  svg.appendChild(text);
}

function formatNumber(value) {
  if (value >= 100) return value.toFixed(0);
  if (value >= 10) return value.toFixed(1);
  return value.toFixed(2);
}

function drawLineChart(svg, values) {
  svgClear(svg);
  if (!values || values.length === 0) {
    drawMessage(svg, "Для этого метода нет кривой обучения.");
    return;
  }

  addText(svg, 260, 16, "Ошибка на обучении по эпохам", "chart-title", "middle");
  const { left, right, top, bottom } = drawAxes(svg, "Эпоха", "Loss");
  const maxValue = Math.max(...values);
  const minValue = Math.min(...values);
  const range = maxValue - minValue || 1;
  const points = values.map((value, index) => {
    const x = left + ((right - left) * index) / Math.max(values.length - 1, 1);
    const y = bottom - ((value - minValue) / range) * (bottom - top);
    return `${x},${y}`;
  });

  addText(svg, left - 6, top + 4, formatNumber(maxValue), "chart-label", "end");
  addText(svg, left - 6, bottom + 4, formatNumber(minValue), "chart-label", "end");
  addText(svg, left, bottom + 20, "1");
  addText(svg, right, bottom + 20, String(values.length), "chart-label", "end");

  svg.appendChild(svgEl("polyline", {
    fill: "none",
    stroke: themeColor("--chart-line", "#c6532f"),
    "stroke-width": 3,
    points: points.join(" "),
  }));
}

function drawScatterChart(svg, values) {
  svgClear(svg);
  if (!values || values.length === 0) {
    drawMessage(svg, "Нет данных для scatter-графика.");
    return;
  }

  addText(svg, 260, 16, "Сравнение истины и прогноза", "chart-title", "middle");
  const { left, right, top, bottom } = drawAxes(svg, "Истинное расстояние", "Предсказанное расстояние");
  const maxValue = Math.max(...values.flatMap((item) => [item.true, item.pred])) || 1;
  const width = right - left;
  const height = bottom - top;

  svg.appendChild(svgEl("line", {
    x1: left,
    y1: bottom,
    x2: right,
    y2: top,
    stroke: themeColor("--chart-guide", "#1b7f5a"),
    "stroke-width": 2,
    "stroke-dasharray": "6 6",
  }));

  addText(svg, left - 6, top + 4, formatNumber(maxValue), "chart-label", "end");
  addText(svg, left - 6, bottom + 4, "0", "chart-label", "end");
  addText(svg, left, bottom + 20, "0");
  addText(svg, right, bottom + 20, formatNumber(maxValue), "chart-label", "end");

  values.forEach((item) => {
    svg.appendChild(svgEl("circle", {
      cx: left + (item.true / maxValue) * width,
      cy: bottom - (item.pred / maxValue) * height,
      r: 2.4,
      fill: themeColor("--chart-dot", "#c6532f"),
      opacity: 0.52,
    }));
  });
}

function drawHistogram(svg, errors) {
  svgClear(svg);
  if (!errors || errors.length === 0) {
    drawMessage(svg, "Нет данных для гистограммы ошибок.");
    return;
  }

  addText(svg, 260, 16, "Распределение абсолютной ошибки", "chart-title", "middle");
  const { left, right, top, bottom } = drawAxes(svg, "Ошибка", "Частота");
  const bins = 12;
  const maxError = Math.max(...errors) || 1;
  const counts = new Array(bins).fill(0);

  errors.forEach((error) => {
    const index = Math.min(Math.floor((error / maxError) * bins), bins - 1);
    counts[index] += 1;
  });

  const maxCount = Math.max(...counts) || 1;
  const barWidth = (right - left - 12) / bins;
  addText(svg, left - 6, top + 4, String(maxCount), "chart-label", "end");
  addText(svg, left - 6, bottom + 4, "0", "chart-label", "end");
  addText(svg, left, bottom + 20, "0");
  addText(svg, right, bottom + 20, formatNumber(maxError), "chart-label", "end");

  counts.forEach((count, index) => {
    const height = (count / maxCount) * (bottom - top - 14);
    const x = left + 8 + index * barWidth;
    const y = bottom - height;
    svg.appendChild(svgEl("rect", {
      x,
      y,
      width: barWidth - 6,
      height,
      rx: 8,
      fill: themeColor("--chart-line", "#d67a59"),
      opacity: 0.85,
    }));
  });
}

function redrawCharts() {
  if (!lastChartData) {
    seedCharts();
    return;
  }
  drawLineChart(lossChart, lastChartData.losses);
  drawScatterChart(scatterChart, lastChartData.scatter);
  drawHistogram(errorChart, lastChartData.errors);
}

function renderMetrics(metrics) {
  metricsEl.innerHTML = "";
  const items = [
    ["MAE", metrics.mae, "Средняя абсолютная ошибка. Самая понятная метрика для объяснения."],
    ["MSE", metrics.mse, "Средний квадрат ошибки. Сильнее наказывает большие промахи."],
    ["RMSE", metrics.rmse, "Ошибка в тех же единицах, что и расстояние. Удобно сравнивать с MAE."],
    ["Max Abs Error", metrics.max_abs_error, "Самый большой промах модели на тестовой выборке."],
  ];

  items.forEach(([label, value, description]) => {
    const card = document.createElement("div");
    card.className = "metric-card";
    card.innerHTML = `<span>${label}</span><strong>${Number(value).toFixed(4)}</strong><small>${description}</small>`;
    metricsEl.appendChild(card);
  });
}

function renderPreview(rows) {
  previewBody.innerHTML = "";
  const fragment = document.createDocumentFragment();
  rows.forEach((row, index) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${index + 1}</td>
      <td>${row.true.toFixed(4)}</td>
      <td>${row.pred.toFixed(4)}</td>
      <td>${row.abs_error.toFixed(4)}</td>
    `;
    fragment.appendChild(tr);
  });
  previewBody.appendChild(fragment);
}

function renderCompareResults(results) {
  compareResultsEl.innerHTML = "";
  const order = ["formula", "linear", "mlp"];
  order.forEach((method) => {
    const metrics = results[method];
    const card = document.createElement("article");
    card.className = "compare-card";
    card.innerHTML = `
      <h3>${method}</h3>
      <p>MAE: <strong>${metrics.mae.toFixed(4)}</strong></p>
      <p>RMSE: <strong>${metrics.rmse.toFixed(4)}</strong></p>
      <p>Макс. ошибка: <strong>${metrics.max_abs_error.toFixed(4)}</strong></p>
    `;
    compareResultsEl.appendChild(card);
  });
}

function renderNormalizationResults(results) {
  normalizationResultsEl.innerHTML = "";
  const items = [
    ["without_normalization", "Без нормализации"],
    ["with_normalization", "С нормализацией"],
  ];
  items.forEach(([key, title]) => {
    const metrics = results[key];
    const card = document.createElement("article");
    card.className = "compare-card";
    card.innerHTML = `
      <h3>${title}</h3>
      <p>MAE: <strong>${metrics.mae.toFixed(4)}</strong></p>
      <p>RMSE: <strong>${metrics.rmse.toFixed(4)}</strong></p>
      <p>Макс. ошибка: <strong>${metrics.max_abs_error.toFixed(4)}</strong></p>
    `;
    normalizationResultsEl.appendChild(card);
  });
}

function renderOptimizerResults(results) {
  optimizerResultsEl.innerHTML = "";
  const items = [
    ["sgd", "SGD"],
    ["adam", "Adam"],
    ["rmsprop", "RMSprop"],
  ];
  items.forEach(([key, title]) => {
    const metrics = results[key];
    const card = document.createElement("article");
    card.className = "compare-card";
    card.innerHTML = `
      <h3>${title}</h3>
      <p>MAE: <strong>${metrics.mae.toFixed(4)}</strong></p>
      <p>RMSE: <strong>${metrics.rmse.toFixed(4)}</strong></p>
      <p>Макс. ошибка: <strong>${metrics.max_abs_error.toFixed(4)}</strong></p>
    `;
    optimizerResultsEl.appendChild(card);
  });
}

function toggleMlpFields() {
  const isMlp = modelTypeSelect.value === "mlp";
  hiddenLayersInput.disabled = !isMlp;
  activationSelect.disabled = !isMlp;
  optimizerSelect.disabled = modelTypeSelect.value === "formula";
  document.getElementById("momentum").disabled = optimizerSelect.value !== "sgd" || modelTypeSelect.value === "formula";
}

function buildPayload() {
  return {
    model_type: document.getElementById("model_type").value,
    optimizer: document.getElementById("optimizer").value,
    momentum: Number(document.getElementById("momentum").value),
    hidden_layers: parseLayers(document.getElementById("hidden_layers").value),
    activation: document.getElementById("activation").value,
    epochs: Number(document.getElementById("epochs").value),
    batch_size: Number(document.getElementById("batch_size").value),
    learning_rate: Number(document.getElementById("learning_rate").value),
    train_samples: Number(document.getElementById("train_samples").value),
    test_samples: Number(document.getElementById("test_samples").value),
    coord_min: Number(document.getElementById("coord_min").value),
    coord_max: Number(document.getElementById("coord_max").value),
    regenerate_data: document.getElementById("regenerate_data").value === "true",
    normalize_features: document.getElementById("normalize_features").value === "true",
  };
}

function applyPreset() {
  const preset = presets[presetSelect.value];
  if (!preset) return;
  setFieldValue("model_type", preset.model_type);
  setFieldValue("optimizer", preset.optimizer);
  setFieldValue("momentum", preset.momentum);
  setFieldValue("hidden_layers", preset.hidden_layers);
  setFieldValue("activation", preset.activation);
  setFieldValue("epochs", preset.epochs);
  setFieldValue("batch_size", preset.batch_size);
  setFieldValue("learning_rate", preset.learning_rate);
  setFieldValue("train_samples", preset.train_samples);
  setFieldValue("test_samples", preset.test_samples);
  setFieldValue("normalize_features", preset.normalize_features);
  toggleMlpFields();
}

async function train(event) {
  event.preventDefault();
  statusEl.textContent = "Задача обучения создана.";
  setProgress(0, "Подготовка");

  const payload = buildPayload();

  const response = await fetch("/api/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();

  if (!response.ok || data.error || !data.job_id) {
    statusEl.textContent = data.error || "Ошибка при обучении.";
    return;
  }
  statusEl.textContent = "Обучение запущено.";

  if (activeJobPoll) {
    clearInterval(activeJobPoll);
  }

  activeJobPoll = setInterval(async () => {
    const pollResponse = await fetch(`/api/train-status/${data.job_id}`);
    const pollData = await pollResponse.json();

    if (pollData.status === "running") {
      const label = pollData.current_epoch
        ? `Эпоха ${pollData.current_epoch} из ${pollData.total_epochs}`
        : "Обучение";
      setProgress(pollData.progress ?? 0, label);
      statusEl.textContent = pollData.current_loss != null
        ? `Идет обучение. Текущий loss = ${pollData.current_loss.toFixed(4)}`
        : "Идет обучение...";
      return;
    }

    if (pollData.status === "done") {
      clearInterval(activeJobPoll);
      activeJobPoll = null;
      setProgress(100, "Обучение завершено");
      const result = pollData.result;
      lastChartData = result.chart_data;
      renderMetrics(result.test_metrics);
      renderPreview(result.prediction_preview);
      requestAnimationFrame(() => {
        redrawCharts();
      });
      statusEl.textContent = `Готово: ${result.model_type}, средняя ошибка MAE = ${result.test_metrics.mae.toFixed(4)}`;
      return;
    }

    if (pollData.status === "error" || pollData.status === "not_found") {
      clearInterval(activeJobPoll);
      activeJobPoll = null;
      statusEl.textContent = pollData.error || "Ошибка при обучении.";
      setProgress(0, "Ошибка");
    }
  }, 500);
}

async function compareMethods() {
  statusEl.textContent = "Идет сравнение методов на одинаковых данных...";
  const payload = buildPayload();
  const response = await fetch("/api/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok || data.error) {
    statusEl.textContent = data.error || "Ошибка при сравнении методов.";
    return;
  }
  renderCompareResults(data.results);
  statusEl.textContent = "Сравнение методов готово.";
}

async function compareNormalization() {
  statusEl.textContent = "Идет сравнение обучения с нормализацией и без нее...";
  const payload = buildPayload();
  const response = await fetch("/api/compare-normalization", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok || data.error) {
    statusEl.textContent = data.error || "Ошибка при сравнении нормализации.";
    return;
  }
  renderNormalizationResults(data.results);
  statusEl.textContent = "Сравнение нормализации готово.";
}

async function compareOptimizers() {
  statusEl.textContent = "Идет сравнение методов обучения сети...";
  const payload = buildPayload();
  const response = await fetch("/api/compare-optimizers", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok || data.error) {
    statusEl.textContent = data.error || "Ошибка при сравнении методов обучения.";
    return;
  }
  renderOptimizerResults(data.results);
  statusEl.textContent = "Сравнение методов обучения готово.";
}

async function predict(event) {
  event.preventDefault();
  const payload = {
    point1: [
      Number(document.getElementById("p1x").value),
      Number(document.getElementById("p1y").value),
      Number(document.getElementById("p1z").value),
    ],
    point2: [
      Number(document.getElementById("p2x").value),
      Number(document.getElementById("p2y").value),
      Number(document.getElementById("p2z").value),
    ],
  };

  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (data.error) {
    predictResultEl.textContent = data.error;
    return;
  }
  predictResultEl.textContent = `Прогноз: ${data.prediction.toFixed(6)} | Точное: ${data.exact_distance.toFixed(6)} | Ошибка: ${data.absolute_error.toFixed(6)}`;
}

function seedCharts() {
  drawMessage(lossChart, "Запусти обучение, чтобы увидеть loss.");
  drawMessage(scatterChart, "Запусти обучение, чтобы увидеть scatter.");
  drawMessage(errorChart, "Запусти обучение, чтобы увидеть ошибки.");
  setProgress(0, "Прогресс обучения");
}

form.addEventListener("submit", train);
predictForm.addEventListener("submit", predict);
modelTypeSelect.addEventListener("change", toggleMlpFields);
optimizerSelect.addEventListener("change", toggleMlpFields);
presetSelect.addEventListener("change", applyPreset);
compareButton.addEventListener("click", compareMethods);
compareNormalizationButton.addEventListener("click", compareNormalization);
compareOptimizersButton.addEventListener("click", compareOptimizers);
document.addEventListener("themechange", redrawCharts);
applyPreset();
toggleMlpFields();
seedCharts();
