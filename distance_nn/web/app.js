const form = document.getElementById("train-form");
const predictForm = document.getElementById("predict-form");
const statusEl = document.getElementById("status");
const predictResultEl = document.getElementById("predict-result");
const metricsEl = document.getElementById("metrics");
const previewBody = document.getElementById("preview-body");

const lossChart = document.getElementById("loss-chart");
const scatterChart = document.getElementById("scatter-chart");
const errorChart = document.getElementById("error-chart");
const methodSelect = document.getElementById("method");
const hiddenLayersInput = document.getElementById("hidden_layers");
const activationSelect = document.getElementById("activation");

function parseLayers(raw) {
  return raw
    .split(",")
    .map((value) => Number(value.trim()))
    .filter((value) => Number.isFinite(value) && value > 0);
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

  for (let index = 0; index < 5; index += 1) {
    const y = top + ((bottom - top) * index) / 4;
    svg.appendChild(svgEl("line", {
      x1: left,
      y1: y,
      x2: right,
      y2: y,
      stroke: "#e3d8ca",
      "stroke-width": 1,
    }));
  }

  svg.appendChild(svgEl("line", { x1: left, y1: top, x2: left, y2: bottom, stroke: "#8a7765", "stroke-width": 1.5 }));
  svg.appendChild(svgEl("line", { x1: left, y1: bottom, x2: right, y2: bottom, stroke: "#8a7765", "stroke-width": 1.5 }));

  addText(svg, (left + right) / 2, 266, xLabel, "chart-label", "middle");
  addText(svg, 18, (top + bottom) / 2, yLabel, "chart-label", "middle");
  svg.lastChild.setAttribute("transform", `rotate(-90 18 ${(top + bottom) / 2})`);

  return { left, right, top, bottom };
}

function drawMessage(svg, message) {
  svgClear(svg);
  svg.appendChild(svgEl("rect", { x: 0, y: 0, width: 520, height: 280, rx: 18, fill: "transparent" }));
  const text = svgEl("text", { x: 260, y: 145, "text-anchor": "middle", fill: "#67717f", "font-size": 16 });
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
    stroke: "#c6532f",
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
    stroke: "#1b7f5a",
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
      fill: "#c6532f",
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
      fill: "#d67a59",
      opacity: 0.85,
    }));
  });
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

function toggleMlpFields() {
  const isMlp = methodSelect.value === "mlp";
  hiddenLayersInput.disabled = !isMlp;
  activationSelect.disabled = !isMlp;
}

async function train(event) {
  event.preventDefault();
  statusEl.textContent = "Идет обучение. Во время расчета интерфейс может ждать ответ 2-10 секунд.";

  const payload = {
    method: document.getElementById("method").value,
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
  };

  const response = await fetch("/api/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();

  if (!response.ok || data.error) {
    statusEl.textContent = data.error || "Ошибка при обучении.";
    return;
  }

  renderMetrics(data.test_metrics);
  renderPreview(data.prediction_preview);
  requestAnimationFrame(() => {
    drawLineChart(lossChart, data.chart_data.losses);
    drawScatterChart(scatterChart, data.chart_data.scatter);
    drawHistogram(errorChart, data.chart_data.errors);
  });
  statusEl.textContent = `Готово: ${data.method}, средняя ошибка MAE = ${data.test_metrics.mae.toFixed(4)}`;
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
  predictResultEl.textContent = `Предсказанное расстояние: ${data.prediction.toFixed(6)}`;
}

function seedCharts() {
  drawMessage(lossChart, "Запусти обучение, чтобы увидеть loss.");
  drawMessage(scatterChart, "Запусти обучение, чтобы увидеть scatter.");
  drawMessage(errorChart, "Запусти обучение, чтобы увидеть ошибки.");
}

form.addEventListener("submit", train);
predictForm.addEventListener("submit", predict);
methodSelect.addEventListener("change", toggleMlpFields);
toggleMlpFields();
seedCharts();
