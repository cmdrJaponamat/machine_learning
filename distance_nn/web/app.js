const form = document.getElementById("train-form");
const predictForm = document.getElementById("predict-form");
const statusEl = document.getElementById("status");
const predictResultEl = document.getElementById("predict-result");
const metricsEl = document.getElementById("metrics");
const previewBody = document.getElementById("preview-body");

const lossChart = document.getElementById("loss-chart");
const scatterChart = document.getElementById("scatter-chart");
const errorChart = document.getElementById("error-chart");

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

function drawAxes(svg) {
  svg.appendChild(svgEl("line", { x1: 42, y1: 18, x2: 42, y2: 242, stroke: "#8a7765", "stroke-width": 1.5 }));
  svg.appendChild(svgEl("line", { x1: 42, y1: 242, x2: 500, y2: 242, stroke: "#8a7765", "stroke-width": 1.5 }));
}

function drawMessage(svg, message) {
  svgClear(svg);
  svg.appendChild(svgEl("rect", { x: 0, y: 0, width: 520, height: 280, rx: 18, fill: "transparent" }));
  const text = svgEl("text", { x: 260, y: 145, "text-anchor": "middle", fill: "#67717f", "font-size": 16 });
  text.textContent = message;
  svg.appendChild(text);
}

function drawLineChart(svg, values) {
  svgClear(svg);
  if (!values || values.length === 0) {
    drawMessage(svg, "Для этого метода нет кривой обучения.");
    return;
  }

  drawAxes(svg);
  const maxValue = Math.max(...values);
  const minValue = Math.min(...values);
  const range = maxValue - minValue || 1;
  const points = values.map((value, index) => {
    const x = 42 + (458 * index) / Math.max(values.length - 1, 1);
    const y = 242 - ((value - minValue) / range) * 200;
    return `${x},${y}`;
  });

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

  drawAxes(svg);
  const maxValue = Math.max(...values.flatMap((item) => [item.true, item.pred])) || 1;
  const scale = 200 / maxValue;

  svg.appendChild(svgEl("line", {
    x1: 42,
    y1: 242,
    x2: 42 + maxValue * scale,
    y2: 242 - maxValue * scale,
    stroke: "#1b7f5a",
    "stroke-width": 2,
    "stroke-dasharray": "6 6",
  }));

  values.forEach((item) => {
    svg.appendChild(svgEl("circle", {
      cx: 42 + item.true * scale,
      cy: 242 - item.pred * scale,
      r: 3,
      fill: "#c6532f",
      opacity: 0.6,
    }));
  });
}

function drawHistogram(svg, errors) {
  svgClear(svg);
  if (!errors || errors.length === 0) {
    drawMessage(svg, "Нет данных для гистограммы ошибок.");
    return;
  }

  drawAxes(svg);
  const bins = 12;
  const maxError = Math.max(...errors) || 1;
  const counts = new Array(bins).fill(0);

  errors.forEach((error) => {
    const index = Math.min(Math.floor((error / maxError) * bins), bins - 1);
    counts[index] += 1;
  });

  const maxCount = Math.max(...counts) || 1;
  const barWidth = 420 / bins;

  counts.forEach((count, index) => {
    const height = (count / maxCount) * 190;
    const x = 54 + index * barWidth;
    const y = 242 - height;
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
    ["MAE", metrics.mae],
    ["MSE", metrics.mse],
    ["RMSE", metrics.rmse],
    ["Max Abs Error", metrics.max_abs_error],
  ];

  items.forEach(([label, value]) => {
    const card = document.createElement("div");
    card.className = "metric-card";
    card.innerHTML = `<span>${label}</span><strong>${Number(value).toFixed(4)}</strong>`;
    metricsEl.appendChild(card);
  });
}

function renderPreview(rows) {
  previewBody.innerHTML = "";
  rows.forEach((row, index) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${index + 1}</td>
      <td>${row.true.toFixed(4)}</td>
      <td>${row.pred.toFixed(4)}</td>
      <td>${row.abs_error.toFixed(4)}</td>
    `;
    previewBody.appendChild(tr);
  });
}

async function train(event) {
  event.preventDefault();
  statusEl.textContent = "Идет обучение...";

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

  renderMetrics(data.test_metrics);
  renderPreview(data.prediction_preview);
  drawLineChart(lossChart, data.chart_data.losses);
  drawScatterChart(scatterChart, data.chart_data.scatter);
  drawHistogram(errorChart, data.chart_data.errors);
  statusEl.textContent = `Готово: ${data.method}, MAE = ${data.test_metrics.mae.toFixed(4)}`;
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
seedCharts();
