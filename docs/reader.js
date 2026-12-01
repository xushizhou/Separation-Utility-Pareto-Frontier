import { atBudget, paperCurve } from "./frontier.js";

const byId = id => document.getElementById(id);
const namespace = "http://www.w3.org/2000/svg";
const colors = ["var(--first-series)", "var(--second-series)"];
const source = "https://github.com/xushizhou/Separation-Utility-Pareto-Frontier/blob/paper-v1.1/reproduction/expected/results/manuscript_figures/tables/";
const datasets = {
  Bank: ["Bank", "45,211 records · Term-deposit subscription by marital status"],
  Adult: ["Adult", "32,561 records · Income above $50,000 by gender"],
  COMPAS: ["COMPAS", "5,278 records · Recidivism by race"],
  CelebA: ["CelebA", "202,599 images · Smiling by gender"],
  ACS: ["ACSOccupation (complete-case)", "2,576 records · 20 occupation classes and 9 racial groups"],
  "ACS-large": ["ACSOccupation-Large", "575,989 records · 20 occupation groups and 9 racial groups"],
};
const styledMethods = new Set(["Adversarial", "FairDRO", "FairDummy", "FR-Train", "InfoFair"]);
const methodLabel = name => styledMethods.has(name) ? name + "-style" : name;
const methodOrder = ["CMI", "FairProjection", "FERMI", "Adversarial", "FairDRO", "FairDummy", "FR-Train", "InfoFair", "ExpGrad (soft mixture)"];
const curveCache = new WeakMap();
let results;

function options(select, choices, preferred) {
  select.replaceChildren(...choices.map(([key, label]) => new Option(label, key)));
  if (choices.some(([key]) => key === preferred)) select.value = preferred;
}

function svg(parent, tag, attributes, content) {
  const element = document.createElementNS(namespace, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (content !== undefined) element.textContent = content;
  parent.append(element);
  return element;
}

function line(parent, x1, y1, x2, y2, stroke, extras = {}) {
  return svg(parent, "line", { x1, y1, x2, y2, stroke, ...extras });
}

function label(parent, x, y, value, extras = {}) {
  return svg(parent, "text", { x, y, fill: "var(--muted)", "font-size": 11, ...extras }, value);
}

function metric(value) {
  if (value === 0) return "0";
  if (Math.abs(value) < 1e-14) return "≈0";
  if (Math.abs(value) < 0.000001) return value.toExponential(2);
  return value.toFixed(6);
}

function renderMix() {
  const folds = results.tasks.Bank.deterministic.CMI.folds;
  const a = folds[0].find(vertex => vertex[0] === 0.7);
  const b = folds[0].find(vertex => vertex[0] === 0.4);
  const input = byId("mix");
  const weight = input.valueAsNumber / 100;
  const v = a[1] + weight * (b[1] - a[1]);
  const u = a[2] + weight * (b[2] - a[2]);
  const chart = byId("mix-chart");
  chart.replaceChildren();
  const left = 44, right = 424, bottom = 142;
  const X = value => left + (right - left) * value / 0.0002;
  const Y = value => bottom - 101 * (value - 0.055) / 0.025;
  label(chart, 3, 14, "Validation utility, MI (nats)", { "font-size": 12, fill: "var(--ink)" });
  for (const tick of [0.06, 0.07, 0.08]) {
    line(chart, left, Y(tick), right, Y(tick), "var(--fine-rule)", { "stroke-dasharray": "2 4" });
    label(chart, left - 7, Y(tick) + 3, tick.toFixed(2), { "text-anchor": "end" });
  }
  for (const tick of [0, 0.0001, 0.0002]) {
    line(chart, X(tick), bottom, X(tick), bottom + 4, "var(--muted)");
    label(chart, X(tick), bottom + 17, String(tick), { "text-anchor": "middle" });
  }
  label(chart, (left + right) / 2, 182, "Validation separation violation, CMI (nats)", { "text-anchor": "middle", "font-size": 12, fill: "var(--ink)" });
  line(chart, left, 27, left, bottom, "var(--muted)");
  line(chart, left, bottom, right, bottom, "var(--muted)");
  line(chart, X(v), Y(u), X(v), bottom, colors[0], { "stroke-dasharray": "3 3" });
  line(chart, X(a[1]), Y(a[2]), X(b[1]), Y(b[2]), colors[0], { "stroke-width": 2 });
  for (const [name, vertex] of [["A", a], ["B", b]]) {
    const cx = X(vertex[1]), cy = Y(vertex[2]);
    const endpoint = svg(chart, "circle", { cx, cy, r: 4.5, fill: "white", stroke: colors[0], "stroke-width": 1.6 });
    svg(endpoint, "title", {}, "Rule " + name + " · CMI penalty weight " + vertex[0]);
    label(chart, cx, cy - 10, name, { fill: "var(--ink)", "text-anchor": "middle", "font-size": 12 });
  }
  svg(chart, "circle", { cx: X(v), cy: Y(u), r: 5.5, fill: colors[0], stroke: "white", "stroke-width": 1.2 });
  byId("mix-percent").value = input.value + "%";
  byId("mix-cmi").textContent = metric(v);
  byId("mix-mi").textContent = metric(u);
  input.setAttribute("aria-valuetext", input.value + "% rule B, validation CMI " + metric(v) + " nats, utility " + metric(u) + " nats");
}

function currentMethods() {
  return results.tasks[byId("dataset").value][byId("policy").value];
}

function refreshMethods() {
  const methods = currentMethods();
  const choices = methodOrder.filter(key => key in methods).map(key => [key, methodLabel(key)]);
  const first = byId("method"), second = byId("compare");
  const previousSecond = second.options.length ? second.value : "FairProjection";
  options(first, choices, first.value || "CMI");
  options(second, [["", "None"], ...choices.filter(([key]) => key !== first.value)], previousSecond);
  const dataset = byId("dataset").value;
  byId("task-note").textContent = datasets[dataset][1];
  byId("source-data").href = source + (dataset === "ACS-large" ? "ACS_large" : dataset) + "_plot_points.csv";
  renderExplorer();
}

function scaleStep(maximum) {
  const approximate = maximum / 4;
  const power = 10 ** Math.floor(Math.log10(approximate));
  return power * [1, 2, 2.5, 5, 10].find(step => step >= approximate / power);
}

function renderChart(series, showCandidates) {
  const chart = byId("frontier-chart");
  const width = Math.max(200, chart.clientWidth), height = chart.clientHeight || 254;
  chart.replaceChildren();
  chart.setAttribute("viewBox", [0, 0, width, height].join(" "));
  const all = series.flatMap(s => [...s.curve, ...(showCandidates ? s.candidates : []), ...(s.point ? [s.point] : [])]);
  const maxX = Math.max(0.00001, ...all.map(p => p[0])) * 1.12;
  const maxY = Math.max(0.00001, ...all.map(p => p[1])) * 1.04;
  const step = scaleStep(maxY), top = step * Math.ceil(maxY / step);
  const left = 42, right = width - 12, bottom = height - 51;
  const X = value => left + (right - left) * Math.log1p(Math.max(0, value) / 0.00001) / Math.log1p(maxX / 0.00001);
  const Y = value => bottom - (bottom - 24) * Math.max(0, value) / top;
  label(chart, 1, 12, "Test utility, MI (nats)", { "font-size": 12, fill: "var(--ink)" });
  for (let i = 0; i <= Math.round(top / step); i++) {
    const tick = step * i;
    line(chart, left, Y(tick), right, Y(tick), i ? "var(--fine-rule)" : "var(--muted)", { "stroke-dasharray": i ? "2 4" : "none" });
    label(chart, left - 7, Y(tick) + 4, String(+tick.toPrecision(3)), { "text-anchor": "end" });
  }
  const ticks = [[0, "0"], [1e-5, "10⁻⁵"], [1e-4, "10⁻⁴"], [1e-3, "10⁻³"], [1e-2, "10⁻²"], [1e-1, "10⁻¹"], [1, "1"]];
  let previousX = -100;
  for (const [tick, text] of ticks) {
    const x = X(tick);
    if (tick > maxX || x - previousX < 34) continue;
    line(chart, x, bottom, x, bottom + 4, "var(--muted)");
    label(chart, x, bottom + 17, text, { "text-anchor": "middle" });
    previousX = x;
  }
  line(chart, left, 24, left, bottom, "var(--muted)");
  label(chart, (left + right) / 2, height - 7, "Test separation violation, CMI (nats)", { "text-anchor": "middle", fill: "var(--ink)", "font-size": 12 });
  for (const [i, s] of series.entries()) {
    const color = colors[i];
    const d = s.curve.map(([x, y], j) => (j ? "L" : "M") + X(x).toFixed(3) + " " + Y(y).toFixed(3)).join(" ");
    svg(chart, "path", { d, fill: "none", stroke: color, "stroke-width": 2.2, "stroke-linejoin": "round", "stroke-dasharray": i ? "6 4" : "none" });
    if (s.curve.length === 1) {
      svg(chart, "circle", { cx: X(s.curve[0][0]), cy: Y(s.curve[0][1]), r: 3, fill: color });
    }
    if (showCandidates) for (const [x, y, setting] of s.candidates) {
      const dot = svg(chart, "circle", { cx: X(x), cy: Y(y), r: 3.5, fill: "white", stroke: color, "stroke-width": 1.4 });
      svg(dot, "title", {}, s.name + " · parameter " + setting + " · test CMI " + metric(x) + " · test MI " + metric(y));
    }
  }
  for (const [i, s] of series.entries()) {
    if (!s.point) continue;
    const cx = X(s.point[0]), cy = Y(s.point[1]);
    const paint = { fill: colors[i], stroke: "white", "stroke-width": 1.8 };
    if (i === 0) svg(chart, "circle", { cx, cy, r: 5.8, ...paint });
    else svg(chart, "rect", { x: cx - 4.8, y: cy - 4.8, width: 9.6, height: 9.6, transform: "rotate(45 " + cx + " " + cy + ")", ...paint });
  }
}

function renderExplorer() {
  const input = byId("budget");
  const budget = input.valueAsNumber === 0 ? 0 : 10 ** (-6 + (input.valueAsNumber - 1) / 10);
  const budgetText = Number(budget.toPrecision(3)) + (budget === 1 ? " nat" : " nats");
  byId("budget-value").value = budgetText;
  input.setAttribute("aria-valuetext", budgetText);
  const methods = currentMethods();
  const series = [byId("method").value, byId("compare").value].filter(Boolean).map(key => {
    const { folds, candidates } = methods[key];
    if (!curveCache.has(folds)) curveCache.set(folds, paperCurve(folds));
    return { name: methodLabel(key), candidates, curve: curveCache.get(folds), ...atBudget(folds, budget) };
  });
  renderChart(series, byId("show-candidates").checked);
  const legend = byId("legend"), rows = byId("budget-results");
  legend.replaceChildren();
  rows.replaceChildren();
  for (const s of series) {
    const key = document.createElement("span");
    key.className = "legend-item";
    key.append(document.createElement("i"), s.name);
    legend.append(key);
    const row = rows.insertRow();
    const header = document.createElement("th");
    header.scope = "row";
    header.textContent = s.name;
    row.append(header);
    if (s.point) for (const value of s.point) row.insertCell().textContent = metric(value);
    else {
      const cell = row.insertCell();
      cell.colSpan = 2;
      cell.textContent = s.feasible + "/5 splits feasible";
    }
  }
}

function refreshScoreMethods() {
  const scores = results.scores[byId("score-dataset").value];
  const select = byId("score-method");
  options(select, methodOrder.filter(key => key in scores).map(key => [key, methodLabel(key)]), select.value || "CMI");
  renderScores();
}

function renderScores() {
  const [sample, score] = results.scores[byId("score-dataset").value][byId("score-method").value];
  const largest = Math.max(sample, score);
  const step = scaleStep(largest || 0.000001);
  const limit = Math.max(step, step * Math.ceil(largest / step));
  byId("label-value").textContent = sample.toFixed(6) + " nats";
  byId("score-value").textContent = score.toFixed(6) + " nats";
  byId("label-bar").style.width = (100 * sample / limit) + "%";
  byId("score-bar").style.width = (100 * score / limit) + "%";
  byId("score-scale").textContent = Number(limit.toPrecision(4)) + " nats";
}

async function load() {
  const response = await fetch("results.json");
  if (!response.ok) throw new Error("Reader data unavailable");
  results = await response.json();
  options(byId("dataset"), Object.entries(datasets).map(([key, item]) => [key, item[0]]), "Bank");
  options(byId("score-dataset"), ["Adult", "COMPAS", "Bank", "CelebA"].map(key => [key, key]), "Adult");
  refreshMethods();
  refreshScoreMethods();
  renderMix();
  for (const id of ["dataset", "policy", "method"]) byId(id).addEventListener("change", refreshMethods);
  byId("compare").addEventListener("change", renderExplorer);
  byId("show-candidates").addEventListener("change", renderExplorer);
  byId("budget").addEventListener("input", renderExplorer);
  byId("mix").addEventListener("input", renderMix);
  byId("score-dataset").addEventListener("change", refreshScoreMethods);
  byId("score-method").addEventListener("change", renderScores);
  new ResizeObserver(renderExplorer).observe(byId("frontier-chart"));
}

load().catch(error => {
  console.error(error);
  byId("data-error").hidden = false;
});
