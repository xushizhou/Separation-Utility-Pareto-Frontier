import { byId, label, line, methodLabel, options, scaleStep, sourceRoot, svg } from "./figure-utils.js";

const tables = "expected/results/manuscript_figures/tables/";
const utility = "Test utility, MI (nats)";
const violation = "Test separation violation, CMI (nats)";
const equalizedOdds = "Test equalized-odds gap";
const sweepProtocol = "Points are test means over five splits for sampled-label policies. Lines connect settings in order of each method’s trade-off parameter.";
const binaryTasks = ["Adult", "Bank", "COMPAS", "CelebA"].map(name => [name, name]);
const biasModels = [
  ["CMI [penalty on 32,768 rows, rescaled]", "CMI, 32,768-row training penalty (λ = 0.45)"],
  ["CMI [minibatch 2,048, paper]", "CMI, 2,048-row training penalty (λ = 0.3)"],
  ["ERM-Deep ([Z|X])", "ERM with group membership"],
  ["FR-Train", "FR-Train-style (λ = 0.9)"],
];
const methods = names => names.map(name => [name, methodLabel(name)]);
const findings = {
  "adult-tradeoff": { title: "The trade-off on Adult", control: "Trained method", choices: methods(["CMI", "FairDRO", "FERMI", "Adversarial"]), view: adult },
  accuracy: { title: "Expected accuracy and equalized odds", control: "Dataset", choices: binaryTasks, view: operational },
  auroc: { title: "AUROC and equalized odds", control: "Dataset", choices: binaryTasks, view: operational },
  estimation: { title: "Finite-sample bias of the CMI estimate", control: "Frozen model", choices: biasModels, view: estimation },
  stability: { title: "Stability across penalty settings on CelebA", control: "Compare CMI with", choices: [["both", "Adversarial-style and InfoFair-style"], ...methods(["Adversarial", "InfoFair", "FR-Train"])], view: stability },
  multiclass: { title: "Occupation prediction across nine groups", control: "Sample for the dependence estimate", choices: [["32,768 rows", "32,768 rows"], ["2,048-row minibatch", "2,048-row minibatch"], ["stratified, >=32 per cell", "Stratified, at least 32 per cell"]], view: multiclass },
};

function number(value) {
  if (Number.isInteger(value)) return value.toLocaleString("en-US");
  if (value !== 0 && Math.abs(value) < 1e-5) return value.toExponential(2);
  return String(Number(value.toPrecision(4)));
}

function sweep(name, rows) {
  const ordered = [...rows].sort((a, b) => a[2] - b[2]);
  const parameter = name === "FairProjection" ? "Tolerance = " : "λ = ";
  return { name: methodLabel(name), points: ordered.map(([x, y, setting]) => [x, y, parameter + number(setting)]) };
}

function adult(data, method) {
  const x = data.adultBaselines["ERM-Deep (X)"];
  const xz = data.adultBaselines["ERM-Deep ([Z|X])"];
  return {
    x: violation, y: utility, source: tables + "Adult_plot_points.csv",
    note: "The baseline using age and education reached 0.0197 nats of utility. Adding gender raised utility to 0.0285 nats, with positive separation violation. The plotted sweeps illustrate the trade-off among the fitted models.",
    protocol: sweepProtocol + " The horizontal reference marks the utility of the fitted features-only baseline. All four income–gender cells were observed. The estimated feature–group CMI given income was 0.0086 nats.",
    series: [sweep(method, data.tasks.Adult.randomized[method].candidates),
      { name: "ERM (X only)", points: [x], reference: true }, { name: "ERM (X and Z)", points: [xz] }],
    initial: [2, 0],
  };
}

function operational(data, dataset, key) {
  const acc = key === "accuracy";
  const metric = acc ? "acc" : "auroc";
  const curves = data.operational[dataset][metric];
  const cmi = sweep("CMI", curves.CMI);
  const index = cmi.points.findIndex(point => point[2] === "λ = 0.8");
  const [gap, value] = cmi.points[index];
  const y = acc ? "Expected test accuracy" : "Test AUROC";
  const note = "At a CMI penalty weight of 0.8 on " + dataset + ", the mean equalized-odds gap was " +
    number(gap) + " and " + (acc ? "expected accuracy" : "AUROC") + " was " + number(value) + ".";
  return {
    x: equalizedOdds, y, source: tables + dataset + "_plot_points.csv", note,
    protocol: sweepProtocol + (acc ? " Expected accuracy uses the probability assigned to each example’s true class." : " AUROC uses the model’s positive-class score."),
    series: [cmi, sweep("FairDRO", curves.FairDRO), sweep("FairProjection", curves.FairProjection)], initial: [0, index],
  };
}

function stability(data, comparison) {
  const names = comparison === "both" ? ["CMI", "Adversarial", "InfoFair"] : ["CMI", comparison];
  return {
    x: violation, y: utility, source: tables + "CelebA_plot_points.csv",
    note: "On fixed image embeddings, stronger penalties sometimes led back to larger violations. The direct CMI sweep traced a smoother path, although it too lost utility at its strongest penalties.",
    protocol: sweepProtocol + " Adversarial-style uses a learned discriminator. InfoFair-style uses a conditional variational proxy.",
    series: names.map(name => sweep(name, data.tasks.CelebA.randomized[name].candidates)),
  };
}

function estimation(data, model) {
  const rows = data.bias[model];
  const measured = rows.map(([m, bias]) => [m, bias]);
  const predicted = rows.map(([m, , leading]) => [m, leading]);
  return {
    x: "Resample size (examples)", y: "Bias in CMI (nats)", ticks: rows.map(row => row[0]),
    source: "results/rr9t_cmi_batch_ablation/summary/penalty_bias.csv",
    note: "On ACSOccupation-Large, the mean measured bias for this frozen model fell from " +
      number(measured[0][1]) + " to " + number(measured.at(-1)[1]) + " nats as the resample size grew from 2,048 to 32,768.",
    protocol: "Each validation fold serves as a finite population. Measured bias is the mean estimate across 200 resamples minus the fold’s CMI. The leading bias prediction is b/m for a resample of size m. The plot averages both quantities over five folds.",
    series: [{ name: "Measured bias", points: measured }, { name: "Predicted bias (b/m)", points: predicted }],
    initial: [0, rows.length - 1],
  };
}

function multiclass(data, scheme) {
  const series = ["CMI", "Adversarial", "FR-Train"].map(name => ({
    name: methodLabel(name),
    points: data.budgets[scheme][name].filter(row => row[1] !== null)
      .map(([budget, mi, count]) => [budget, mi, count + "/5 feasible folds"]),
  }));
  return {
    x: "Validation CMI budget (nats)", y: utility, ticks: [0.001, 0.0025, 0.005],
    source: "expected/results/rr9t_baseline_batch_ablation/summary/validation_selected.csv",
    note: "The task has 20 occupation classes and nine racial groups. At a validation budget of 0.001 nats, CMI retained " +
      number(series[0].points[0][1]) + " nats of occupation information, compared with " + number(series[1].points[0][1]) + " for the adversarial baseline.",
    protocol: "Within each fold, validation accuracy chooses a sampled-label policy satisfying the CMI budget. Points give mean test mutual information over feasible folds. Lines join the three evaluated budgets.",
    series,
  };
}

const colors = ["var(--first-series)", "var(--second-series)", "var(--third-series)"];
const dashes = ["none", "7 4", "2 4"];

function axisTicks(maximum) {
  const step = scaleStep(Math.max(maximum, 0.000001));
  return Array.from({ length: Math.ceil(maximum / step) + 1 }, (_, i) => step * i);
}

function pointText(series, point, view) {
  const [x, y, detail] = point;
  return [series.name, detail, view.x + " " + number(x), view.y + " " + number(y)].filter(Boolean).join(" · ");
}

function drawChart(view) {
  const chart = byId("finding-chart");
  chart.replaceChildren();
  const width = Math.max(250, chart.clientWidth), height = chart.clientHeight || 270;
  chart.setAttribute("viewBox", [0, 0, width, height].join(" "));
  const points = view.series.flatMap(s => s.points);
  const xs = view.ticks || axisTicks(Math.max(...points.map(p => p[0])));
  const ys = axisTicks(Math.max(...points.map(p => p[1])));
  const left = 53, right = width - 27, top = 28, bottom = height - 46;
  const X = value => left + (right - left) * value / xs.at(-1);
  const Y = value => bottom - (bottom - top) * value / ys.at(-1);
  label(chart, 2, 14, view.y, { "font-size": 12, fill: "var(--ink)" });
  for (const y of ys) {
    line(chart, left, Y(y), right, Y(y), "var(--fine-rule)", { "stroke-dasharray": "2 4" });
    label(chart, left - 8, Y(y) + 4, number(y), { "text-anchor": "end" });
  }
  line(chart, left, top, left, bottom, "var(--muted)");
  line(chart, left, bottom, right, bottom, "var(--muted)");
  for (const x of xs) {
    line(chart, X(x), bottom, X(x), bottom + 4, "var(--muted)");
    label(chart, X(x), bottom + 17, number(x), { "text-anchor": "middle" });
  }
  label(chart, (left + right) / 2, height - 5, view.x, { "text-anchor": "middle", fill: "var(--ink)", "font-size": 12 });

  const [selectedSeries, selectedPoint] = view.selected || view.initial || [0, 0];
  let activeMark;
  for (const [i, series] of view.series.entries()) {
    const color = colors[i];
    if (series.reference) line(chart, left, Y(series.points[0][1]), right, Y(series.points[0][1]), color, { "stroke-dasharray": "7 4" });
    const coordinates = series.points.map(([x, y]) => X(x) + "," + Y(y)).join(" ");
    svg(chart, "polyline", { points: coordinates, stroke: color, "stroke-width": 2, "stroke-dasharray": dashes[i], fill: "none" });
    for (const [j, point] of series.points.entries()) {
      const cx = X(point[0]), cy = Y(point[1]);
      const text = pointText(series, point, view);
      const selected = i === selectedSeries && j === selectedPoint;
      const mark = svg(chart, "g", { tabindex: 0, role: "button", "aria-label": text, "aria-pressed": selected, class: "data-point", color });
      if (selected) activeMark = mark;
      const paint = { fill: "white", stroke: color, "stroke-width": 1.8 };
      if (i === 0) svg(mark, "circle", { cx, cy, r: 3.4, ...paint });
      else if (i === 1) svg(mark, "rect", { x: cx - 3.3, y: cy - 3.3, width: 6.6, height: 6.6, ...paint });
      else svg(mark, "path", { d: "M" + cx + " " + (cy - 4.8) + "l4.4 7.6h-8.8z", ...paint });
      svg(mark, "circle", { cx, cy, r: 8, fill: "transparent" });
      svg(mark, "title", {}, text);
      const inspect = () => {
        activeMark?.setAttribute("aria-pressed", "false");
        mark.setAttribute("aria-pressed", "true");
        activeMark = mark;
        view.selected = [i, j];
        byId("finding-point").textContent = text;
      };
      for (const event of ["pointerenter", "focus", "click"]) mark.addEventListener(event, inspect);
      mark.addEventListener("keydown", event => {
        if (["Enter", " "].includes(event.key)) { event.preventDefault(); inspect(); }
      });
    }
  }
}

function showValues(view) {
  const table = byId("finding-values");
  const header = document.createElement("tr");
  const hasDetail = view.series.some(s => s.points.some(p => p[2]));
  const columns = ["Series", view.x, view.y];
  if (hasDetail) columns.push("Setting");
  for (const column of columns) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = column;
    header.append(th);
  }
  table.tHead.replaceChildren(header);
  const body = table.tBodies[0];
  body.replaceChildren();
  const legend = byId("finding-legend");
  legend.replaceChildren();
  for (const series of view.series) {
    const key = document.createElement("span");
    key.className = "legend-item";
    key.append(document.createElement("i"), series.name);
    legend.append(key);
    for (const [x, y, detail] of series.points) {
      const row = body.insertRow();
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = series.name;
      row.append(th);
      row.insertCell().textContent = number(x);
      row.insertCell().textContent = number(y);
      if (hasDetail) row.insertCell().textContent = detail || "Baseline";
    }
  }
}

export function setupFindings(data, params) {
  const finding = byId("finding"), choice = byId("finding-choice");
  options(finding, Object.entries(findings).map(([key, item]) => [key, item.title]), params.get("finding"));
  let view;
  function render() {
    const item = findings[finding.value];
    view = item.view(data, choice.value, finding.value);
    byId("finding-title").textContent = item.title;
    byId("finding-note").textContent = view.note;
    byId("finding-protocol").textContent = view.protocol;
    byId("finding-source").href = sourceRoot + view.source;
    const [s, p] = view.initial || [0, 0];
    byId("finding-point").textContent = pointText(view.series[s], view.series[s].points[p], view);
    showValues(view);
    drawChart(view);
  }
  function setChoices(preferred) {
    const item = findings[finding.value];
    byId("choice-label").textContent = item.control;
    options(choice, item.choices, preferred);
    render();
  }
  function remember() {
    const url = new URL(location.href);
    url.searchParams.set("finding", finding.value);
    url.searchParams.set("choice", choice.value);
    url.hash = "findings";
    history.replaceState(null, "", url);
  }
  setChoices(params.get("choice"));
  finding.addEventListener("change", () => { setChoices(); remember(); });
  choice.addEventListener("change", () => { render(); remember(); });
  new ResizeObserver(() => drawChart(view)).observe(byId("finding-chart"));
}
