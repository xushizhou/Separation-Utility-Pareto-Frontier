import { byId, label, line, metric, scaleStep, svg } from "./figure-utils.js";
import { mixtureAtBudget } from "./frontier.js?v=4";

// Each example falls strictly between a different pair of adjacent CelebA vertices.
const examples = [
  { name: "P1", budget: 0.0003 },
  { name: "P2", budget: 0.0007 },
  { name: "P3", budget: 0.0015 },
];

function pointAt(vertices, budget) {
  const { left, right, weight } = mixtureAtBudget(vertices, budget);
  return {
    left, right, weight, budget,
    cmi: left[1] + weight * (right[1] - left[1]),
    mi: left[2] + weight * (right[2] - left[2]),
  };
}

function drawDiamond(parent, x, y, radius, fill) {
  return svg(parent, "polygon", {
    points: [[x, y - radius], [x + radius, y], [x, y + radius], [x - radius, y]].map(p => p.join(",")).join(" "),
    stroke: "var(--mix-accent)", "stroke-width": 2, fill,
  });
}

function selectableMark(chart, x, y, name, select) {
  const mark = svg(chart, "g", { class: "frontier-mark", role: "button", tabindex: 0, "aria-label": name });
  svg(mark, "title", {}, name);
  svg(mark, "circle", { cx: x, cy: y, r: 12, fill: "transparent" });
  mark.addEventListener("click", select);
  mark.addEventListener("keydown", event => {
    if (event.key === "Enter" || event.key === " ") { event.preventDefault(); select(); }
  });
  return mark;
}

function drawFrontier(rules, vertices, choose) {
  const chart = byId("mix-chart");
  chart.replaceChildren();
  const width = chart.clientWidth, height = chart.clientHeight;
  chart.setAttribute("viewBox", [0, 0, width, height].join(" "));
  const left = width < 480 ? 43 : 53, right = width - 22, top = 29, bottom = height - 47;
  const maxBudget = rules.at(-1).cmi;
  const maxY = Math.max(...rules.map(rule => rule.mi));
  const yStep = scaleStep(maxY);
  const xMax = maxBudget * 1.045, yMax = yStep * Math.ceil(maxY / yStep);
  const X = value => left + (right - left) * value / xMax;
  const Y = value => bottom - (bottom - top) * value / yMax;
  label(chart, 5, 15, "Validation utility, MI (nats)", { "font-size": 13, fill: "var(--ink)" });
  for (let i = 0; i <= Math.round(yMax / yStep); i++) {
    const tick = yStep * i;
    line(chart, left, Y(tick), right, Y(tick), "var(--fine-rule)", { "stroke-dasharray": "3 4" });
    label(chart, left - 7, Y(tick) + 4, String(+tick.toFixed(3)), { "text-anchor": "end" });
  }
  line(chart, left, top, left, bottom, "var(--muted)");
  line(chart, left, bottom, right, bottom, "var(--muted)");
  const xStep = width < 560 ? 0.001 : 0.0005;
  for (let i = 0; i <= Math.floor(xMax / xStep); i++) {
    const x = i * xStep;
    line(chart, X(x), bottom, X(x), bottom + 4, "var(--muted)");
    label(chart, X(x), bottom + 18, String(+x.toFixed(4)), { "text-anchor": "middle" });
  }
  label(chart, (left + right) / 2, height - 6, "Validation CMI budget (nats)", { "text-anchor": "middle", "font-size": 13, fill: "var(--ink)" });

  let best = rules[0];
  let steps = "M" + X(best.cmi) + "," + Y(best.mi);
  for (const rule of rules) {
    if (rule.mi > best.mi) {
      steps += " H" + X(rule.cmi) + " V" + Y(rule.mi);
      best = rule;
    }
  }
  steps += " H" + X(maxBudget);
  svg(chart, "path", { d: steps, class: "single-frontier" });
  const end = vertices.at(-1);
  const envelope = [...vertices.map(v => [v[1], v[2]]), [maxBudget, end[2]]];
  svg(chart, "polyline", { points: envelope.map(([v, u]) => X(v) + "," + Y(u)).join(" "), class: "mix-frontier" });
  const segment = svg(chart, "line", { class: "active-segment", "pointer-events": "none" });

  for (const rule of rules) {
    const mark = svg(chart, "circle", { cx: X(rule.cmi), cy: Y(rule.mi), r: 4.5, class: "trained-rule" });
    svg(mark, "title", {}, "Deterministic rule λ = " + rule.penalty + " · CMI " + metric(rule.cmi) + " · MI " + metric(rule.mi));
  }
  for (const v of vertices) {
    const name = "Frontier vertex, λ = " + v[0] + ", validation CMI " + metric(v[1]);
    const mark = selectableMark(chart, X(v[1]), Y(v[2]), name, () => choose(v[1]));
    svg(mark, "circle", { cx: X(v[1]), cy: Y(v[2]), r: 5, class: "frontier-rule" });
  }
  for (const point of examples) {
    const { mi } = pointAt(vertices, point.budget);
    const x = X(point.budget), y = Y(mi);
    const name = point.name + ", budget " + point.budget + " nats";
    const mark = selectableMark(chart, x, y, name, () => choose(point.budget));
    drawDiamond(mark, x, y, 5.5, "white");
    label(mark, x + 9, y - 9, point.name, { class: "point-name" });
  }
  const overlay = svg(chart, "g", { "aria-hidden": true, "pointer-events": "none" });
  return selected => {
    const { left: a, right: b, budget, mi } = selected;
    segment.setAttribute("x1", X(a[1])); segment.setAttribute("y1", Y(a[2]));
    segment.setAttribute("x2", X(b[1])); segment.setAttribute("y2", Y(b[2]));
    overlay.replaceChildren();
    line(overlay, X(budget), Y(mi), X(budget), bottom, "var(--mix-accent)", { "stroke-dasharray": "3 4" });
    const pair = a === b ? [a] : [a, b];
    if (a !== b) drawDiamond(overlay, X(budget), Y(mi), 6.5, "var(--mix-accent)");
    pair.forEach((v, i) => {
      const x = X(v[1]), y = Y(v[2]);
      svg(overlay, "circle", { cx: x, cy: y, r: 8.5, fill: "var(--first-series)", stroke: "white", "stroke-width": 1 });
      label(overlay, x, y + 3.6, i === 0 ? "A" : "B", { fill: "white", "text-anchor": "middle", "font-size": 10, "font-weight": 700 });
    });
  };
}

function tableRow(body, values) {
  const row = body.insertRow();
  const heading = document.createElement("th");
  heading.scope = "row";
  heading.textContent = values[0];
  row.append(heading);
  for (const value of values.slice(1)) row.insertCell().textContent = value;
}

export function setupMixtures(data) {
  const rules = data.celebaRules;
  const vertices = data.tasks.CelebA.deterministic.CMI.folds[0];
  const low = vertices[0][1], high = rules.at(-1).cmi;
  // Include exact vertex and example budgets so keyboard users can reach them.
  const grid = Array.from({ length: 249 }, (_, i) => low + (high - low) * (i + 1) / 250);
  const budgets = Array.from(new Set([low, high, ...grid, ...vertices.map(v => v[1]), ...examples.map(p => p.budget)])).sort((a, b) => a - b);
  const input = byId("mix-budget");
  input.max = budgets.length - 1;
  const presets = byId("mix-presets");
  for (const p of examples) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = p.name + " · " + p.budget;
    button.addEventListener("click", () => choose(p.budget));
    presets.append(button);
  }
  function choose(budget) {
    input.value = budgets.indexOf(budget);
    update();
  }
  function update() {
    const budget = budgets[input.valueAsNumber];
    const point = pointAt(vertices, budget);
    const { left, right, weight, cmi, mi } = point;
    const units = metric(budget) + " nats";
    byId("mix-budget-value").value = units;
    input.setAttribute("aria-valuetext", units);
    examples.forEach((p, i) => presets.children[i].setAttribute("aria-pressed", String(p.budget === budget)));
    highlight(point);
    const body = byId("mix-rules");
    body.replaceChildren();
    const rightPercent = Math.round(10000 * weight);
    const parts = left === right ? [[left, 10000]] : [[left, 10000 - rightPercent], [right, rightPercent]];
    const example = examples.find(p => p.budget === budget);
    const selection = example ? example.name : "The selected point";
    const probabilities = parts.map(([v, percent], i) =>
      (i === 0 ? "A" : "B") + " (λ = " + v[0] + ") with probability " + (percent / 100).toFixed(2) + "%"
    );
    byId("mix-construction").textContent = selection + " uses " + probabilities.join(" and ") + ".";
    parts.forEach(([v, percent], i) => {
      const rule = rules.find(r => r.penalty === v[0]);
      const model = rule.penalty === 0 ? "ERM (λ = 0)" : "λ = " + rule.penalty;
      const name = (i === 0 ? "A" : "B") + " · " + model;
      tableRow(body, [name, rule.threshold.toFixed(4), (percent / 100).toFixed(2) + "%", metric(rule.cmi), metric(rule.mi)]);
    });
    const foot = byId("mix-total");
    foot.replaceChildren();
    tableRow(foot, [left === right ? "Single rule" : "Revealed mixture", "—", "100%", metric(cmi), metric(mi)]);
    const best = Math.max(...rules.filter(r => r.cmi <= budget).map(r => r.mi));
    byId("mix-comparison").textContent = left === right
      ? "The selected rule attains the best utility by itself and uses " + metric(cmi) + " nats of the available budget."
      : "The best single rule within this budget reaches " + metric(best) + " nats of utility. Mixing gains " + metric(mi - best) + " nats.";
  }
  let highlight = drawFrontier(rules, vertices, choose);
  choose(examples[1].budget);
  input.addEventListener("input", update);
  new ResizeObserver(() => {
    highlight = drawFrontier(rules, vertices, choose);
    highlight(pointAt(vertices, budgets[input.valueAsNumber]));
  }).observe(byId("mix-chart"));
}
