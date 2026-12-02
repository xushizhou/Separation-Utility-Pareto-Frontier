export const byId = id => document.getElementById(id);
const namespace = "http://www.w3.org/2000/svg";
export const sourceRoot = "https://github.com/xushizhou/Separation-Utility-Pareto-Frontier/blob/main/reproduction/";
const styledMethods = new Set(["Adversarial", "FairDRO", "FairDummy", "FR-Train", "InfoFair"]);
export const methodLabel = name => styledMethods.has(name) ? name + "-style" : name;

export function options(select, choices, preferred) {
  select.replaceChildren(...choices.map(([key, label]) => new Option(label, key)));
  if (choices.some(([key]) => key === preferred)) select.value = preferred;
}

export function svg(parent, tag, attributes, content) {
  const element = document.createElementNS(namespace, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (content !== undefined) element.textContent = content;
  parent.append(element);
  return element;
}

export function line(parent, x1, y1, x2, y2, stroke, extras = {}) {
  return svg(parent, "line", { x1, y1, x2, y2, stroke, ...extras });
}

export function label(parent, x, y, value, extras = {}) {
  return svg(parent, "text", { x, y, fill: "var(--muted)", "font-size": 11, ...extras }, value);
}

export function metric(value) {
  if (value === 0) return "0";
  if (Math.abs(value) < 1e-14) return "≈0";
  if (Math.abs(value) < 0.000001) return value.toExponential(2);
  return value.toFixed(6);
}

export function scaleStep(maximum) {
  const approximate = maximum / 4;
  const power = 10 ** Math.floor(Math.log10(approximate));
  return power * [1, 2, 2.5, 5, 10].find(step => step >= approximate / power);
}
