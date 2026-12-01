// Saved vertex columns: penalty, validation CMI, validation MI, test CMI, test MI.
// Interpolate on validation CMI within each split before averaging held-out metrics.
export function atBudget(folds, budget) {
  let feasible = 0;
  let violation = 0;
  let utility = 0;
  for (const vertices of folds) {
    if (budget < vertices[0][1]) continue;
    const right = vertices.findIndex(vertex => vertex[1] > budget);
    const left = right === -1 ? vertices.at(-1) : vertices[right - 1];
    const next = right === -1 ? left : vertices[right];
    const weight = right === -1 ? 0 : (budget - left[1]) / (next[1] - left[1]);
    violation += left[3] + weight * (next[3] - left[3]);
    utility += left[4] + weight * (next[4] - left[4]);
    feasible++;
  }
  return feasible === 5
    ? { feasible, point: [violation / feasible, utility / feasible] }
    : { feasible, point: null };
}

// The budget grid and endpoints used for the paper's middle-row curves.
const grid = Array.from({ length: 600 }, (_, i) => 10 ** (-6 + 6 * i / 599));

export function paperCurve(folds) {
  const start = Math.max(...folds.map(vertices => vertices[0][1]));
  const stop = Math.max(...folds.map(vertices => vertices.at(-1)[1]));
  const budgets = Array.from(new Set([start, ...[0, ...grid].filter(b => b > start && b < stop), stop]));
  return budgets.map(budget => atBudget(folds, budget).point);
}
