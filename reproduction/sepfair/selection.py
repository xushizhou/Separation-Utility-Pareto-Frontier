"""
Operating-point selection and reporting.

`select_operating_points` chooses, per method / fold / budget, the grid value with the
best *validation* utility among those whose *validation* violation meets the budget,
then reports that value's *test* metrics.  `oracle=True` reproduces the original
protocol (selection on test-fold means) so the optimism gap can be shown.
Constant/degenerate predictors are legitimate frontier endpoints and included by
default. Exclusion is an explicitly requested sensitivity analysis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["dataset", "method", "value", "det_lam", "fold", "policy"]
REF_METHOD = "ERM (X,Z)"


def add_reference_columns(df: pd.DataFrame, frac: float = 0.1) -> pd.DataFrame:
    """
    For every row, compare its utility with ERM (X,Z) on the same dataset/fold/split/policy:
      mi_ratio  = I(Yhat;Y) / I(Yhat;Y)_ERM
      uninformative = mi_ratio < frac  (e.g. a posterior squeezed toward a constant, whose
                      randomized policy is fair only because it is nearly a coin flip)
    Selection excludes degenerate OR uninformative points by default.
    """
    df = df.copy()
    if "det_lam" not in df:
        df["det_lam"] = np.nan
    ref = df[(df["method"] == REF_METHOD)]
    ref = ref[(ref["policy"] == "randomized") | (ref["det_lam"].fillna(0) == 0)]
    ref = ref.groupby(["dataset", "fold", "split", "policy"])["mi"].mean().rename("mi_ref")
    df = df.merge(ref.reset_index(), on=["dataset", "fold", "split", "policy"], how="left")
    df["mi_ratio"] = df["mi"] / df["mi_ref"]
    df["uninformative"] = (df["mi_ratio"] < frac).fillna(False)
    df["excluded"] = df["degenerate"].astype(bool) | df["uninformative"].astype(bool)
    return df


def _pivot(df, split):
    return df[df["split"] == split].copy()


def select_operating_points(df: pd.DataFrame, *, constraint: str = "eo_gap_max",
                            budgets=(0.01, 0.02, 0.05), targets=("acc", "auroc"),
                            policies=("randomized", "deterministic"),
                            exclude_degenerate: bool = False, oracle: bool = False) -> pd.DataFrame:
    sel_split = "test" if oracle else "val"
    df = df.copy()
    df["value"] = df["value"].astype(float).fillna(-1.0)  # single-point methods
    if "det_lam" not in df:
        df["det_lam"] = np.nan
    df["det_lam"] = df["det_lam"].astype(float).fillna(-1.0)
    if "excluded" not in df:
        df["excluded"] = df["degenerate"].astype(bool)
    if oracle:
        return _oracle_selection(df, constraint, budgets, targets, policies, exclude_degenerate)
    V, T = _pivot(df, sel_split), _pivot(df, "test")
    if V.empty:
        raise ValueError("Validation rows required; refusing test-selection fallback")
    if df.duplicated(KEYS + ["split"]).any():
        raise ValueError("Duplicate candidate/split rows; resolve cache versions before selection")
    T = T.set_index(KEYS)
    out = []
    for (ds, method, pol), g in V[V["policy"].isin(policies)].groupby(["dataset", "method", "policy"]):
        if constraint not in g or g[constraint].isna().all():
            continue
        for b in budgets:
            for tgt in targets:
                per_fold = []
                for fold in sorted(df.loc[df.dataset == ds, "fold"].unique()):
                    gf = g[g.fold == fold]
                    cand = gf[gf[constraint] <= b]
                    if exclude_degenerate:
                        cand = cand[~cand["excluded"].astype(bool)]
                    if cand.empty or cand[tgt].isna().all():
                        per_fold.append(None)
                        continue
                    best = cand.dropna(subset=[tgt]).sort_values([tgt, constraint, "value", "det_lam"],
                                                                ascending=[False, True, True, True], kind="stable").iloc[0]
                    key = (ds, method, best["value"], best["det_lam"], fold, pol)
                    if key not in T.index:
                        per_fold.append(None)
                        continue
                    tr = T.loc[key]
                    per_fold.append({"fold": fold, "value": best["value"], "det_lam": best["det_lam"], "test_target": tr[tgt],
                                     "test_constraint": tr[constraint],
                                     "val_target": best[tgt], "val_constraint": best[constraint],
                                     "test_meets_budget": bool(tr[constraint] <= b)})
                ok = [p for p in per_fold if p is not None]
                row = {"dataset": ds, "method": method, "policy": pol, "constraint": constraint,
                       "budget": b, "target": tgt, "selected_on": "same-fold inner validation",
                       "folds_feasible": len(ok), "folds_total": len(per_fold)}
                if ok:
                    tt = np.array([p["test_target"] for p in ok], float)
                    tc = np.array([p["test_constraint"] for p in ok], float)
                    row.update({"test_target_mean": tt.mean(), "test_target_sd": tt.std(ddof=1) if len(tt) > 1 else 0.0,
                                "test_constraint_mean": tc.mean(),
                                "test_constraint_sd": tc.std(ddof=1) if len(tc) > 1 else 0.0,
                                "share_folds_test_meets_budget": float(np.mean([p["test_meets_budget"] for p in ok])),
                                "values_selected": ",".join(f"fold{p['fold']}:{p['value']:g}" for p in ok),
                                "det_lams_selected": ",".join(f"fold{p['fold']}:{p['det_lam']:g}" for p in ok),
                                "share_all_folds_test_meets_budget": float(sum(p["test_meets_budget"] for p in ok) / len(per_fold))})
                else:
                    row["note"] = "no validation-feasible point" if not exclude_degenerate else "no non-trivial validation-feasible point"
                out.append(row)
    return pd.DataFrame(out)


def _oracle_selection(df, constraint, budgets, targets, policies, exclude_degenerate):
    """Original protocol: one operating point per method chosen on fold-MEAN test results."""
    T = df[(df["split"] == "test") & df["policy"].isin(policies)]
    out = []
    for (ds, method, pol), g in T.groupby(["dataset", "method", "policy"]):
        if constraint not in g or g[constraint].isna().all():
            continue
        agg = g.groupby(["value", "det_lam"]).agg(c=(constraint, "mean"), excl=("excluded", "mean"),
                                                  **{f"t_{t}": (t, "mean") for t in targets},
                                                  **{f"sd_{t}": (t, "std") for t in targets},
                                                  n=("fold", "nunique")).reset_index()
        for b in budgets:
            for tgt in targets:
                cand = agg[agg["c"] <= b]
                if exclude_degenerate:
                    cand = cand[cand["excl"] < 0.5]
                row = {"dataset": ds, "method": method, "policy": pol, "constraint": constraint,
                       "budget": b, "target": tgt, "selected_on": "descriptive oracle on test fold means; not deployable"}
                if cand.empty:
                    row["note"] = "no non-trivial feasible point"
                else:
                    best = cand.loc[cand[f"t_{tgt}"].idxmax()]
                    row.update({"test_target_mean": best[f"t_{tgt}"], "test_target_sd": best[f"sd_{tgt}"],
                                "test_constraint_mean": best["c"], "folds_feasible": int(best["n"]),
                                "values_selected": f"{best['value']:g}"})
                out.append(row)
    return pd.DataFrame(out)


def optimism_gap(df, **kw) -> pd.DataFrame:
    """Test utility under oracle (test) selection minus validation selection."""
    a = select_operating_points(df, oracle=False, **kw)
    b = select_operating_points(df, oracle=True, **kw)
    on = ["dataset", "method", "policy", "constraint", "budget", "target"]
    keep = on + ["test_target_mean", "share_folds_test_meets_budget", "values_selected"]
    a = a[[c for c in keep if c in a]]
    b = b[[c for c in on + ["test_target_mean", "values_selected"] if c in b]]
    m = a.merge(b, on=on, suffixes=("_val", "_oracle"), how="outer")
    m["optimism"] = m["test_target_mean_oracle"] - m["test_target_mean_val"]
    return m


def frontier_curves(df, *, split="test", policy="randomized", x="cmi", y="mi", det_lam=0.0):
    d = df[(df["split"] == split) & (df["policy"] == policy)]
    if policy == "deterministic" and "det_lam" in d:
        d = d[d["det_lam"].isna() | (d["det_lam"] == det_lam)]   # one threshold rule per curve
    flag = "excluded" if "excluded" in d else "degenerate"
    g = d.groupby(["dataset", "method", "value"], dropna=False)
    agg = g.agg(x_mean=(x, "mean"), x_sd=(x, "std"), y_mean=(y, "mean"), y_sd=(y, "std"),
                n_folds=("fold", "nunique"),
                degenerate_share=(flag, "mean")).reset_index()
    agg["interpretation"] = "descriptive grid sweep; not validation-selected performance"
    return agg


def upper_concave_envelope(x, y):
    """Upper concave envelope of the Pareto-efficient points (max y at violation <= x)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) == 0:
        return np.array([]), np.array([])
    o = np.lexsort((-y, x))
    x, y = x[o], y[o]
    px, py, best = [], [], -np.inf
    for xi, yi in zip(x, y):
        if yi > best:
            px.append(xi); py.append(yi); best = yi
    hull = []
    for p in zip(px, py):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    hx, hy = zip(*hull)
    return np.array(hx), np.array(hy)


def budget_attainment(df, method="CMI-dual (budget)", constraint="cmi"):
    d = df[(df["method"] == method) & (df["policy"] == "randomized")]
    piv = d.pivot_table(index=["dataset", "value", "fold"], columns="split",
                        values=[constraint, "acc", "mi"]).reset_index()
    piv.columns = ["_".join([c for c in col if c]) for col in piv.columns]
    piv = piv.rename(columns={"value": "eps_target"})
    piv["test_meets_target"] = piv[f"{constraint}_test"] <= piv["eps_target"]
    return piv


def runtime_table(df):
    d = df[(df["split"] == "test") & (df["policy"] == "randomized")]
    cols = [c for c in ["info_runtime_sec", "info_sec_per_epoch"] if c in d]
    return d.groupby(["dataset", "method"])[cols].agg(["mean", "std"]).round(2)


def to_latex_table(sel: pd.DataFrame, path=None, digits=4):
    s = sel.copy()
    def fmt(r):
        if r.get("note") or not np.isfinite(r.get("test_target_mean", np.nan)):
            return "--"
        return f"{r['test_target_mean']:.{digits}f} $\\pm$ {r['test_target_sd']:.{digits}f}"
    s["cell"] = s.apply(fmt, axis=1)
    tab = s.pivot_table(index=["method"], columns=["policy", "target", "budget"], values="cell",
                        aggfunc="first")
    tex = tab.to_latex(escape=False)
    if path:
        open(path, "w").write(tex)
    return tex
