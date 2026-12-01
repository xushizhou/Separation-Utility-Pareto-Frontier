"""
Resampling check of Proposition 3.1 at the selected operating points.

For a real test fold the population CMI is unknown, so the proposition cannot be checked against truth. Here
each selected test policy's own test fold is taken as the population: drawing m rows WITH replacement makes the
predictor fixed and the draws i.i.d. from a known law, so the assumptions of Proposition 3.1 hold exactly and
the population CMI I and the leading coefficient b of that law are computable (b from the closed form, over
the law's support). For every selected policy (results/manuscript_figures/rr9t3_paper_cmi/
compact_tables_selected_by_fold.csv, raw test CMI > 1e-6) and m in M_GRID plus the realized fold size n, we draw
R samples and record
  * mean bias E[I_m] - I and its Monte Carlo standard error, against b/m          (part 1, bias)
  * the 95% quantile of |I_m - I| and its decay in m                              (part 2, rate)
  * the explicit bound 4D(1 + log(2/rho)) t_{m,delta}, delta = 0.05, and whether its
    precondition t_{m,delta} <= rho/2 holds, rho = p_min q_min of the declared alphabets (part 2, constant)

    python tools/check_estimator_rates.py                     # all six tasks, then the summary
    python tools/check_estimator_rates.py --datasets ACS-large  # one task (results are cached per task)
    python tools/check_estimator_rates.py --summarize-only
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperrepro.revised.final_results import archive_path                      # noqa: E402
from paperrepro.revised.prediction_archives import load_prediction_archive     # noqa: E402
from sepfair.metrics import soft_cmi_bias_estimate                             # noqa: E402

SRC = ROOT / "results" / "manuscript_figures" / "rr9t3_paper_cmi"
OUT = SRC / "rate_check"
DATASETS = ("COMPAS", "Adult", "Bank", "CelebA", "ACS", "ACS-large")
NAMES = {"COMPAS": "COMPAS", "Adult": "Adult", "Bank": "Bank", "CelebA": "CelebA", "ACS": "ACSOccupation",
         "ACS-large": "ACSOccupation-Large"}
M_GRID = (250, 500, 1000, 2000, 4000, 8000, 16000)
FIT_MIN_M = 1000          # m used for the 1/m bias fit and the decay exponent
R = 500                   # draws per (policy, m)
DELTA = 0.05
CHUNK = 4_000_000         # bincount elements per chunk


def entropies(J):
    """CMI I(U;Z|Y) for a batch of joints J[r, y, z, u]."""
    def H(a, axes):
        a = a.reshape(a.shape[0], -1) if axes is None else a.sum(axis=axes).reshape(a.shape[0], -1)
        return -(np.where(a > 0, a * np.log(np.where(a > 0, a, 1.0)), 0.0)).sum(1)
    return H(J, 2) + H(J, 3) - H(J, (2, 3)) - H(J, None)


def _cmi_rows(q, cell, K, G, ii):
    KU = q.shape[1]
    S = K * G * KU
    r = np.arange(len(ii))[:, None, None]
    flat = (r * S + cell[ii][:, :, None] * KU + np.arange(KU)).ravel()
    J = np.bincount(flat, weights=q[ii].ravel(), minlength=len(ii) * S).reshape(len(ii), K, G, KU)
    return entropies(J / ii.shape[1])


def full_cmi(q, cell, K, G):
    return float(_cmi_rows(q, cell, K, G, np.arange(len(cell))[None, :])[0])


def draw_cmi(q, cell, K, G, m, reps, rng):
    """CMI of `reps` samples of size m drawn with replacement; indices are generated chunk by chunk."""
    out = np.empty(reps)
    per = max(1, CHUNK // (m * q.shape[1]))
    for s in range(0, reps, per):
        k = min(per, reps - s)
        out[s:s + k] = _cmi_rows(q, cell, K, G, rng.integers(0, len(cell), size=(k, m)))
    return out


def check_policy(row, K, G):
    with load_prediction_archive(archive_path(row.prediction_archive)) as a:
        q, y, z = a["pmf"].astype(float), a["y"].astype(int).ravel(), a["z"].astype(int).ravel()
    q = q / q.sum(1, keepdims=True)
    n, KU = len(y), q.shape[1]
    cell = y * G + z
    I = full_cmi(q, cell, K, G)
    b = float(soft_cmi_bias_estimate(q, y, z, K, G) * n)
    J = np.bincount((cell[:, None] * KU + np.arange(KU)).ravel(), weights=q.ravel(),
                    minlength=K * G * KU).reshape(K, G, KU) / n
    py = J.sum((1, 2))
    p_min = float(py.min())
    q_min = float((J / np.where(py > 0, py, 1.0)[:, None, None]).min()) if p_min > 0 else 0.0
    rho, D = p_min * q_min, K * G * KU
    rng = np.random.default_rng(zlib.crc32(f"{row.dataset}|{row.method}|{row.policy}|{row.fold}|{row.seed_key}".encode()))
    recs = []
    for m in sorted(set(M_GRID) | {n}):
        v = draw_cmi(q, cell, K, G, m, R, rng)
        dev = np.abs(v - I)
        t = np.sqrt(np.log(2 * D / DELTA) / (2 * m))
        ok = bool(rho > 0 and t <= rho / 2)
        bound = 4 * D * (1 + np.log(2 / rho)) * t if rho > 0 else np.inf
        recs.append({"dataset": row.dataset, "method": row.method, "policy": row.policy, "fold": int(row.fold),
                     "lambda": row["lambda"] if isinstance(row, pd.Series) else row.lam, "n": n, "m": m,
                     "is_realized_n": m == n, "I_pop": I, "b_pop": b, "rho": rho, "D": D,
                     "mean": v.mean(), "sd": v.std(ddof=1), "mean_bias": v.mean() - I,
                     "se_bias": v.std(ddof=1) / np.sqrt(R), "b_over_m": b / m, "q95_dev": float(np.quantile(dev, .95)),
                     "bound": bound, "precondition": ok,
                     "covered": float((dev <= bound).mean()) if ok else np.nan})
    return recs


def run(datasets):
    sel = pd.read_csv(SRC / "compact_tables_selected_by_fold.csv", low_memory=False)
    sel = sel[sel.cmi_raw > 1e-6].rename(columns={"lambda": "lam"})
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        K, G = (20, 9) if ds.startswith("ACS") else (2, 2)
        rows = []
        for r in sel[sel.dataset == ds].itertuples():
            rows += check_policy(r, K, G)
        pd.DataFrame(rows).to_csv(OUT / f"by_policy_m_{ds}.csv", index=False)
        print(f"{ds}: {sel[sel.dataset == ds].shape[0]} policies", flush=True)


def per_policy(d):
    out = []
    for key, g in d.groupby(["dataset", "method", "policy", "fold"], sort=False):
        f = g[g.m >= FIT_MIN_M]
        x, yv, w = 1.0 / f.m.values, f.mean_bias.values, 1.0 / np.maximum(f.se_bias.values, 1e-15) ** 2
        b_fit = float((w * x * yv).sum() / (w * x * x).sum())
        se_fit = float(1.0 / np.sqrt((w * x * x).sum()))
        slope = float(np.polyfit(np.log(f.m), np.log(np.maximum(f.q95_dev, 1e-300)), 1)[0])
        nr = g[g.is_realized_n].iloc[0]
        out.append({"dataset": key[0], "method": key[1], "policy": key[2], "fold": key[3], "n": int(nr.n),
                    "I_pop": nr.I_pop, "b_pop": nr.b_pop, "b_fit": b_fit, "b_fit_se": se_fit,
                    "ratio_fit": b_fit / nr.b_pop if abs(nr.b_pop) > 1e-12 else np.nan,
                    "ratio_at_n": nr.mean_bias / nr.b_over_m if abs(nr.b_pop) > 1e-12 else np.nan,
                    "decay_exponent": slope, "q95_at_n": nr.q95_dev, "bound_at_n": nr.bound,
                    "precondition_at_n": bool(nr.precondition), "rho": nr.rho,
                    "covered_all": bool(g.covered.dropna().eq(1.0).all()), "bound_applicable_m": int(g.precondition.sum())})
    return pd.DataFrame(out)


def summarize():
    d = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("by_policy_m_*.csv"))], ignore_index=True)
    P = per_policy(d)
    P.to_csv(OUT / "by_policy.csv", index=False)
    rows = []
    for ds in DATASETS:
        for pol in ("deterministic", "randomized"):
            g = P[(P.dataset == ds) & (P.policy == pol)]
            if g.empty:
                continue
            r = g.ratio_fit.dropna()
            enough = len(r) >= 3                      # ratios need a nonzero closed-form b; report with >= 3 policies
            rows.append({"dataset": NAMES[ds], "policy": "R" if pol == "randomized" else "D", "points": len(g),
                         "nonzero_b": len(r),
                         "ratio_med": r.median() if enough else np.nan,
                         "ratio_q25": r.quantile(.25) if enough else np.nan,
                         "ratio_q75": r.quantile(.75) if enough else np.nan,
                         "ratio_at_n_med": g.ratio_at_n.dropna().median() if enough else np.nan,
                         "exponent_med": g.decay_exponent.median(), "q95_at_n_med": g.q95_at_n.median(),
                         "bound_at_n_med": g.bound_at_n.replace(np.inf, np.nan).median(),
                         "precondition_share": g.precondition_at_n.mean(),
                         "covered_all": bool(g.covered_all.all())})
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary.csv", index=False)
    pct = lambda x: f"{x:.0%}".replace("%", r"\%")
    fmt_b = lambda x: "n/a" if not np.isfinite(x) else (f"{x:.1f}" if x < 1e3 else f"{x:.1e}".replace("e+0", r"\times10^{") + "}")
    lines = [r"\begin{tabular}{llrcrrrrr}", r"\toprule",
             r" & & & \multicolumn{2}{c}{Resampled bias / $(b/m)$} & Decay & 95\% dev.\ at $n$ & Bound expression & Precond. \\",
             r"Dataset & Policy & Points & fit, median [IQR] & at $n$ & exponent & ($10^{-4}$ nats) & (nats) & holds \\",
             r"\midrule"]
    for r in S.itertuples():
        ratio = ("--" if not np.isfinite(r.ratio_med) else f"{r.ratio_med:.2f} [{r.ratio_q25:.2f}, {r.ratio_q75:.2f}]")
        at_n = "--" if not np.isfinite(r.ratio_at_n_med) else f"{r.ratio_at_n_med:.2f}"
        bnd = "n/a" if not np.isfinite(r.bound_at_n_med) else f"{r.bound_at_n_med:.1f}"
        lines.append(" & ".join([r.dataset, r.policy, str(r.points), ratio, at_n, f"${r.exponent_med:.2f}$",
                                 f"{1e4 * r.q95_at_n_med:.2f}", bnd, pct(r.precondition_share)]) + r" \\")
    (OUT / "rate_check.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))
    binary = P[~P.dataset.str.startswith("ACS")]
    acs = P[P.dataset.str.startswith("ACS")]
    key = {
        "draws_per_m": R, "m_grid": list(M_GRID), "fit_min_m": FIT_MIN_M, "delta": DELTA,
        "policies": int(len(P)), "binary_policies": int(len(binary)),
        "binary_ratio_fit_median": float(binary.ratio_fit.median()),
        "binary_ratio_fit_iqr": [float(binary.ratio_fit.quantile(.25)), float(binary.ratio_fit.quantile(.75))],
        "binary_exponent_range_of_group_medians": [float(S[~S.dataset.str.startswith("ACS")].exponent_med.min()),
                                                   float(S[~S.dataset.str.startswith("ACS")].exponent_med.max())],
        "binary_bound_at_n_range": [float(binary.bound_at_n.replace(np.inf, np.nan).min()),
                                    float(binary.bound_at_n.replace(np.inf, np.nan).max())],
        "binary_q95_at_n_range": [float(binary.q95_at_n.min()), float(binary.q95_at_n.max())],
        "binary_bound_over_q95_min": float((binary.bound_at_n / binary.q95_at_n).replace(np.inf, np.nan).min()),
        "binary_precondition_share_at_n": float(binary.precondition_at_n.mean()),
        "bound_covers_all_draws_when_applicable": bool(P.covered_all.all()),
        "acs_ratio_at_n_by_task_policy": {f"{k[0]}|{k[1]}": float(v) for k, v in
                                          acs.groupby(["dataset", "policy"]).ratio_at_n.median().items()},
        "acs_ratio_fit_by_task_policy": {f"{k[0]}|{k[1]}": float(v) for k, v in
                                         acs.groupby(["dataset", "policy"]).ratio_fit.median().items()},
        "acs_precondition_share_at_n": float(acs.precondition_at_n.mean()) if len(acs) else None,
    }
    (OUT / "key_numbers.json").write_text(json.dumps(key, indent=2) + "\n")
    print(S.to_string(index=False))
    print(json.dumps(key, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    if not a.summarize_only:
        run(a.datasets)
    summarize()


if __name__ == "__main__":
    main()
