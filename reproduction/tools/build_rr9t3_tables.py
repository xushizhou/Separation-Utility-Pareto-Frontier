"""
Validation-selected compact tables (manuscript Appendix, Tables "compact operating points") rebuilt from the
final audited results, with the soft-count bias diagnostics of Proposition 3.1 attached to the SAME selected
candidates, plus a half-sample check of the leading term at the realized test-fold sizes.

Selection (default, --constraint cmi): within each outer fold, for each method and policy, maximize validation
accuracy subject to raw validation CMI <= --budget (default 0.001 nats) on all six tasks; ties by lower
violation, then smaller trade-off value (paperrepro.revised.analysis.selected_fold_points). This is the
constrained problem "best performance under a CMI budget", restricted to each method's trained candidates.
--constraint eo reproduces the earlier rule for the binary tasks (validation EO gap <= 0.05). The test fold is
only evaluated. For each selected test policy we report raw soft-count CMI, the signed leading term b_hat/n
from its own fold, and the corrected value raw - b_hat/n (no clipping; corrected within each fold before
averaging). The half-sample check estimates b/n without the formula: mean CMI over random half test folds
minus the full-fold CMI (E[I_m] ~ I + b/m, so E[I_{n/2}] - E[I_n] ~ b/n).

Placement (default --placement r3, as in notebooks/R3_manuscript_figures.ipynb): ExpGrad's randomized row is the
soft mixture of its base networks; Fairlearn's ExpGrad policy and the Threshold Optimizer policy, which randomize
over hard decisions, are listed with the decision rules (policy D). --placement native keeps the earlier rows.

    python tools/build_rr9t3_tables.py --methods paper       # -> results/manuscript_figures/rr9t3_paper_cmi/
    python tools/build_rr9t3_tables.py --methods paper --constraint eo --placement native   # earlier tables
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperrepro.revised import analysis as A, config as C                     # noqa: E402
from paperrepro.revised.final_results import final_rows, archive_path, DATASETS  # noqa: E402
from paperrepro.revised.prediction_archives import load_prediction_archive    # noqa: E402

OUT = ROOT / "results" / "manuscript_figures" / "rr9t3"
PAPER_METHODS = ["CMI", "CMI (stratified)", "ERM-Deep (X)", "ERM-Deep ([Z|X])", "ExpGrad", "ExpGrad (soft mixture)", "Adversarial",
                 "FR-Train", "FairDRO", "FairDummy", "InfoFair", "FERMI", "FairProjection", "ThresholdOptimizer",
                 "ThresholdOptimizer (deterministic)", "Uniform random"]
STOCHASTIC_RULES = ["ExpGrad", "ThresholdOptimizer"]   # decision rules that randomize over hard decisions (r3)
METHODS = None        # set by --methods
CONSTRAINT = "cmi"    # set by --constraint (binary tasks; ACS always uses CMI)
BUDGET = 0.001        # set by --budget
PLACEMENT = "r3"      # set by --placement
CMI = "cmi_yhat_z_given_y"
HALVES = 100          # balanced random partitions of each selected test fold
LABEL = {
    ("CMI", None): "CMI", ("CMI (stratified)", None): "CMI (stratified)", ("Adversarial", None): "Adversarial-style", ("FR-Train", None): "FR-Train-style",
    ("FairDRO", None): "FairDRO-style", ("FairDummy", None): "FairDummy-style", ("InfoFair", None): "InfoFair-style",
    ("ERM-Deep (X)", None): "ERM (X)", ("ERM-Deep ([Z|X])", None): "ERM (X,Z)", ("FERMI", None): "FERMI",
    ("FairProjection", None): "FairProjection",
    ("ThresholdOptimizer", None): "TO", ("ThresholdOptimizer (deterministic)", None): "TO argmax",
    ("ExpGrad", "randomized"): "ExpGrad (Fairlearn policy)", ("ExpGrad", "deterministic"): "ExpGrad argmax",
    ("ExpGrad (soft mixture)", None): "ExpGrad (soft mixture)",
    ("FR-Train EO+robust [adaptation]", None): "FR EO+robust (adapt.)",
    ("FairDRO (author-code port)", None): "FairDRO (author port)",
    ("InfoFair EO (author-code adaptation)", None): "InfoFair EO (adapt.)",
    ("FairDummy (author-code port)", None): "Fair Dummies (author port)", ("Uniform random", None): "Uniform random",
}
LABEL_R3 = {("ExpGrad", "deterministic"): "ExpGrad (Fairlearn)", ("ExpGrad (soft mixture)", None): "ExpGrad (soft mix.)",
            ("ThresholdOptimizer", "deterministic"): "TO (Fairlearn)"}


def label(method, policy):
    lab = {**LABEL, **LABEL_R3} if PLACEMENT == "r3" else LABEL
    return lab.get((method, policy), lab.get((method, None), method))


def place(d):
    """R3 placement: soft mixture in the randomized rows; Fairlearn's stochastic policies with the decision rules."""
    if PLACEMENT != "r3":
        return d
    d = d[d.method != "ThresholdOptimizer (deterministic)"].copy()
    d.loc[d.method == "ThresholdOptimizer", "policy"] = "deterministic"
    eg, egs = d.method == "ExpGrad", d.method == "ExpGrad (soft mixture)"
    d = d[~(eg & (d.policy == "deterministic")) & ~(egs & (d.policy == "deterministic"))].copy()
    d.loc[d.method == "ExpGrad", "policy"] = "deterministic"
    if d.duplicated(["method", "lambda", "fold", "policy", "split"]).any():
        raise ValueError("duplicate rows after R3 placement")
    return d


def soft_cmi(q, y, z, K, G):
    J = np.zeros((K, G, q.shape[1]))
    np.add.at(J, (y, z), q)
    J /= len(y)

    def H(a):
        a = a[a > 0]
        return -(a * np.log(a)).sum()
    return H(J.sum(1)) + H(J.sum(2)) - H(J.sum((1, 2))) - H(J)


_HALF = {}


def _HALF_CACHE():
    """results/shipped/half_sample_bias.csv: half-sample estimates of the selected test policies, computed from
    their prediction archives by this function (used only when the archives are absent)."""
    if not _HALF:
        c = pd.read_csv(ROOT / "results" / "shipped" / "half_sample_bias.csv")
        _HALF.update(dict(zip(c.seed_key, c.half_sample_bias)))
    return _HALF


def half_sample_bias(row, K, G, rng=None):
    """Mean over HALVES balanced random partitions (A, B) of {F(A) + F(B)}/2 - F(full); estimates b/n.

    The seed depends only on the candidate, so the value does not change with the set of other rows."""
    path = archive_path(row.prediction_archive)
    if not Path(path).exists():                      # quick mode: value shipped with the package
        return _HALF_CACHE()[row.seed_key]
    with load_prediction_archive(path) as a:
        q, y, z = a["pmf"].astype(float), a["y"].astype(int).ravel(), a["z"].astype(int).ravel()
    q = q / q.sum(1, keepdims=True)
    n = len(y)
    rng = np.random.default_rng(zlib.crc32(row.seed_key.encode()))
    full, vals = soft_cmi(q, y, z, K, G), []
    for _ in range(HALVES):
        p = rng.permutation(n)
        A_, B_ = p[: n // 2], p[n // 2:]
        vals.append(0.5 * (soft_cmi(q[A_], y[A_], z[A_], K, G) + soft_cmi(q[B_], y[B_], z[B_], K, G)) - full)
    return float(np.mean(vals))


def build(dataset, rng):
    acs = dataset.startswith("ACS")
    K, G = (20, 9) if acs else (2, 2)
    use_cmi = acs or CONSTRAINT == "cmi"
    budget, constraint = (BUDGET, CMI) if use_cmi else (0.05, "eo_gap")
    d = final_rows(dataset)
    if METHODS is not None:
        d = d[d.method.isin(METHODS)]
    d = A.add_flags(place(d))
    targets = ("acc", "auroc", "mi_yhat_y") if "mi_yhat_y" in d else ("acc", "auroc")
    allb = [A.select(d, dataset=dataset, constraint=CMI, thresholds=C.CMI_BUDGETS, targets=targets,
                     expected_folds=list(range(5)))]
    if not acs:
        allb.append(A.select(d, dataset=dataset, constraint="eo_gap", thresholds=C.TABLE_EO, targets=("acc", "auroc"),
                             expected_folds=list(range(5))))
    allb = pd.concat(allb, ignore_index=True)
    pts = A.selected_fold_points(d, dataset=dataset, constraint=constraint, thresholds=[budget], targets=("acc",),
                                 expected_folds=list(range(5)))
    test = d[d.split == "test"].copy()
    test["_lk"] = pd.to_numeric(test["lambda"]).fillna(-1.0).round(8)
    pts["_lk"] = pd.to_numeric(pts["lambda"]).fillna(-1.0).round(8)
    ev = pts[pts.status == "evaluated"].merge(
        test[["method", "policy", "fold", "_lk", "acc", "eo_gap", "cmi_raw", "cmi_soft_bias_signed",
              "cmi_bias_corrected_signed", "cmi_bias_valid", "cmi_bias_min_cell", "n_eval", "prediction_archive",
              "row_source"]],
        on=["method", "policy", "fold", "_lk"], how="left", validate="many_to_one")
    ev["seed_key"] = [f"{dataset}|{m}|{p}|{f}|{k:.8f}" for m, p, f, k in zip(ev.method, ev.policy, ev.fold, ev["_lk"])]
    ev["half_sample_bias"] = [half_sample_bias(r, K, G) for r in ev.itertuples()]
    ev["hard_count_reference"] = K * (K - 1) * (G - 1) / 2 / ev["n_eval"]
    ev["one_hot"] = (ev.policy == "deterministic") & ~ev.method.isin(STOCHASTIC_RULES if PLACEMENT == "r3" else [])
    ev["meets_raw"] = ev["cmi_raw"] <= BUDGET
    ev["meets_corrected"] = ev["cmi_bias_corrected_signed"] <= BUDGET
    rows = []
    for (m, p), g in pts.groupby(["method", "policy"], sort=True):
        e = ev[(ev.method == m) & (ev.policy == p)]
        rows.append({"dataset": dataset, "method": m, "policy": p, "label": label(m, p), "n_folds": len(e),
                     "n_total": g.fold.nunique(), "acc_mean": e.acc.mean(), "acc_std": e.acc.std(),
                     "eo_mean": e.eo_gap.mean(), "violation_mean": e.test_constraint.mean(),
                     "attainment": e.test_meets.mean(),
                     "cmi_raw": e.cmi_raw.mean(), "bias": e.cmi_soft_bias_signed.mean(),
                     "cmi_corrected": e.cmi_bias_corrected_signed.mean(),
                     "half_sample_bias": e.half_sample_bias.mean(),
                     "attain_raw_cmi": e.meets_raw.mean(), "attain_corrected_cmi": e.meets_corrected.mean(),
                     "screen_pass": int(e.cmi_bias_valid.astype(bool).sum()),
                     "n_test_min": e.n_eval.min(), "n_test_max": e.n_eval.max(),
                     "sources": "; ".join(sorted(set(e.row_source.dropna())))})
    return pd.DataFrame(rows), ev, allb


def f3(x):  # nats -> 10^-3 nats, signed; exact zeros and rounding-level values print as 0.000
    if not np.isfinite(x):
        return "--"
    return "0.000" if abs(1e3 * x) < 5e-4 else f"{1e3 * x:.3f}"


def table_tex(s, dataset):
    acs = dataset.startswith("ACS")
    eo_col = not acs
    head = ["Method", "Policy", "Test accuracy"] + (["EO gap"] if eo_col else []) + \
           ["CMI raw", r"$\widehat b/n$", "CMI corr.", "Feasible", "Attain."]   # attainment shown as raw/corr.
    lines = [r"\begin{tabular}{ll" + "r" * (len(head) - 2) + "}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    for r in s.sort_values(["label", "policy"]).itertuples():
        n = int(r.n_folds)
        acc = "--" if not n else (f"${r.acc_mean:.4f} \\pm {r.acc_std:.4f}$" if n > 1 else f"${r.acc_mean:.4f}$")
        pol = "R" if r.policy == "randomized" else "D"
        att = "--" if not n else f"{r.attain_raw_cmi:.0%}/{r.attain_corrected_cmi:.0%}".replace("%", r"\%")
        cells = [r.label, pol, acc]
        if eo_col:
            cells.append("--" if not n else ("0" if abs(r.eo_mean) < 1e-12 else f"{r.eo_mean:.4f}"))
        cells += [f3(r.cmi_raw) if n else "--", f3(r.bias) if n else "--", f3(r.cmi_corrected) if n else "--",
                  f"{n}/{int(r.n_total)}", att]
        lines.append(" & ".join(c.replace("&", r"\&").replace("|", "$|$") if i == 0 else c
                                for i, c in enumerate(cells)) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def bias_summary(ev_all):
    rows = []
    names = {"COMPAS": "COMPAS", "Adult": "Adult", "Bank": "Bank", "CelebA": "CelebA", "ACS": "ACSOccupation",
             "ACS-large": "ACSOccupation-Large"}
    for (ds, pol), e in ev_all.groupby(["dataset", "policy"], sort=False):
        e = e[e.cmi_raw > 1e-6]          # constant or exactly Z-independent policies carry no bias information
        if e.empty:
            continue
        rows.append({"dataset": names[ds], "policy": "R" if pol == "randomized" else "D",
                     "n_test": int(e.n_eval.median()), "points": len(e),
                     "raw": e.cmi_raw.median(), "bias": e.cmi_soft_bias_signed.median(),
                     "half": e.half_sample_bias.median(), "share": (e.cmi_soft_bias_signed / e.cmi_raw).median(),
                     "negative": (e.cmi_bias_corrected_signed < 0).mean(),
                     "hard": e.hard_count_reference.median(), "screen": e.cmi_bias_valid.astype(bool).mean(),
                     "corr": np.corrcoef(e.cmi_soft_bias_signed, e.half_sample_bias)[0, 1] if len(e) > 2 else np.nan})
    s = pd.DataFrame(rows)
    f4 = lambda x: "--" if not np.isfinite(x) else ("0.00" if abs(1e4 * x) < 5e-3 else f"{1e4 * x:.2f}")
    pct = lambda x: f"{x:.0%}".replace("%", r"\%")
    lines = [r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
             r"Dataset & Policy & $n_{\rm test}$ & Points & Raw CMI & $\widehat b/n$ & Half-sample & "
             r"Hard-count & $\widehat b/(n\widehat I_{\rm raw})$ & $\widehat I_{\rm bc}<0$ & Screen \\",
             r" & & & & \multicolumn{4}{c}{(median, $10^{-4}$ nats)} & median & & pass \\", r"\midrule"]
    for r in s.itertuples():
        lines.append(" & ".join([r.dataset, r.policy, f"{r.n_test:,}".replace(",", "{,}"), str(r.points), f4(r.raw),
                                 f4(r.bias), f4(r.half), f4(r.hard), pct(r.share), pct(r.negative),
                                 pct(r.screen)]) + r" \\")
    return s, "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def key_numbers(S, EV, bs):
    """Numbers quoted in the manuscript text and the response, recomputed from the same selections."""
    from itertools import combinations
    out = {"flips": [], "attainment_changes": [], "cmi": [], "groups": [], "feasible": [], "one_hot_check": {}}
    for (ds, pol), g in S[S.n_folds > 0].groupby(["dataset", "policy"]):
        g = g.dropna(subset=["cmi_raw", "cmi_corrected"]).reset_index(drop=True)
        pairs, flips, gap = 0, 0, 0.0
        for i, j in combinations(range(len(g)), 2):
            a, b = g.iloc[i], g.iloc[j]
            pairs += 1
            if np.sign(a.cmi_raw - b.cmi_raw) != np.sign(a.cmi_corrected - b.cmi_corrected):
                flips += 1
                gap = max(gap, abs(a.cmi_raw - b.cmi_raw))
        out["flips"].append({"dataset": ds, "policy": pol, "pairs": pairs, "flips": flips, "max_raw_gap": gap})
    T = S[S.n_folds > 0]
    for r in T[(T.attain_raw_cmi - T.attain_corrected_cmi).abs() > 1e-9].itertuples():
        out["attainment_changes"].append({"dataset": r.dataset, "method": r.label, "policy": r.policy,
                                          "folds": int(r.n_folds), "raw": r.attain_raw_cmi,
                                          "corrected": r.attain_corrected_cmi})
    for r in S.itertuples():
        out["feasible"].append({"dataset": r.dataset, "method": r.label, "policy": r.policy,
                                "feasible": int(r.n_folds), "of": int(r.n_total),
                                "attain_raw": r.attain_raw_cmi, "attain_corrected": r.attain_corrected_cmi})
    for r in S[S.method == "CMI"].itertuples():
        out["cmi"].append({"dataset": r.dataset, "policy": r.policy, "raw": r.cmi_raw, "bias": r.bias,
                           "corrected": r.cmi_corrected, "share": r.bias / r.cmi_raw if r.cmi_raw else None,
                           "half_sample": r.half_sample_bias, "acc": r.acc_mean, "folds": r.n_folds})
    for r in bs.itertuples():
        ratio = (max(r.bias, r.half) / min(r.bias, r.half)) if min(r.bias, r.half) > 0 else None
        out["groups"].append({"dataset": r.dataset, "policy": r.policy, "points": r.points, "raw": r.raw,
                              "bias": r.bias, "half": r.half, "hard": r.hard, "share": r.share,
                              "negative": r.negative, "screen": r.screen, "formula_half_ratio": ratio,
                              "hard_over_bias": (r.hard / r.bias) if r.bias > 0 else None})
    oh = EV[EV.one_hot & ~EV.dataset.str.startswith("ACS") & (EV.cmi_raw > 1e-6)]
    rel = (oh.cmi_soft_bias_signed / oh.hard_count_reference - 1).abs()
    out["one_hot_check"] = {"binary_one_hot_points": int(len(oh)), "max_rel_dev_from_hard_count": float(rel.max())
                            if len(rel) else None}
    return out


def main():
    global METHODS, OUT, CONSTRAINT, BUDGET, PLACEMENT
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", choices=["all", "paper"], default="all")
    ap.add_argument("--constraint", choices=["cmi", "eo"], default="cmi",
                    help="binary-task budget: raw validation CMI <= --budget (default) or EO gap <= 0.05")
    ap.add_argument("--budget", type=float, default=0.001, help="raw-CMI budget in nats (all CMI-constrained tasks)")
    ap.add_argument("--placement", choices=["r3", "native"], default="r3")
    ap.add_argument("--out-name", default=None, help="output folder name under results/manuscript_figures/")
    a = ap.parse_args()
    CONSTRAINT, BUDGET, PLACEMENT = a.constraint, a.budget, a.placement
    if a.methods == "paper":
        METHODS = PAPER_METHODS
    OUT = OUT.with_name(a.out_name or ("rr9t3" + ("_paper" if a.methods == "paper" else "")
                                       + ("_cmi" if a.constraint == "cmi" else "")
                                       + ("" if a.placement == "r3" or a.constraint == "eo" else "_native")))
    rng = np.random.default_rng(0)
    (OUT / "main_tables").mkdir(parents=True, exist_ok=True)
    summaries, evs, allbs = [], [], []
    for ds in DATASETS:
        s, ev, allb = build(ds, rng)
        summaries.append(s); evs.append(ev); allbs.append(allb)
        stem = "ACS_large" if ds == "ACS-large" else ds
        (OUT / "main_tables" / f"{stem}_selected.tex").write_text(table_tex(s, ds))
        print(f"{ds}: {len(s)} method/policy rows, {len(ev)} selected test policies", flush=True)
    S = pd.concat(summaries, ignore_index=True)
    EV = pd.concat(evs, ignore_index=True)
    S.to_csv(OUT / "compact_tables_with_bias.csv", index=False)
    EV.drop(columns=["_lk"]).to_csv(OUT / "compact_tables_selected_by_fold.csv", index=False)
    pd.concat(allbs, ignore_index=True).to_csv(OUT / "validation_selected_all_budgets.csv", index=False)
    bs, tex = bias_summary(EV)
    bs.to_csv(OUT / "bias_summary.csv", index=False)
    (OUT / "selected_bias.tex").write_text(tex)
    (OUT / "key_numbers.json").write_text(json.dumps(key_numbers(S, EV, bs), indent=2, default=float) + "\n")
    rule = (f"raw validation CMI <= {BUDGET} on all tasks" if CONSTRAINT == "cmi"
            else f"EO gap <= 0.05 (binary), raw CMI <= {BUDGET} (ACS)")
    (OUT / "README.json").write_text(json.dumps({
        "methods": a.methods, "placement": PLACEMENT,
        "selection": f"within-fold validation: max accuracy s.t. {rule}",
        "all_budgets": "validation_selected_all_budgets.csv: raw-CMI budgets 0.0005-0.01 (accuracy, AUROC, MI targets) "
                       "and, for binary tasks, EO-gap budgets 0.01/0.02/0.05 (accuracy, AUROC)",
        "bias": "cmi_soft_bias_signed = b_hat/n of Proposition 3.1 from each selected test fold; corrected = raw - b_hat/n",
        "half_sample": f"mean CMI over {HALVES} random half test folds minus full-fold CMI",
        "inputs": "paperrepro.revised.final_results.final_rows"}, indent=2) + "\n")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
