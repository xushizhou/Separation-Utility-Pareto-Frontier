"""
Figure and tables for the CMI minibatch-estimator ablation (tools/run_cmi_batch_ablation.py).

    python tools/summarize_cmi_batch_ablation.py [--dataset ACS-large]

Writes results/rr9t_cmi_batch_ablation/summary/:
  ablation_mi_cmi.{pdf,png}   randomized and decision-rule information planes: fold-mean sweeps (no SD) of the
                              paper's CMI (minibatch 2,048), every ablation arm, FR-Train, Adversarial and FERMI,
                              with the ERM points
  descriptive.csv             best fold-mean test MI among candidates with fold-mean test CMI <= b
  validation_selected.csv     within each fold, the candidate with the largest validation MI under raw validation
                              CMI <= b, evaluated on test (mean over folds; folds without a feasible candidate counted)
  ablation_table.tex          the validation-selected table for the appendix
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paperrepro.revised import final_results as FR              # noqa: E402

# The ablation arms are fitted on the inner 80% split (test rows from that fit), so every method is compared on its
# inner-split fit here: the whole-fold refits used for the ACS test rows of the paper are switched off.
FR.USE_ACS_REFIT = False


def final_rows(dataset):                    # the ablation compares against the paper's 2,048-row CMI penalty
    return FR.final_rows(dataset, acs_large_cmi_arm=None, acs_large_extra_cmi=None, acs_large_baseline_arm=None)

SRC = ROOT / "results" / "rr9t_cmi_batch_ablation"
# decision rules on ACS-large have CMI an order of magnitude above the randomized policies, so their budgets differ
BUDGETS = {"randomized": [0.001, 0.0025, 0.005], "deterministic": [0.01, 0.025, 0.05]}
COMPARE = ["CMI", "FR-Train", "Adversarial", "FERMI"]


def descriptive(d, b):
    m = d.groupby("lambda", dropna=False)[["mi_yhat_y", "cmi_yhat_z_given_y"]].mean()
    ok = m[m.cmi_yhat_z_given_y <= b]
    return ok.mi_yhat_y.max() if len(ok) else np.nan


def selected(test, val, b):
    """Per fold: largest validation MI under validation CMI <= b; returns mean test MI/CMI and feasible folds."""
    rows = []
    for f in range(5):
        v = val[(val.fold == f) & (val.cmi_yhat_z_given_y <= b)]
        if v.empty:
            continue
        best = v.sort_values(["mi_yhat_y", "lambda"], ascending=[False, True]).iloc[0]
        t = test[(test.fold == f) & np.isclose(test["lambda"].fillna(-1), -1 if pd.isna(best["lambda"]) else best["lambda"])]
        if len(t):
            rows.append((t.mi_yhat_y.iloc[0], t.cmi_yhat_z_given_y.iloc[0], t.acc.iloc[0]))
    if not rows:
        return np.nan, np.nan, np.nan, 0
    r = np.array(rows)
    return r[:, 0].mean(), r[:, 1].mean(), r[:, 2].mean(), len(rows)


def assemble(dataset="ACS-large", verbose=True):
    """All compared candidates (inner-split fits): returns (rows of every method incl. the arms, ERM rows)."""
    ab = pd.read_csv(SRC / "ablation.csv", low_memory=False)
    ab = ab[ab.dataset == dataset]
    base = final_rows(dataset)
    erm = base[base.method == "ERM-Deep ([Z|X])"]
    keep = base[base.method.isin(COMPARE)]
    anchors = keep[(keep.method == "CMI") & (keep["lambda"] == 0)]
    chk = ab[ab.arm == "batch"]
    if len(chk) and verbose:
        j = chk.merge(keep[keep.method == "CMI"], on=["lambda", "fold", "policy", "split"], suffixes=("", "_core"))
        print("batch-arm check, max |diff| in test/val CMI and MI over", len(j), "rows:",
              float((j.cmi_yhat_z_given_y - j.cmi_yhat_z_given_y_core).abs().max()),
              float((j.mi_yhat_y - j.mi_yhat_y_core).abs().max()))
    ab = ab[ab.arm != "batch"]
    arms = [pd.concat([ab[ab.method == m], anchors.assign(method=m)], ignore_index=True) for m in pd.unique(ab.method)]
    allm = pd.concat([keep] + arms, ignore_index=True, sort=False)
    allm.loc[allm.method == "CMI", "method"] = "CMI [minibatch 2,048, paper]"
    return allm, erm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ACS-large")
    a = ap.parse_args()
    ab = pd.read_csv(SRC / "ablation.csv", low_memory=False)
    ab = ab[ab.dataset == a.dataset]
    base = final_rows(a.dataset)
    erm = base[base.method == "ERM-Deep ([Z|X])"]
    keep = base[base.method.isin(COMPARE)]
    anchors = keep[(keep.method == "CMI") & (keep["lambda"] == 0)]
    chk = ab[ab.arm == "batch"]
    if len(chk):                                        # the "batch" arm must reproduce the core CMI fits
        j = chk.merge(keep[keep.method == "CMI"], on=["lambda", "fold", "policy", "split"], suffixes=("", "_core"))
        print("batch-arm check, max |diff| in test/val CMI and MI over", len(j), "rows:",
              float((j.cmi_yhat_z_given_y - j.cmi_yhat_z_given_y_core).abs().max()),
              float((j.mi_yhat_y - j.mi_yhat_y_core).abs().max()))
        ab = ab[ab.arm != "batch"]
    arms = []
    for m in pd.unique(ab.method):                      # every arm shares the alpha = 0 anchor (the ERM ([Z|X]) model)
        arms.append(pd.concat([ab[ab.method == m], anchors.assign(method=m)], ignore_index=True))
    allm = pd.concat([keep] + arms, ignore_index=True, sort=False)
    allm.loc[allm.method == "CMI", "method"] = "CMI [minibatch 2,048, paper]"
    out = SRC / "summary"
    out.mkdir(exist_ok=True)

    rows_d, rows_s = [], []
    for (m, pol), g in allm.groupby(["method", "policy"]):
        te, va = g[g.split == "test"], g[g.split == "val"]
        for k, b in enumerate(BUDGETS[pol]):
            rows_d.append({"method": m, "policy": pol, "budget_index": k, "budget": b, "best_test_MI": descriptive(te, b)})
        for b in BUDGETS[pol]:
            mi, cmi, acc, nf = selected(te, va, b)
            rows_s.append({"method": m, "policy": pol, "budget": b, "test_MI": mi, "test_CMI": cmi, "test_acc": acc,
                           "feasible_folds": nf})
    D, S = pd.DataFrame(rows_d), pd.DataFrame(rows_s)
    D.to_csv(out / "descriptive.csv", index=False)
    S.to_csv(out / "validation_selected.csv", index=False)
    print(D.pivot_table(index=["policy", "method"], columns="budget", values="best_test_MI").round(4).to_string())
    print(S.round(4).to_string(index=False))

    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Method & Policy & Budget & Test MI & Test CMI ($10^{-3}$) & Feasible \\", r"\midrule"]
    for r in S.sort_values(["policy", "budget", "method"]).itertuples():
        mi = "--" if not np.isfinite(r.test_MI) else f"{r.test_MI:.4f}"
        cm = "--" if not np.isfinite(r.test_CMI) else f"{1e3 * r.test_CMI:.3f}"
        lines.append(f"{r.method} & {'R' if r.policy == 'randomized' else 'D'} & {r.budget:g} & {mi} & {cm} & "
                     f"{r.feasible_folds}/5 \\\\".replace(">=", r"$\ge$"))
    (out / "ablation_table.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    style = {"CMI [minibatch 2,048, paper]": ("#0072B2", "-"), "FR-Train": ("#56B4E9", "--"),
             "Adversarial": ("#CC79A7", "--"), "FERMI": ("#882255", "--")}
    extra = ["#D55E00", "#009E73", "#E69F00", "#332288", "#999933"]
    for ax, pol in zip(axes, ["randomized", "deterministic"]):
        for i, (m, g) in enumerate(allm[(allm.split == "test") & (allm.policy == pol)].groupby("method")):
            c, ls = style.get(m, (extra[i % len(extra)], "-"))
            s = g.groupby("lambda")[["cmi_yhat_z_given_y", "mi_yhat_y"]].mean().reset_index().sort_values("lambda")
            ax.plot(s.cmi_yhat_z_given_y, s.mi_yhat_y, ls, marker="o", ms=3, lw=2.4 if m.startswith("CMI") else 1.6,
                    color=c, label=m)
        e = erm[(erm.split == "test") & (erm.policy == pol)][["cmi_yhat_z_given_y", "mi_yhat_y"]].mean()
        ax.plot(e.cmi_yhat_z_given_y, e.mi_yhat_y, "D", color="#D55E00", ms=8, label="ERM-Deep ([Z|X])")
        ax.set_xlabel("I(Ŷ;Z|Y) (nats)")
        ax.set_ylabel("I(Ŷ;Y) (nats)")
        ax.set_title(f"{a.dataset}: {'randomized policy' if pol == 'randomized' else 'decision rules'}")
        ax.set_xlim(-0.0005, 0.025 if pol == "randomized" else 0.15)
        ax.grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "ablation_mi_cmi.pdf", bbox_inches="tight")
    fig.savefig(out / "ablation_mi_cmi.png", dpi=110, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
