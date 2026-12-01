"""
Every method under the same three sampling schemes for its dependence estimate, on ACS-large.

    python tools/plot_baseline_batch_ablation.py

Schemes: the 2,048-row minibatch; 32,768 rows (CMI: rescaled penalty, est32768; Adversarial and
FR-Train: discriminator trained on 32,768 rows; FERMI: averages and W update on 32,768 rows); and the stratified
sample with >= 32 rows per occupied label-group cell (CMI: stratgb32; baselines: strat32). Inputs:
results/rr9t_cmi_batch_ablation/ablation.csv, results/rr9t_baseline_batch_ablation/baseline_ablation.csv and the
paper's rows (paperrepro.revised.final_results.final_rows, inner-split fits, every method on its 2,048-row
minibatch). Each arm shares its
method's zero-multiplier anchor.

Writes results/rr9t_baseline_batch_ablation/summary/:
  all_methods_sampling.{pdf,png}   rows 1-2: fold-mean frontiers (randomized, decision rules), one panel per method;
                                   rows 3-4: test MI of the validation-selected candidate under raw validation CMI <= b
  validation_selected.csv, all_methods_sampling_table.tex
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from paperrepro.revised import final_results as FR          # noqa: E402
import summarize_cmi_batch_ablation as SM                   # noqa: E402  (budgets, selection rule)

FR.USE_ACS_REFIT = False
CMI_SRC = ROOT / "results" / "rr9t_cmi_batch_ablation" / "ablation.csv"
SRC = ROOT / "results" / "rr9t_baseline_batch_ablation"
METHODS = ["CMI", "FR-Train", "FERMI", "Adversarial"]
SCHEMES = ["2,048-row minibatch", "32,768 rows", "stratified, >=32 per cell"]
CMI_ARM = {"est32768": SCHEMES[1], "stratgb32": SCHEMES[2]}
BASE_ARM = {"est32768": SCHEMES[1], "strat32": SCHEMES[2]}
COLOR = {SCHEMES[0]: "#0072B2", SCHEMES[1]: "#009E73", SCHEMES[2]: "#332288"}
LS = {SCHEMES[0]: "--", SCHEMES[1]: "-", SCHEMES[2]: "-"}
XLIM = {"randomized": 0.012, "deterministic": 0.06}


def assemble():
    global METHODS
    base = FR.final_rows("ACS-large", acs_large_cmi_arm=None, acs_large_extra_cmi=None, acs_large_baseline_arm=None)
    base = base[base.method.isin(METHODS)].assign(scheme=SCHEMES[0], base_method=lambda d: d.method)
    erm = FR.final_rows("ACS-large", acs_large_cmi_arm=None, acs_large_extra_cmi=None, acs_large_baseline_arm=None)
    erm = erm[erm.method == "ERM-Deep ([Z|X])"]
    parts = [base]
    zero = base[pd.to_numeric(base["lambda"]) == 0]
    cm = pd.read_csv(CMI_SRC, low_memory=False) if CMI_SRC.exists() else pd.DataFrame()
    if len(cm):
        for arm, sch in CMI_ARM.items():
            r = cm[(cm.dataset == "ACS-large") & (cm.arm == arm)]
            if len(r):
                parts += [r.assign(base_method="CMI", scheme=sch),
                          zero[zero.method == "CMI"].assign(scheme=sch)]
    bp = SRC / "baseline_ablation.csv"
    ba = pd.read_csv(bp, low_memory=False) if bp.exists() else pd.DataFrame()
    sep_main = base[(base.method == "Adversarial")].row_source.astype(str).str.startswith("separation").any()
    have_sep_arms = len(ba) and "est_kind" in ba and (ba.est_kind == "advsep").any()
    if len(ba) and "est_kind" in ba:
        # the arms must use the same adversary as the paper-scheme rows: the separation adversary D(h, Y) -> Z once
        # final_rows uses it, otherwise the original D(h) -> Z
        ba = ba[~((ba.base_method == "Adversarial") & (ba.est_kind == ("adv" if sep_main else "advsep")))]
    if sep_main and not have_sep_arms:
        print("Adversarial-style dropped from the sampling ablation: the paper rows use the separation adversary but "
              "its sampling arms have not been run (python tools/run_baseline_batch_ablation.py --methods advsep "
              "--arms strat32 est32768)")
        METHODS = [m for m in METHODS if m != "Adversarial"]
        base = base[base.method != "Adversarial"]
        parts[0] = base
        ba = ba[ba.base_method != "Adversarial"]
    if len(ba):
        chk = ba[ba.arm == "batch"]
        if len(chk):
            j = chk.merge(base, left_on=["base_method", "lambda", "fold", "policy", "split"],
                          right_on=["method", "lambda", "fold", "policy", "split"], suffixes=("", "_paper"))
            print("batch-arm check vs the paper's fits, rows:", len(j), " max |dCMI|, |dMI|:",
                  float((j.cmi_yhat_z_given_y - j.cmi_yhat_z_given_y_paper).abs().max()) if len(j) else None,
                  float((j.mi_yhat_y - j.mi_yhat_y_paper).abs().max()) if len(j) else None)
        for arm, sch in BASE_ARM.items():
            r = ba[ba.arm == arm]
            for m in pd.unique(r.base_method):
                parts += [r[r.base_method == m].assign(scheme=sch), zero[zero.method == m].assign(scheme=sch)]
    d = pd.concat(parts, ignore_index=True, sort=False)
    d["lambda"] = pd.to_numeric(d["lambda"], errors="coerce")
    d["fold"] = pd.to_numeric(d["fold"], errors="coerce").astype(int)
    if FR.MAX_MULTIPLIER:      # the multiplier cap of the paper rows (final_results.MAX_MULTIPLIER) also for the arms
        bm = d["base_method"].fillna(d["method"])
        drop = np.zeros(len(d), dtype=bool)
        for m, v in FR.MAX_MULTIPLIER.items():
            drop |= ((bm == m) & (d["lambda"] > v + 1e-9)).to_numpy()
        d = d[~drop]
    return d, erm


def frontier(g):
    s = g.groupby("lambda")[["cmi_yhat_z_given_y", "mi_yhat_y"]].mean().sort_values(
        ["cmi_yhat_z_given_y", "mi_yhat_y"], ascending=[True, False])
    best, keep = -np.inf, []
    for c, m in s.itertuples(index=False):
        if m > best + 1e-12:
            keep.append((c, m))
            best = m
    return np.array(keep)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})
    d, erm = assemble()
    out = SRC / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for (m, sch, pol), g in d.groupby(["base_method", "scheme", "policy"]):
        te, va = g[g.split == "test"], g[g.split == "val"]
        for b in SM.BUDGETS[pol]:
            mi, cmi, acc, nf = SM.selected(te, va, b)
            rows.append({"method": m, "scheme": sch, "policy": pol, "budget": b, "test_MI": mi, "test_CMI": cmi,
                         "test_acc": acc, "feasible_folds": nf})
    S = pd.DataFrame(rows)
    S.to_csv(out / "validation_selected.csv", index=False)
    show = S.assign(cell=[("none" if nf == 0 else f"{v:.3f}" + ("" if nf == 5 else f" ({nf}/5)"))
                          for v, nf in zip(S.test_MI, S.feasible_folds)])
    print(show.pivot_table(index=["method", "scheme"], columns=["policy", "budget"], values="cell",
                           aggfunc="first").to_string())

    lines = [r"\begin{tabular}{ll" + "r" * 6 + "}", r"\toprule",
             r" & & \multicolumn{3}{c}{Randomized, CMI $\le$} & \multicolumn{3}{c}{Decision rules, CMI $\le$} \\",
             "Method & Sample for the dependence estimate & " +
             " & ".join(f"{b:g}" for b in SM.BUDGETS["randomized"] + SM.BUDGETS["deterministic"]) + r" \\",
             r"\midrule"]
    for m in METHODS:
        for sch in SCHEMES:
            cells = []
            for pol in ("randomized", "deterministic"):
                for b in SM.BUDGETS[pol]:
                    r = S[(S.method == m) & (S.scheme == sch) & (S.policy == pol) & np.isclose(S.budget, b)]
                    if not len(r) or r.feasible_folds.iloc[0] == 0:
                        cells.append("--")
                    else:
                        nf = int(r.feasible_folds.iloc[0])
                        cells.append(f"{max(r.test_MI.iloc[0], 0.0):.3f}" + ("" if nf == 5 else f" ({nf}/5)"))
            if ((S.method == m) & (S.scheme == sch)).any():
                tex_sch = sch.replace(">=", r"$\ge$")
                lines.append(f"{TITLE[m]} & {tex_sch} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    (out / "all_methods_sampling_table.tex").write_text("\n".join(lines[:-1] + [r"\bottomrule", r"\end{tabular}", ""]))

    fig, ax = plt.subplots(4, len(METHODS), figsize=(5.5 * len(METHODS), 19), gridspec_kw=dict(height_ratios=[1.1, 1.1, 0.8, 0.8]), squeeze=False)
    for j, m in enumerate(METHODS):
        for i, pol in enumerate(["randomized", "deterministic"]):
            a = ax[i, j]
            te = d[(d.base_method == m) & (d.split == "test") & (d.policy == pol)]
            for sch in SCHEMES:
                g = te[te.scheme == sch]
                if not len(g):
                    continue
                f = frontier(g)
                a.plot(f[:, 0], f[:, 1], ls=LS[sch], lw=2.4, color=COLOR[sch], marker="o", ms=3.5, label=sch)
            e = erm[(erm.split == "test") & (erm.policy == pol)][["cmi_yhat_z_given_y", "mi_yhat_y"]].mean()
            a.axhline(e.mi_yhat_y, color="#B22222", ls=(0, (1, 2)), lw=1.1)
            for b in SM.BUDGETS[pol]:
                if b <= XLIM[pol]:
                    a.axvline(b, color="#cccccc", lw=0.8, zorder=0)
            a.set_xlim(0, XLIM[pol])
            a.set_ylim(0, e.mi_yhat_y * 1.1)
            a.set_title(f"{m}: {'randomized policies' if pol == 'randomized' else 'decision rules'}", fontsize=11)
            a.set_xlabel("test I(Ŷ;Z|Y) (nats)")
            if j == 0:
                a.set_ylabel("test I(Ŷ;Y) (nats)")
            a.grid(alpha=0.2)
        for i, pol in enumerate(["randomized", "deterministic"]):
            a = ax[2 + i, j]
            budgets = SM.BUDGETS[pol]
            w = 0.26
            for k, sch in enumerate(SCHEMES):
                r = S[(S.method == m) & (S.scheme == sch) & (S.policy == pol)].set_index("budget").reindex(budgets)
                if r.test_MI.isna().all() and r.feasible_folds.isna().all():
                    continue
                x = np.arange(len(budgets)) + (k - 1) * w
                a.bar(x, r.test_MI.fillna(0).values, w * 0.92, color=COLOR[sch])
                for xi, yi, nf in zip(x, r.test_MI.values, r.feasible_folds.fillna(0).astype(int).values):
                    txt = "none" if (nf == 0 or not np.isfinite(yi)) else \
                        (("≈0" if yi < 0.002 else "") + (f" {nf}/5" if nf < 5 else "")).strip()
                    if txt:
                        a.text(xi, (yi if np.isfinite(yi) else 0) + 0.004, txt, rotation=90, ha="center",
                               va="bottom", fontsize=7, color="#555")
            a.set_xticks(np.arange(len(budgets)))
            a.set_xticklabels([f"CMI ≤ {b:g}" for b in budgets])
            a.set_ylim(0, 0.16 if pol == "randomized" else 0.4)
            a.set_title(f"{m}: validation-selected, {'randomized' if pol == 'randomized' else 'decision rules'}",
                        fontsize=11)
            if j == 0:
                a.set_ylabel("test I(Ŷ;Y) (nats)")
            a.grid(axis="y", alpha=0.2)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, ["dependence estimate on the " + l[0]] + l[1:], loc="lower center", ncol=3, frameon=False,
               fontsize=11, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "all_methods_sampling.pdf", bbox_inches="tight")
    fig.savefig(out / "all_methods_sampling.png", dpi=110, bbox_inches="tight")
    print("wrote", out / "all_methods_sampling.png")

    # compact version for the paper: frontier rows only (the selected values are in the table); sized for \textwidth
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "legend.fontsize": 12})
    fig, ax = plt.subplots(2, len(METHODS), figsize=(3.15 * len(METHODS), 6.4), squeeze=False)
    for j, m in enumerate(METHODS):
        for i, pol in enumerate(["randomized", "deterministic"]):
            a = ax[i, j]
            te = d[(d.base_method == m) & (d.split == "test") & (d.policy == pol)]
            for sch in SCHEMES:
                g = te[te.scheme == sch]
                if len(g):
                    f = frontier(g)
                    a.plot(f[:, 0], f[:, 1], ls=LS[sch], lw=2.0, color=COLOR[sch], marker="o", ms=2.5, label=sch)
            e = erm[(erm.split == "test") & (erm.policy == pol)][["cmi_yhat_z_given_y", "mi_yhat_y"]].mean()
            a.axhline(e.mi_yhat_y, color="#B22222", ls=(0, (1, 2)), lw=1.1)
            a.set_xlim(0, XLIM[pol])
            a.set_ylim(0, e.mi_yhat_y * 1.1)
            a.set_title(f"{TITLE[m]}\n{'randomized policies' if pol == 'randomized' else 'decision rules'}")
            a.xaxis.set_major_locator(plt.MaxNLocator(4))
            a.set_xlabel(r"test $I(\hat Y;Z\mid Y)$ (nats)")
            if j == 0:
                a.set_ylabel(r"test $I(\hat Y;Y)$ (nats)")
            a.grid(alpha=0.2)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, ["2,048-row minibatch", "32,768 rows", "stratified, ≥32 rows per cell"], loc="lower center",
               ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "all_methods_sampling_frontiers.pdf", bbox_inches="tight")
    fig.savefig(out / "all_methods_sampling_frontiers.png", dpi=110, bbox_inches="tight")
    print("wrote", out / "all_methods_sampling_frontiers.png")


TITLE = {"CMI": "CMI", "FR-Train": "FR-Train-style", "FERMI": "FERMI", "Adversarial": "Adversarial-style"}


if __name__ == "__main__":
    main()
