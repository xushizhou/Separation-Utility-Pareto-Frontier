"""Final per-candidate results after the reviewer-revision audit, assembled from the separate result roots.

The frozen core run (results/rr9t_revision) is combined with the audited replacements, exactly as in
notebooks/R3_manuscript_figures.ipynb:

  * retrained fits (results/rr9t_retrain_fixes): FR-Train EO+robust (released detach, lambda_f <= 0.85),
    FairDRO author-code port (X-only input), FERMI (ERM-Deep recipe) -- whole (dataset, method) blocks;
  * deterministic rows of multiplier-knob methods recomputed with lambda_det = v/(1+v)
    (results/rr9t_operating_points), for blocks that were not retrained;
  * FairProjection v2 (results/rr9t_fairproj_v2): no temperature step, tolerance grid to 1;
  * ExpGrad soft mixture of its base networks (results/rr9t_expgrad_soft), randomized rows only.

Removed: statistical-parity variants (InfoFair SP author port, FR-Train SP+robust), the extra TO/ERM
mixtures, and the ACS alpha = 0 anchor 'CMI (X)' (identical to ERM (X)). Every row keeps its original
evaluator columns (raw CMI, signed leading bias, corrected CMI, cell screen, permutation null).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
DATASETS = ("COMPAS", "Adult", "Bank", "CelebA", "ACS", "ACS-large")
DROPPED = ["InfoFair SP (author-code port)", "FR-Train SP+robust [adaptation]", "ThresholdOptimizer (mix)",
           "ThresholdOptimizer (mix, deterministic)", "CMI (X)"]
MULTIPLIER = ["Adversarial", "FR-Train", "FERMI", "FairDummy", "FairDRO (author-code port)",
              "InfoFair EO (author-code adaptation)"]
KEY = ["method", "_lk", "fold", "policy", "split"]


def _lk(s):
    return pd.to_numeric(s, errors="coerce").fillna(-1.0).round(8)


def _read(path):
    return pd.read_csv(path, low_memory=False) if Path(path).exists() else pd.DataFrame()


FAITHFUL_EXPECTED = {"FERMI": 12, "FairProjection": 10}      # grid sizes of the released-code rebuilds
# Adversarial / FR-Train grid on COMPAS and CelebA:
#   "revised"  : multiplier grid {0} U 10^[-2,3] on every binary task (correction C2)
#   "original" : the original manuscript's alpha grid, multiplier alpha/(1-alpha), alpha in {0, .1, ..., .9}
#                (alpha = 1, an infinite multiplier, dropped); Adult and Bank keep the multiplier grid, which is the
#                original runner's geometric sweep with its alpha/(1-alpha) mapping bug removed
# "original" keeps COMPAS and CelebA on the submitted grid (only alpha = 1 removed); used per dataset once
# tools/run_faithful_baselines.py --methods advfr_alpha has run there, otherwise the multiplier grid is kept.
ADVFR_GRID = "revised"     # decided 2026-10-30: the revised multiplier grid on every binary task
# ACS test rows from models refit on the whole training fold (tools/run_acs_refit.py), as in the original ACS runner;
# validation rows (and hence every selection) stay those of the 80% inner fits.
USE_ACS_REFIT = False   # no whole-fold ACS refits were used for the reported results
# ACS-large CMI in the main comparison: the penalty estimated on 32,768 rows (tools/run_cmi_batch_ablation.py, arm
# uniform32768; Proposition 3.1 leading bias b/m about 16x smaller than with the 2,048-row minibatch). Used only once the
# arm covers the paper's ACS grid (20 nonzero lambda values) in every fold; None keeps the 2,048-row penalty, which
# stays in the appendix ablation.
ACS_LARGE_CMI_ARM = "est32768"            # rescaled penalty on 32,768 rows (see cmi_estimation.py)
# further CMI variants kept as separate methods on ACS-large (same lambda grid, folds, seeds and evaluator); each is
# added once complete and shares the lambda = 0 anchor of the core CMI run
ACS_LARGE_EXTRA_CMI = {}       # main figures/tables show one CMI; {"stratgb32": "CMI (stratified)"} adds the
                               # stratified variant (it is always shown in the appendix sampling ablation)
ACS_LARGE_CMI_MIN_LAMBDAS = 20


def acs_large_cmi_arm_rows(arm, method="CMI") -> pd.DataFrame:
    ab = _read(RES / "rr9t_cmi_batch_ablation" / "ablation.csv")
    if not arm or not len(ab):
        return pd.DataFrame()
    ab = ab[(ab.dataset == "ACS-large") & (ab.arm == arm)]
    if not len(ab):
        return ab
    n = ab[ab.split == "test"].groupby("fold")["lambda"].nunique().reindex(range(5)).fillna(0)
    if n.min() < ACS_LARGE_CMI_MIN_LAMBDAS:
        return pd.DataFrame()
    ab = ab.assign(method=method, cmi_variant=ab["method"], row_source=f"CMI penalty arm {arm}")
    ab["lambda"] = pd.to_numeric(ab["lambda"], errors="coerce")
    ab["fold"] = pd.to_numeric(ab["fold"], errors="coerce").astype(int)
    return ab


# Adversarial-style with the separation adversary D(h, Y) -> Z (tools/run_separation_adversary.py) replaces the
# original representation adversary D(h) -> Z, whose objective is statistical parity; used per dataset once complete.
SEPARATION_ADVERSARY = True
SEP_ADV_EXPECTED = {"Adult": 11, "Bank": 11, "COMPAS": 11, "CelebA": 11, "ACS": 20, "ACS-large": 20}


def separation_adversary_rows(dataset) -> pd.DataFrame:
    sa = _read(RES / "rr9t_sep_adversary" / "sep_adversary.csv")
    if not len(sa):
        return sa
    sa = sa[sa.dataset == dataset]
    n = sa[sa.split == "test"].groupby("fold")["lambda"].nunique().reindex(range(5)).fillna(0)
    if not len(sa) or n.min() < SEP_ADV_EXPECTED.get(dataset, 10 ** 9):
        return pd.DataFrame()
    sa = sa.assign(row_source="separation adversary D(h, Y)")
    sa["lambda"] = pd.to_numeric(sa["lambda"], errors="coerce")
    sa["fold"] = pd.to_numeric(sa["fold"], errors="coerce").astype(int)
    return sa


def apply_separation_adversary(d: pd.DataFrame, enabled=None) -> pd.DataFrame:
    """Replace the nonzero-multiplier Adversarial rows of every dataset in d by the separation-adversary refits
    (complete datasets only); the lambda = 0 rows stay, since that predictor is unchanged."""
    if not (SEPARATION_ADVERSARY if enabled is None else enabled):
        return d
    out = d
    for ds in pd.unique(d.dataset):
        sa = separation_adversary_rows(ds)
        if not len(sa):
            continue
        lam = pd.to_numeric(out["lambda"], errors="coerce")
        drop = (out.dataset == ds) & (out.method == "Adversarial") & (lam > 0)
        out = pd.concat([out[~drop], sa], ignore_index=True, sort=False)
    return out


# Weight cap for the min-max baselines (decided 2026-10-30): with multipliers above 10, FERMI (released recipe),
# FR-Train-style and Adversarial-style break down (dependence well above the unpenalized model, e.g. FERMI on Adult
# and ACS-large, FR-Train on COMPAS) or collapse to constant predictions in some folds. The figures and tables use
# multipliers <= 10, the range of the submitted alpha grid (alpha / (1 - alpha) <= 9) and FERMI's released default
# (lambda = 10); the larger-multiplier fits stay in the result files. On ACS, Adversarial and FR-Train are indexed by
# alpha in [0, 1], so only FERMI is affected there. None disables the cap.
MAX_MULTIPLIER = {"FERMI": 10.0, "FR-Train": 10.0, "Adversarial": 10.0}


def apply_multiplier_cap(d: pd.DataFrame, cap=None) -> pd.DataFrame:
    cap = MAX_MULTIPLIER if cap is None else cap
    if not cap:
        return d
    lam = pd.to_numeric(d["lambda"], errors="coerce")
    drop = np.zeros(len(d), dtype=bool)
    for m, v in cap.items():
        drop |= (d["method"] == m).to_numpy() & (lam > v + 1e-9).to_numpy()
    return d[~drop]


# ACS-large baselines whose dependence estimate is formed from minibatch rows (decided 2026-10-31): FR-Train-style and
# Adversarial-style (separation adversary D(h, Y) -> Z) train their discriminator on the same 32,768 rows per step as
# the CMI penalty (tools/run_baseline_batch_ablation.py, arm est32768: the 2,048-row minibatch plus 30,720 rows without
# predictor gradient). FERMI keeps the authors' released recipe, whose minibatch estimate is unbiased by design. Used
# per method only once the arm covers the ACS grid (20 nonzero values) in every fold; None keeps the 2,048-row versions,
# which stay in the appendix sampling ablation.
ACS_LARGE_BASELINE_ARM = "est32768"
ACS_LARGE_BASELINE_KINDS = {"FR-Train": "fr", "Adversarial": "advsep"}


def acs_large_baseline_arm_rows(arm, method, kind) -> pd.DataFrame:
    ba = _read(RES / "rr9t_baseline_batch_ablation" / "baseline_ablation.csv")
    if not arm or not len(ba) or "est_kind" not in ba:
        return pd.DataFrame()
    ba = ba[(ba.dataset == "ACS-large") & (ba.arm == arm) & (ba.base_method == method) & (ba.est_kind == kind)]
    if not len(ba):
        return ba
    n = ba[ba.split == "test"].groupby("fold")["lambda"].nunique().reindex(range(5)).fillna(0)
    if n.min() < ACS_LARGE_CMI_MIN_LAMBDAS:
        return pd.DataFrame()
    ba = ba.assign(method=method, baseline_variant=ba["method"], row_source=f"{method} dependence-estimate arm {arm}")
    ba["lambda"] = pd.to_numeric(ba["lambda"], errors="coerce")
    ba["fold"] = pd.to_numeric(ba["fold"], errors="coerce").astype(int)
    return ba


def apply_acs_large_baselines(d: pd.DataFrame, arm="default") -> pd.DataFrame:
    """On the ACS-large rows of d: replace the nonzero-multiplier rows of each method in ACS_LARGE_BASELINE_KINDS by
    its dependence-estimate arm; the lambda = 0 rows (the unpenalized predictor) stay. Incomplete arms are skipped."""
    arm = ACS_LARGE_BASELINE_ARM if arm == "default" else arm
    if not arm or not (d.dataset == "ACS-large").any():
        return d
    out = d
    for method, kind in ACS_LARGE_BASELINE_KINDS.items():
        r = acs_large_baseline_arm_rows(arm, method, kind)
        if not len(r):
            continue
        lam = pd.to_numeric(out["lambda"], errors="coerce")
        drop = (out.dataset == "ACS-large") & (out.method == method) & (lam > 0)
        out = pd.concat([out[~drop], r], ignore_index=True, sort=False)
    return out


# Shared zero-penalty point (decided 2026-10-31): on ACS the lambda = 0 point of the core methods is already the shared
# ERM ([Z|X]) fit, but FERMI's released-code rebuild has its own, and on Adult, COMPAS, Bank and CelebA each method's
# lambda = 0 point was a separate unpenalized training run (plain or gradient-normalized cross-entropy, with or without
# weight decay). Those rows are replaced by the ERM ([Z|X]) rows of the same fold, policy and split on every task, so
# every sweep starts at the ERM point.
# FairProjection is excluded (its knob is a constraint tolerance; 0 is the strictest projection), FairDummy-style has
# no zero point on its grid, and the closer-to-original versions keep their own fits (some keep other terms at zero
# fairness weight, e.g. FR-Train's robustness discriminator). False keeps the separate runs.
SHARED_LAMBDA0 = True
SHARED_LAMBDA0_METHODS = ("CMI", "Adversarial", "FR-Train", "FairDRO", "InfoFair", "FERMI")
SHARED_LAMBDA0_ERM = "ERM-Deep ([Z|X])"


def apply_shared_lambda0(d: pd.DataFrame, enabled=None) -> pd.DataFrame:
    """Replace the lambda = 0 rows of SHARED_LAMBDA0_METHODS by the ERM ([Z|X]) rows of the same task."""
    if not (SHARED_LAMBDA0 if enabled is None else enabled):
        return d
    out = d
    for ds in pd.unique(d.dataset):
        erm = out[(out.dataset == ds) & (out.method == SHARED_LAMBDA0_ERM)]
        if not len(erm):
            continue
        lam = pd.to_numeric(out["lambda"], errors="coerce")
        parts, drop = [], np.zeros(len(out), dtype=bool)
        for m in SHARED_LAMBDA0_METHODS:
            own = (out.dataset == ds) & (out.method == m)
            if not own.any():
                continue
            zero = (own & (lam == 0)).to_numpy()
            ref = out[own & (lam > 0)].iloc[0] if (own & (lam > 0)).any() else None
            add = erm.assign(method=m, row_source=f"shared {SHARED_LAMBDA0_ERM} fit (lambda = 0)")
            add["lambda"] = 0.0
            if "lambda_train" in add:
                add["lambda_train"] = 0.0
            for c in ("label", "family", "variant"):
                if ref is not None and c in out:
                    add[c] = ref[c]
            drop |= zero
            parts.append(add)
        if parts:
            out = pd.concat([out[~drop]] + parts, ignore_index=True, sort=False)
    return out


def apply_acs_large_cmi(d: pd.DataFrame, arm="default", extra="default") -> pd.DataFrame:
    """On the ACS-large rows of d: replace the nonzero-lambda CMI rows by the selected penalty arm and add the extra
    CMI variants as separate methods (each with a copy of the core lambda = 0 anchor). Arms that are not complete are
    skipped, so d is returned unchanged until the runs exist."""
    arm = ACS_LARGE_CMI_ARM if arm == "default" else arm
    extra = ACS_LARGE_EXTRA_CMI if extra == "default" else (extra or {})
    acs = d.dataset == "ACS-large"
    if not acs.any():
        return d
    lam = pd.to_numeric(d["lambda"], errors="coerce")
    anchor = d[acs & (d.method == "CMI") & (lam == 0)]
    parts = [d]
    ca = acs_large_cmi_arm_rows(arm)
    if len(ca):
        parts = [d[~(acs & (d.method == "CMI") & (lam > 0))], ca]
    for a, name in extra.items():
        ex = acs_large_cmi_arm_rows(a, name)
        if len(ex) and not (d.method == name).any():
            parts += [ex, anchor.assign(method=name, cmi_variant="lambda = 0 anchor (ERM ([Z|X]))")]
    return pd.concat(parts, ignore_index=True, sort=False) if len(parts) > 1 else d


def acs_refit_rows(dataset: str) -> pd.DataFrame:
    if not dataset.startswith("ACS"):
        return pd.DataFrame()
    rf = _read(RES / "rr9t_acs_refit" / "refit.csv")
    if not len(rf):
        return rf
    rf = rf[(rf.dataset == dataset) & (rf.split == "test")]
    cmi = rf[rf.method == "CMI"].groupby("fold")["lambda"].nunique().reindex(range(5)).fillna(0)
    return rf.assign(row_source="refit on the whole training fold") if len(rf) and cmi.min() >= 21 else pd.DataFrame()


def advfr_alpha_blocks(dataset: str, core: pd.DataFrame) -> pd.DataFrame:
    if dataset not in ("COMPAS", "CelebA"):
        return pd.DataFrame()
    fa = _read(RES / "rr9t_faithful" / "faithful.csv")
    if not len(fa):
        return fa
    fa = fa[(fa.dataset == dataset) & (fa.block == "advfr_alpha")]
    present = [m for m in ("Adversarial", "FR-Train") if (fa.method == m).any()]   # Adversarial may be skipped
    zero = core[core.method.isin(present) & (pd.to_numeric(core["lambda"]) == 0.0)]   # (separation refit)
    out = pd.concat([fa, zero], ignore_index=True, sort=False)
    complete = bool(present) and all(out[(out.method == m) & (out.split == "test")].groupby("fold")["lambda"]
                                     .nunique().reindex(range(5)).fillna(0).min() >= 10 for m in present)
    return out.assign(row_source="original alpha grid (alpha < 1)") if complete else pd.DataFrame()


def faithful_blocks(dataset: str) -> pd.DataFrame:
    """Released-code rebuilds (tools/run_faithful_baselines.py) of FERMI and FairProjection, per method only when
    every fold and grid value is present for this dataset; otherwise the earlier version stays in use."""
    fa = _read(RES / "rr9t_faithful" / "faithful.csv")
    if not len(fa):
        return fa
    fa = fa[fa.dataset == dataset]
    keep = []
    for m, n_grid in FAITHFUL_EXPECTED.items():
        b = fa[(fa.method == m) & (fa.split == "test")]
        if len(b) and b.groupby("fold")["lambda"].nunique().reindex(range(5)).fillna(0).min() >= n_grid:
            keep.append(m)
    return fa[fa.method.isin(keep)].assign(row_source="released-code rebuild")


def final_rows(dataset: str, *, frtrain_max_lambda: float = 0.85, use_faithful: bool = True,
               acs_large_cmi_arm="default", acs_large_extra_cmi="default",
               acs_large_baseline_arm="default") -> pd.DataFrame:
    core = pd.read_csv(RES / "rr9t_revision" / dataset / "results.csv", low_memory=False)
    core["row_source"] = "core"
    rt = _read(RES / "rr9t_retrain_fixes" / "retrain_fixes.csv")
    rt = rt[rt.dataset == dataset].assign(row_source="retrained (audit fix)") if len(rt) else rt
    fa = faithful_blocks(dataset) if use_faithful else pd.DataFrame()
    if len(fa):
        if len(rt):
            rt = rt[~rt.method.isin(set(fa.method))]
    op = _read(RES / "rr9t_operating_points" / "deterministic_rows.csv")
    op = op[op.dataset == dataset] if len(op) else op
    fp = _read(RES / "rr9t_fairproj_v2" / "fairproj_v2.csv")
    fp = fp[fp.dataset == dataset].assign(row_source="FairProjection v2") if len(fp) else fp
    if len(fa) and "FairProjection" in set(fa.method):
        fp = pd.DataFrame()
    if len(fa):
        rt = pd.concat([rt, fa], ignore_index=True, sort=False)          # replaces whole (dataset, method) blocks
    if ADVFR_GRID == "original":
        af = advfr_alpha_blocks(dataset, core)
        if len(af):
            rt = pd.concat([rt, af], ignore_index=True, sort=False)
    eg = _read(RES / "rr9t_expgrad_soft" / "expgrad_soft_mixture.csv")
    eg = eg[(eg.dataset == dataset) & (eg.policy == "randomized")].assign(row_source="ExpGrad soft mixture") if len(eg) else eg

    replaced = set(rt.method) if len(rt) else set()
    if len(fp):
        replaced |= set(fp.method)
    d = core[~core.method.isin(replaced)].copy()
    if len(op):
        o = op[op.method.isin([m for m in MULTIPLIER if m not in replaced])].copy()
        d["_lk"], o["_lk"] = _lk(d["lambda"]), _lk(o["lambda"])
        hit = pd.MultiIndex.from_frame(d[KEY]).isin(pd.MultiIndex.from_frame(o[KEY]))
        o["row_source"] = "core; deterministic rule recomputed (lambda_det = v/(1+v))"
        d = pd.concat([d[~hit], o], ignore_index=True, sort=False).drop(columns="_lk")
    parts = [d] + [x for x in (rt, fp, eg) if len(x)]
    d = pd.concat(parts, ignore_index=True, sort=False)
    d = d[~d.method.isin(DROPPED)]
    d = d[~((d.method == "FR-Train EO+robust [adaptation]") & (pd.to_numeric(d["lambda"]) > frtrain_max_lambda + 1e-9))]
    d["lambda"] = pd.to_numeric(d["lambda"], errors="coerce")
    d["fold"] = pd.to_numeric(d["fold"], errors="coerce").astype(int)
    d["dataset"] = dataset
    if USE_ACS_REFIT:
        rf = acs_refit_rows(dataset)
        if len(rf):
            rf = rf.copy()
            rf["lambda"] = pd.to_numeric(rf["lambda"], errors="coerce")
            rf["fold"] = pd.to_numeric(rf["fold"], errors="coerce").astype(int)
            d["_lk"], rf["_lk"] = _lk(d["lambda"]), _lk(rf["lambda"])
            hit = pd.MultiIndex.from_frame(d[KEY]).isin(pd.MultiIndex.from_frame(rf[KEY]))
            d = pd.concat([d[~hit], rf[rf.method.isin(set(d.method))]], ignore_index=True, sort=False).drop(columns="_lk")
    if dataset == "ACS-large":
        # after the refits, so the arm rows (inner-split fits; no whole-fold refits exist for them) are not overwritten
        d = apply_acs_large_cmi(d, acs_large_cmi_arm, acs_large_extra_cmi)
    d = apply_separation_adversary(d)
    d = apply_shared_lambda0(d)
    if dataset == "ACS-large":
        d = apply_acs_large_baselines(d, acs_large_baseline_arm)
    d = apply_multiplier_cap(d)
    d = d.reset_index(drop=True)
    if d.duplicated(["method", "lambda", "fold", "policy", "split"]).any():
        raise ValueError(f"{dataset}: duplicate candidate rows after assembly")
    return d


def archive_path(p) -> Path:
    """Prediction archives are recorded with absolute (another machine) or project-relative paths."""
    s = str(p)
    q = Path(s)
    if q.exists():
        return q
    return ROOT / s.split("rebuttal_experiments/", 1)[-1]
