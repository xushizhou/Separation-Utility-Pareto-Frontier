"""
Configuration of the revised experiment: the corrections (C1-C5) and additions (A6-A12) applied
to the ORIGINAL pipeline (paperrepro._orig_*), grids, labels and output locations.

The original fold construction (including the COMPAS swapped split) and base pipelines are
retained where documented. Revisions add independent within-outer-fold validation selection,
exact soft-joint CMI and signed covariance-bias diagnostics, and explicitly labeled baselines.
Constants remain eligible for operating-point selection, with low-utility flags reported.
The EO budgets 0.01/0.02/0.05 and CMI budgets 0.0025/0.005/0.01 are unchanged. Actual method
architectures, training budgets, grids, seeds, and postprocessing splits are exported by
analysis.meta_tables; the corrections-off/additions-off path preserves original behavior.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]            # rebuttal_experiments/
RESULTS = ROOT / "results" / "revised"
SEED = 42

# ----------------------------------------------------------------------------------------------
# corrections/additions are switches; disabling BOTH preserves the original regression path
# ----------------------------------------------------------------------------------------------
CORRECTIONS = {
    "C1": dict(
        name="Validation-based operating-point selection",
        what="Every metric is also computed on the 20% validation split that the original code already "
             "holds out of each training fold (it was used only for decision thresholds). Operating points "
             "are selected separately inside each outer fold using only that fold's inner validation "
             "metrics, then evaluated on its untouched test fold. Test metrics are aggregated only after "
             "selection; validation metrics are never pooled across outer folds. The ACS runner had no "
             "validation split; a stratified 80/20 split is added there. Missing validation-feasible "
             "points are reported without substituting a test-selected candidate.",
        addresses="meta 5; Rr9T 3"),
    "C2": dict(
        name="Finite adversarial penalty weights + degenerate-point flag",
        what="Adversarial and FR-Train are swept on the paper's own geometric grid {0} U 10^[-2,3] with that "
             "value used as the penalty multiplier, on every binary dataset. The original mapped "
             "alpha -> alpha/(1-alpha) and fed alpha >= 1 into it (multipliers 1e8-1e11, or infinity at alpha=1 "
             "on COMPAS/CelebA), which produced the collapsed rows (accuracy 0.4999, AUROC 0.5). Points whose "
             "validation I(Yhat;Y) is below 5% of ERM (X) are flagged as low utility. Constants and other "
             "flagged points remain eligible for the primary constrained comparisons; the flag is diagnostic.",
        addresses="R1 (collapsed baselines); meta 5 (tuning)"),
    "C3": dict(
        name="ExpGrad evaluated as its own randomized policy",
        what="The randomized ExpGrad rows were computed from a separately trained ERM model; they now use "
             "ExpGrad's randomized classifier (Fairlearn _pmf_predict), and AUROC uses that policy's score.",
        addresses="correctness of the baseline (meta 5)"),
    "C4": dict(
        name="Threshold Optimizer actually run",
        what="The paper's train_threshold (Fairlearn ThresholdOptimizer, logistic base, its own 25% hold-out) "
             "was defined but never called; it is now run. Fairlearn does not support a relaxed equalized-odds "
             "constraint, so it is one randomized empirical-EO point. Its PMF thresholded at 0.5 is also "
             "reported as an explicitly derandomized diagnostic without an inherited EO guarantee. "
             "Mixing the randomized policy with ERM gives another randomized policy, not generally a "
             "straight segment in information coordinates.",
        addresses="Rr9T 5; R1"),
    "C5": dict(
        name="Exact soft-count CMI and signed bias diagnostics",
        what="Primary test/validation CMI uses normalized policy PMFs, the exact soft joint and 0log0=0, "
             "without pseudocounts. The estimator-specific leading covariance bias and signed corrected "
             "estimate are reported with reliability diagnostics; the leading bias may have either sign. "
             "Within-Y score-vector permutations provide descriptive reference means and 95% quantiles "
             "under score-vector exchangeability, a stronger assumption than sampled-label separation. "
             "Legacy cmi_calibrated/cmi_resolved fields are permutation diagnostics, not general bias "
             "corrections or confidence guarantees. Operating-point constraints use raw exact CMI.",
        addresses="meta 4; Rr9T 3; R1"),
}

ADDITIONS = {
    "A6": dict(name="FERMI, HGR and FairProjection baselines",
               what="FERMI (conditional ERMI penalty, min-max) and HGR (Mary et al., official facl KDE penalty) "
                    "on the paper's backbone and [Z|X] input; FairProjection-KL post-processing with "
                    "the paper's ratio-EO constraints and regularized KL dual on binary and ACS data.",
               addresses="meta 5; Rr9T 1, 9; R1"),
    "A7": dict(name="Official implementations and additional documented adaptations",
               what="Official code (Fair Dummies, adversarial debiasing for EO, HGR learner) and paper-based "
                    "implementations (FairDRO chi^2, Zhang projection) plus FR-Train SP/EO extensions with "
                    "D_F, D_R, training-only assumed-clean holdout and robustness reweighting. Variational "
                    "InfoFair-inspired variants still omit the authors' density-ratio estimator.",
               addresses="bZmD 7; Rr9T 5"),
    "A8": dict(name="CMI without Z as input",
               what="The original train_cmi with use_sensitive=False.",
               addresses="meta 3; bZmD 3"),
    "A9": dict(name="Score-level separation diagnostics",
               what="Binned-score CMI with permutation null, and the cross-fitted gain of a gradient-boosting "
                    "probe predicting Z from (P, Y) over Y alone, for every randomized test point.",
               addresses="meta 3; bZmD 3"),
    "A10": dict(name="Theory checks",
                what="Probe lower bound on I(X;Z|Y) per dataset; semi-synthetic Adult with X independent of Z "
                     "given Y by construction; exact synthetic frontier and secant-line check.",
                addresses="meta 1; bZmD 5, 6; Rr9T 10"),
    "A11": dict(name="Budget attainment",
                what="For CMI budgets, lambda selected on validation; share of folds meeting the budget on test.",
                addresses="meta 2"),
    "A12": dict(name="ACS reporting",
                what="Label-group cell counts per fold and split, noise floor vs n, runtime per model, "
                     "hyperparameter table.",
                addresses="meta 5; Rr9T 4, 5"),
}
ALL_CORRECTIONS = tuple(CORRECTIONS)
ALL_ADDITIONS = tuple(ADDITIONS)

# ----------------------------------------------------------------------------------------------
# grids (the paper's grids unless marked NEW)
# ----------------------------------------------------------------------------------------------
LAMDAS_BINARY = np.linspace(0.0, 1.0, 11)                  # CMI, FairDRO, InfoFair (alpha scale)
LAMDAS_FAIRDUMMY = 8 ** np.linspace(0.0, 10.0, 11)         # FairDummy (multiplier)
ADV_FR_GRID = np.r_[0.0, 10.0 ** np.linspace(-2, 3, 11)]   # run_adv_fr_only's geometric grid
LAMDAS_ACS = np.linspace(0.0, 1.0, 21)                     # ACS runner
FERMI_GRID = ADV_FR_GRID                                   # NEW (multiplier, same grid as adversaries)
HGR_GRID = np.r_[np.linspace(0.0, 0.9, 10), 0.95, 0.98, 0.99]  # NEW ((1-mu)CE + mu HGR; author default 0.98)
TO_MIX_GRID = np.round(np.linspace(0.0, 1.0, 11), 2)       # NEW (weight on ThresholdOptimizer vs ERM (X))
FAIRPROJ_SLACK = [0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0]  # paper's ratio-EO tolerance alpha

# fidelity block (A7): grids of the official / paper-based versions (as in E7)
MU01_GRID = [0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.999, 0.9999, 0.99999]
MU_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
LAMF_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.89]
RHO_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
FAIRDRO_AUTHOR_RHO_GRID = [0.0, 0.01, 0.03, 0.1, 0.3, 0.5, 1.0, 1.5, 3.0, 5.0, 10.0]
INFOFAIR_AUTHOR_BETA_GRID = np.r_[0.0, np.logspace(-3, 1, 9)]
FAIRDUMMY_AUTHOR_MU_GRID = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.98, 0.99]

# ----------------------------------------------------------------------------------------------
# analysis settings
# ----------------------------------------------------------------------------------------------
DEGENERATE_FRAC = 0.05            # C2: validation MI below 5% of ERM (X) -> degenerate
TABLE_EO = (0.01, 0.02, 0.05)     # paper's thresholds (binary)
TABLE_CMI = (0.0025, 0.005, 0.01) # paper's thresholds (ACS)
CMI_BUDGETS = (0.0005, 0.001, 0.0025, 0.005, 0.01)   # A11
N_PERM = 100
NOISE_FLOOR_SIZES = (250, 500, 1000, 2000, 5000, 20000, 100000)

# ----------------------------------------------------------------------------------------------
# method names: `method` keeps the paper's short names (plots, colors); `label` is the precise name
# ----------------------------------------------------------------------------------------------
LABELS = {
    "FairDummy (author-code port)": "Fair Dummies (released code; 59 joint iterations plus pretraining)",
    "FairDRO (author-code port)": "FairDRO (author-code objective/update port; shared backbone)",
    "InfoFair SP (author-code port)": "InfoFair SP (released-code estimator/update port; shared backbone)",
    "InfoFair EO (author-code adaptation)": "InfoFair EO (Y-conditioned released-code estimator adaptation)",
    "ERM-Deep (X)": "ERM (X)",
    "ERM-Deep ([Z|X])": "ERM ([Z|X])",
    "Uniform random": "Uniform random",
    "CMI": "CMI (ours, [Z|X] input)",
    "CMI (X)": "CMI (ours, X-only input)",
    "Adversarial": "Adversarial-style (representation adversary D(h)->Z, no Y)",
    "FR-Train": "FR-Train-style (label-conditioned adversary D(p,Y); no robustness discriminator)",
    "FairDRO": "FairDRO-style (softmax group-DRO reweighting)",
    "InfoFair": "InfoFair-style (conditional contrastive surrogate)",
    "FairDummy": "Fair Dummies-style (discriminator on h; no moment term)",
    "ExpGrad": "ExpGrad (Fairlearn reductions, MLP base)",
    "ExpGrad (deterministic)": "ExpGrad (PMF > 0.5; derandomized diagnostic)",
    "ThresholdOptimizer": "Threshold Optimizer (Fairlearn randomized policy, logistic base)",
    "ThresholdOptimizer (deterministic)": "Threshold Optimizer (PMF > 0.5; derandomized diagnostic)",
    "ThresholdOptimizer (mix, deterministic)": "Threshold Optimizer mixture (PMF > 0.5; diagnostic)",
    "ThresholdOptimizer (mix)": "Threshold Optimizer mixed with ERM (X)",
    "FERMI": "FERMI (conditional ERMI, matched-backbone reimplementation)",
    "HGR": "HGR (Mary et al.; official facl KDE penalty)",
    "FairProjection": "FairProjection-KL (full-EO constraint extension; reimplementation)",
    # fidelity block
    "Adv. debiasing EO [official]": "Adversarial debiasing for EO (official code, author settings)",
    "Adv. debiasing EO [official, matched]": "Adversarial debiasing for EO (official code, matched budget)",
    "Zhang projection [paper-based]": "Zhang et al. (2018) with projection (paper-based)",
    "FR-Train D_F+D_R [paper-based]": "FR-Train-inspired legacy adaptation (D_F+D_R; no reweighting)",
    "FR-Train SP+robust [adaptation]": "FR-Train SP+robustness (matched-budget adaptation with reweighting)",
    "FR-Train EO+robust [adaptation]": "FR-Train EO+robustness (matched-budget adaptation with reweighting)",
    "FairDRO chi2 [paper-based]": "FairDRO, classwise chi^2 DRO (paper-based)",
    "InfoFair SP [paper-based]": "InfoFair-inspired variational SP (adaptation; no density-ratio estimator)",
    "InfoFair EO [paper-based]": "InfoFair-inspired variational EO (adaptation; no density-ratio estimator)",
    "Fair Dummies [official]": "Fair Dummies (official code, author settings)",
    "Fair Dummies [official, matched]": "Fair Dummies (official code, matched budget)",
    "HGR [official learner]": "HGR (official learner, author settings)",
}
FAMILY = {
    "FairDummy (author-code port)": "FairDummy",
    "FairDRO (author-code port)": "FairDRO",
    "InfoFair SP (author-code port)": "InfoFair", "InfoFair EO (author-code adaptation)": "InfoFair",
    "ERM-Deep (X)": "ERM", "ERM-Deep ([Z|X])": "ERM", "Uniform random": "ERM",
    "CMI": "CMI", "CMI (X)": "CMI",
    "Adversarial": "Adversarial", "Adv. debiasing EO [official]": "Adversarial",
    "Adv. debiasing EO [official, matched]": "Adversarial", "Zhang projection [paper-based]": "Adversarial",
    "FR-Train": "FR-Train", "FR-Train D_F+D_R [paper-based]": "FR-Train",
    "FR-Train SP+robust [adaptation]": "FR-Train", "FR-Train EO+robust [adaptation]": "FR-Train",
    "FairDRO": "FairDRO", "FairDRO chi2 [paper-based]": "FairDRO",
    "InfoFair": "InfoFair", "InfoFair SP [paper-based]": "InfoFair", "InfoFair EO [paper-based]": "InfoFair",
    "FairDummy": "Fair Dummies", "Fair Dummies [official]": "Fair Dummies",
    "Fair Dummies [official, matched]": "Fair Dummies",
    "HGR": "HGR", "HGR [official learner]": "HGR",
    "ExpGrad": "ExpGrad", "ThresholdOptimizer": "ThresholdOptimizer",
    "ExpGrad (deterministic)": "ExpGrad", "ThresholdOptimizer (deterministic)": "ThresholdOptimizer",
    "ThresholdOptimizer (mix, deterministic)": "ThresholdOptimizer",
    "ThresholdOptimizer (mix)": "ThresholdOptimizer", "FERMI": "FERMI", "FairProjection": "FairProjection",
}
VARIANT = {  # paper adaptation / official / paper-based / ours / added
    "FairDummy (author-code port)": "released code with controlled settings; author update loops",
    "FairDRO (author-code port)": "author-code port with controlled settings",
    "InfoFair SP (author-code port)": "author-code port with controlled settings",
    "InfoFair EO (author-code adaptation)": "author-code EO adaptation",
    "Adversarial": "paper adaptation", "FR-Train": "paper adaptation", "FairDRO": "paper adaptation",
    "InfoFair": "paper adaptation", "FairDummy": "paper adaptation",
    "Adv. debiasing EO [official]": "official", "Adv. debiasing EO [official, matched]": "official",
    "Fair Dummies [official]": "official", "Fair Dummies [official, matched]": "official",
    "HGR [official learner]": "official",
    "Zhang projection [paper-based]": "paper-based", "FR-Train D_F+D_R [paper-based]": "legacy adaptation",
    "FR-Train SP+robust [adaptation]": "adaptation", "FR-Train EO+robust [adaptation]": "adaptation",
    "FairDRO chi2 [paper-based]": "paper-based", "InfoFair SP [paper-based]": "adaptation",
    "InfoFair EO [paper-based]": "adaptation",
    "CMI": "ours", "CMI (X)": "ours",
    "FERMI": "added (paper backbone)", "HGR": "added (paper backbone)", "FairProjection": "added",
    "ThresholdOptimizer": "paper baseline (now run)", "ThresholdOptimizer (mix)": "paper baseline (now run)",
    "ThresholdOptimizer (deterministic)": "derandomized diagnostic", "ExpGrad (deterministic)": "derandomized diagnostic",
    "ThresholdOptimizer (mix, deterministic)": "derandomized diagnostic",
}
MAIN_METHODS = ["CMI", "CMI (X)", "Adversarial", "FR-Train", "FairDRO", "InfoFair", "FairDummy", "ExpGrad",
                "ThresholdOptimizer", "ThresholdOptimizer (deterministic)", "ThresholdOptimizer (mix)",
                "ThresholdOptimizer (mix, deterministic)", "ExpGrad (deterministic)", "FERMI", "HGR", "FairProjection",
                "ERM-Deep (X)", "ERM-Deep ([Z|X])", "Uniform random"]
Z_INPUT = {  # does the classifier take Z as an input?
    "FairDummy (author-code port)": False,
    "ERM-Deep (X)": False, "CMI (X)": False, "ExpGrad": False, "ThresholdOptimizer": True,
    "ThresholdOptimizer (mix)": True, "FairProjection": True, "Uniform random": False,
    "ThresholdOptimizer (deterministic)": True, "ThresholdOptimizer (mix, deterministic)": True,
    "ExpGrad (deterministic)": False,
    "Adv. debiasing EO [official]": False, "Adv. debiasing EO [official, matched]": False,
    "Fair Dummies [official]": False, "Fair Dummies [official, matched]": False, "HGR [official learner]": False,
}


def label(method: str) -> str:
    return LABELS.get(method, method)


def family(method: str) -> str:
    return FAMILY.get(method, method)


def out_dir(dataset: str, smoke: bool = False, root: Path | None = None) -> Path:
    base = Path(root) if root is not None else RESULTS
    return (base / "smoke" if smoke else base) / dataset
