"""
Analysis of the revised results -> CSV files read by notebooks/R1_revised_results.ipynb.

  flags        : C2 degenerate flag (validation I(Yhat;Y) < 5% of ERM (X) on the same fold/policy)
  select       : the paper's table rule (best mean target subject to mean constraint <= threshold), applied
                 independently inside EACH outer fold using inner validation, then reported on test; the original rule (test fold-means,
                 raw constraint, the paper's _orig_tables.best_under_constraint) is kept next to it
  budget       : A11 -- CMI budgets selected on validation; share of folds meeting the budget on test
  fidelity     : A7 -- paper adaptation vs official / paper-based versions
  score_level  : A9 -- soft CMI vs score-level dependence (binned-score CMI, probe gain)
  runtime      : A12 -- seconds per model and relative to ERM (X)
Outputs: results/revised/analysis/<dataset>_<kind>.csv
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd

from . import config as C

KEY = ["method", "policy", "lambda"]


def results_path(dataset: str, smoke=False, root=None) -> Path:
    return C.out_dir(dataset, smoke, root) / "results.csv"


def load(dataset: str, smoke=False, root=None) -> pd.DataFrame:
    df = pd.read_csv(results_path(dataset, smoke, root))
    df["lambda"] = pd.to_numeric(df["lambda"], errors="coerce")
    return add_flags(df)


def _lamkey(s):
    return s.fillna(-1.0).round(10)


def add_flags(df: pd.DataFrame, frac: float = C.DEGENERATE_FRAC) -> pd.DataFrame:
    df = df.copy()
    ref_split = "val"  # Never derive exclusion flags from held-out test labels.
    ref = (df[(df.method == "ERM-Deep (X)") & (df.split == ref_split)]
           .groupby(["fold", "policy"])["mi_yhat_y"].mean())
    sub = df[df.split == ref_split].copy()
    sub["_ref"] = [ref.get((f, p), np.nan) for f, p in zip(sub["fold"], sub["policy"])]
    sub["degenerate"] = (sub["mi_yhat_y"] < frac * sub["_ref"]) & ~sub["method"].isin(["ERM-Deep (X)"])
    sub["_lk"] = _lamkey(sub["lambda"])
    flag = sub.set_index(["method", "_lk", "fold", "policy"])["degenerate"]
    flag = flag[~flag.index.duplicated()]
    df["_lk"] = _lamkey(df["lambda"])
    idx = pd.MultiIndex.from_frame(df[["method", "_lk", "fold", "policy"]])
    df["degenerate"] = flag.reindex(idx).fillna(False).astype(bool).to_numpy()
    df["mi_ratio_to_erm_x"] = np.nan
    if len(ref):
        df["mi_ratio_to_erm_x"] = df["mi_yhat_y"] / np.array([ref.get((f, p), np.nan) for f, p in zip(df["fold"], df["policy"])])
    return df.drop(columns=["_lk"])


def _agg(d: pd.DataFrame, constraint: str, target: str) -> pd.DataFrame:
    d = d.copy()
    d["_lk"] = _lamkey(d["lambda"])
    d["_meets"] = np.nan
    g = d.groupby(["method", "policy", "_lk"], dropna=False)
    out = g.agg(lam=("lambda", "first"), constraint_mean=(constraint, "mean"), constraint_std=(constraint, "std"),
                target_mean=(target, "mean"), target_std=(target, "std"), n_folds=(target, "count"),
                degenerate_share=("degenerate", "mean")).reset_index()
    return out


def selected_fold_points(df: pd.DataFrame, *, dataset: str, constraint: str, thresholds,
                         targets=("acc", "auroc"), policies=("randomized", "deterministic"),
                         exclude_degenerate=False, expected_folds=None) -> pd.DataFrame:
    """Choose separately inside each outer fold, without consulting another fold.

    A pooled validation mean is NOT safe here: another outer fold's validation can
    contain the current outer test observations. Hyperparameters (including any
    threshold encoded by a candidate) must use only this fold's inner validation.
    Constant predictors remain legitimate feasible endpoints by default.
    """
    if not (df["split"] == "val").any():
        raise ValueError("Validation rows are required; refusing fallback to test selection")
    d = df.copy()
    d["_lk"] = _lamkey(d["lambda"])
    if "degenerate" not in d:
        d["degenerate"] = False
    keys = ["method", "policy", "fold", "_lk", "split"]
    if d.duplicated(keys).any():
        raise ValueError("Duplicate candidate/split rows; resolve cache versions before selection")
    V = d[(d.split == "val") & d.policy.isin(policies)]
    T = d[d.split == "test"].set_index(keys[:-1])
    rows = []
    # Missing folds must remain in the denominator, even if a method has no cache there.
    expected_folds = sorted(d.fold.unique()) if expected_folds is None else list(expected_folds)
    groups = ((method, policy, fold, full[(full.fold == fold) & (full.split == "val")])
              for (method, policy), full in d[d.policy.isin(policies)].groupby(["method", "policy"], sort=True)
              for fold in expected_folds)
    for method, policy, fold, group in groups:
        for eps in thresholds:
            for target in targets:
                row = {"dataset": dataset, "method": method, "label": C.label(method),
                       "family": C.family(method), "policy": policy, "fold": fold,
                       "constraint_metric": constraint, "constraint_threshold": eps,
                       "target_metric": target, "rule": "selected on same-fold inner validation",
                       "lambda": np.nan, "sel_constraint": np.nan, "sel_target": np.nan,
                       "test_constraint": np.nan, "test_target": np.nan,
                       "test_meets": np.nan, "degenerate": False, "threshold": np.nan,
                       "status": "no validation-feasible point"}
                candidate = group.dropna(subset=[constraint, target])
                candidate = candidate[candidate[constraint] <= eps]
                if exclude_degenerate:
                    candidate = candidate[~candidate.degenerate.astype(bool)]
                if len(candidate):
                    # Deterministic ties: higher utility, then lower violation, then smaller lambda.
                    best = candidate.sort_values([target, constraint, "_lk"],
                                                 ascending=[False, True, True], kind="stable").iloc[0]
                    row.update({"lambda": best["lambda"], "sel_constraint": best[constraint],
                                "sel_target": best[target], "degenerate": bool(best.degenerate),
                                "threshold": best.get("threshold", np.nan)})
                    key = (method, policy, fold, best["_lk"])
                    if key not in T.index:
                        row["status"] = "selected candidate missing test row"
                    else:
                        test = T.loc[key]
                        row.update({"status": "evaluated" if np.isfinite(test[constraint]) and np.isfinite(test[target]) else "test metric unavailable", "test_constraint": test[constraint],
                                    "test_target": test[target],
                                    "test_meets": float(test[constraint] <= eps)})
                rows.append(row)
    return pd.DataFrame(rows)


def select(df: pd.DataFrame, *, dataset: str, constraint: str, thresholds, targets=("acc", "auroc"),
           policies=("randomized", "deterministic"), select_on="val", exclude_degenerate=False,
           expected_folds=None) -> pd.DataFrame:
    """Report outer-test metrics after independent within-fold validation selection.

    No cross-fold averaging participates in selection. Report infeasible/missing
    folds explicitly; test attainment over evaluated folds is not a guarantee.
    """
    if select_on != "val":
        raise ValueError("select is validation-only; use original_rule for descriptive test selection")
    points = selected_fold_points(df, dataset=dataset, constraint=constraint, thresholds=thresholds,
                                 targets=targets, policies=policies, exclude_degenerate=exclude_degenerate,
                                 expected_folds=expected_folds)
    if points.empty:
        return points
    keys = ["dataset", "method", "label", "family", "policy", "constraint_metric",
            "constraint_threshold", "target_metric", "rule"]
    rows = []
    for key, group in points.groupby(keys, dropna=False, sort=True):
        ok = group[group.status == "evaluated"]
        chosen = group[group.sel_target.notna()]
        row = dict(zip(keys, key))
        lambdas = {str(int(r.fold)): (float(r["lambda"]) if pd.notna(r["lambda"]) else None)
                   for _, r in chosen.iterrows()}
        row.update({"lambda": chosen["lambda"].iloc[0] if len(chosen) and chosen["lambda"].nunique(dropna=False) == 1 else np.nan,
                    "selected_lambdas_by_fold": json.dumps(lambdas, sort_keys=True),
                    "sel_constraint_mean": chosen.sel_constraint.mean(), "sel_target_mean": chosen.sel_target.mean(),
                    "constraint_mean": ok.test_constraint.mean(), "constraint_std": ok.test_constraint.std(),
                    "target_mean": ok.test_target.mean(), "target_std": ok.test_target.std(),
                    "share_folds_test_meets": ok.test_meets.mean(),
                    "share_all_folds_test_meets": ok.test_meets.sum() / len(group),
                    "n_folds": len(ok), "n_folds_total": len(group),
                    "n_folds_validation_feasible": len(chosen),
                    "degenerate_share": chosen.degenerate.mean(),
                    "status": "all folds evaluated" if len(ok) == len(group) else "partial or infeasible"})
        rows.append(row)
    return pd.DataFrame(rows)


def original_rule(df: pd.DataFrame, *, dataset: str, is_acs: bool) -> pd.DataFrame:
    """Descriptive oracle only: original test-selected table, not a validation estimate."""
    from .. import _orig_tables as T
    d = df[df.split == "test"].copy()
    out = T.make_dataset_selected_table(d, dataset=dataset, is_acs=is_acs)
    if len(out):
        out["rule"] = "descriptive oracle selected on test fold-means; not deployable"
        out["label"] = out["method"].map(C.label)
    return out


def tables(df: pd.DataFrame, dataset: str, is_acs: bool) -> dict:
    cons = "cmi_yhat_z_given_y" if is_acs else "eo_gap"
    thr = C.TABLE_CMI if is_acs else C.TABLE_EO
    rev = select(df, dataset=dataset, constraint=cons, thresholds=thr)
    orig = original_rule(df, dataset=dataset, is_acs=is_acs)
    # Descriptive oracle difference only: not an unbiased estimate of selection optimism.
    opt = pd.DataFrame()
    if len(rev) and len(orig):
        o = orig.rename(columns={"target_mean": "orig_target_mean", "lambda": "orig_lambda",
                                 "constraint_threshold": "constraint_threshold"})
        o = o[["method", "policy", "constraint_threshold", "target_metric", "orig_lambda", "orig_target_mean"]]
        r = rev[["method", "policy", "constraint_threshold", "target_metric", "lambda", "target_mean",
                 "share_folds_test_meets"]]
        opt = o.merge(r, on=["method", "policy", "constraint_threshold", "target_metric"], how="outer")
        opt["descriptive_oracle_difference"] = opt["orig_target_mean"] - opt["target_mean"]
        opt.insert(0, "dataset", dataset)
    return {"selected": rev, "original_rule": orig, "optimism": opt}


def budget_attainment(df: pd.DataFrame, dataset: str, budgets=C.CMI_BUDGETS, policy="randomized") -> pd.DataFrame:
    """A11: largest within-fold validation I(Yhat;Y) with raw plug-in CMI <= budget; test attainment."""
    cons = "cmi_yhat_z_given_y"
    s = select(df, dataset=dataset, constraint=cons, thresholds=budgets, targets=("mi_yhat_y",), policies=(policy,))
    return s.rename(columns={"constraint_threshold": "budget"})


def fidelity(df: pd.DataFrame, dataset: str, budgets=(0.0005, 0.001, 0.0025)) -> pd.DataFrame:
    fams = {"Adversarial", "FR-Train", "FairDRO", "InfoFair", "Fair Dummies", "HGR", "CMI"}
    d = df[df["family"].isin(fams)]
    rows = []
    b = budget_attainment(d, dataset, budgets=budgets)
    e = select(d, dataset=dataset, constraint="eo_gap", thresholds=(0.05,), targets=("acc", "auroc"),
               policies=("deterministic",))
    probe = None
    if "probe_gain" in d.columns:
        chosen = selected_fold_points(d, dataset=dataset, constraint="cmi_yhat_z_given_y", thresholds=budgets,
                                      targets=("mi_yhat_y",), policies=("randomized",))
        chosen = chosen[chosen.status == "evaluated"].assign(_lk=lambda x: _lamkey(x["lambda"]))
        test = d[(d.split == "test") & (d.policy == "randomized")].assign(_lk=lambda x: _lamkey(x["lambda"]))
        joined = chosen.merge(test[["method", "fold", "_lk", "probe_gain"]],
                              on=["method", "fold", "_lk"], validate="many_to_one")
        probe = joined.groupby(["method", "constraint_threshold"])["probe_gain"].mean()
    for m in sorted(d["method"].unique(), key=lambda x: (C.family(x), C.VARIANT.get(x, ""), x)):
        row = {"dataset": dataset, "family": C.family(m), "method": m, "variant": C.VARIANT.get(m, "baseline"),
               "z_input": C.Z_INPUT.get(m, True), "label": C.label(m)}
        for bb in budgets:
            r = b[(b.method == m) & (b.budget == bb)]
            row[f"test_MI@rawCMI<={bb}"] = r["target_mean"].iloc[0] if len(r) else np.nan
            row[f"share_folds_meet@{bb}"] = r["share_folds_test_meets"].iloc[0] if len(r) else np.nan
            if probe is not None and len(r):
                row[f"probe_gain@{bb}"] = probe.get((m, bb), np.nan)
        for tgt in ("acc", "auroc"):
            r = e[(e.method == m) & (e.target_metric == tgt)]
            row[f"det_{tgt}@EO<=0.05"] = r["target_mean"].iloc[0] if len(r) else np.nan
            if tgt == "acc":
                row["det_share_folds_meet_EO"] = r["share_folds_test_meets"].iloc[0] if len(r) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def score_level(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    if "probe_gain" not in df.columns:
        return pd.DataFrame()
    d = df[(df.split == "test") & (df.policy == "randomized")].copy()
    d["_lk"] = _lamkey(d["lambda"])
    cols = [c for c in ["mi_yhat_y", "cmi_yhat_z_given_y", "cmi_calibrated", "cmi_null_q95", "score_cmi",
                        "score_cmi_calibrated", "probe_gain", "probe_auc", "eo_gap", "acc", "degenerate"] if c in d]
    g = d.groupby(["method", "_lk"]).agg(**{"lambda": ("lambda", "first")}, **{c: (c, "mean") for c in cols}).reset_index()
    g.insert(0, "dataset", dataset)
    g["z_input"] = g["method"].map(lambda m: C.Z_INPUT.get(m, True))
    g["family"] = g["method"].map(C.family)
    return g.drop(columns=["_lk"])


def runtime(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    d = df[(df.split == "test") & (df.policy == "randomized")]
    if "anchor_note" in d.columns:   # ACS: alpha = 0 rows reuse ERM ([Z|X]); not separately trained
        d = d[~d["anchor_note"].astype(str).str.startswith("shared")]
    g = d.groupby("method")["runtime_sec"].agg(["mean", "median", "count"]).reset_index()
    erm = g.loc[g.method == "ERM-Deep (X)", "mean"]
    g["relative_to_erm_x"] = g["mean"] / (float(erm.iloc[0]) if len(erm) and erm.iloc[0] > 0 else np.nan)
    g.insert(0, "dataset", dataset)
    return g


def analyze(dataset: str, smoke=False, root=None) -> dict:
    is_acs = dataset.startswith("ACS")
    df = load(dataset, smoke, root)
    out_dir = (Path(root) if root else C.RESULTS) / ("smoke" if smoke else "") / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = tables(df, dataset, is_acs)
    res["budget"] = budget_attainment(df, dataset)
    res["fidelity"] = fidelity(df, dataset) if not is_acs else pd.DataFrame()
    res["score_level"] = score_level(df, dataset)
    res["runtime"] = runtime(df, dataset)
    for k, v in res.items():
        if v is not None and len(v):
            v.to_csv(out_dir / f"{dataset}_{k}.csv", index=False)
    df.to_csv(C.out_dir(dataset, smoke, root) / "results_flagged.csv", index=False)
    return res


# ----------------------------------------------------------------------------------------------
# meta tables (corrections, additions, hyperparameters)
# ----------------------------------------------------------------------------------------------
def meta_tables(root=None, smoke=False):
    import inspect
    import json
    from dataclasses import asdict
    out = (Path(root) if root else C.RESULTS) / ("smoke" if smoke else "") / "meta"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"id": k, **v} for k, v in {**C.CORRECTIONS, **C.ADDITIONS}.items()]).to_csv(
        out / "corrections_and_additions.csv", index=False)
    from .. import _orig_binary as B, _orig_acs as A
    from . import methods_added as MA
    from sepfair import postproc as PP
    from sepfair.models import TrainConfig
    epochs = 2 if smoke else 60

    def defaults(fn):
        return {k: v.default for k, v in inspect.signature(fn).parameters.items()
                if v.default is not inspect._empty and k not in ("z", "cfg")}

    def grid_values(values):
        values = list(map(float, values))
        return [values[0], values[len(values)//2], values[-1]] if smoke else values

    spec = [
        ("binary", "ERM-Deep (X) / ([Z|X])", B.train_base_erm, "--", "single point"),
        ("binary", "CMI / CMI (X)", B.train_cmi, "alpha", grid_values(C.LAMDAS_BINARY)),
        ("binary", "FairDRO", B.train_fairdro, "alpha", grid_values(C.LAMDAS_BINARY)),
        ("binary", "InfoFair", B.train_infofair, "alpha", grid_values(C.LAMDAS_BINARY)),
        ("binary", "Adversarial", B.train_adversarial_alt, "multiplier", grid_values(C.ADV_FR_GRID)),
        ("binary", "FR-Train", B.train_fr, "multiplier", grid_values(C.ADV_FR_GRID)),
        ("binary", "FairDummy", B.train_fairdummy, "multiplier", grid_values(C.LAMDAS_FAIRDUMMY)),
        ("binary", "ExpGrad", B.train_expgrad, "--", "Fairlearn default eps=0.01, max_iter=50"),
        ("binary", "ThresholdOptimizer", B.train_threshold, "--", "single randomized empirical-EO policy"),
        ("binary", "ThresholdOptimizer (deterministic)", B.train_threshold, "--", "fixed PMF[1] > 0.5; ties 0"),
        ("binary", "ThresholdOptimizer (mix)", B.train_threshold, "mixture weight", grid_values(C.TO_MIX_GRID)),
        ("binary", "FERMI", MA.train_fermi_orig, "multiplier", grid_values(C.FERMI_GRID)),
        ("binary", "HGR", MA.train_hgr_orig, "mu", grid_values(C.HGR_GRID)),
        ("binary", "FairProjection", MA.fit_fairprojection, "ratio-EO tolerance alpha",
         [C.FAIRPROJ_SLACK[0], C.FAIRPROJ_SLACK[5]] if smoke else C.FAIRPROJ_SLACK),
        ("ACS", "ERM-Deep (X) / ([Z|X])", A.train_base_erm, "--", "single point"),
        ("ACS", "CMI / CMI (X)", A.train_cmi_gradnorm, "alpha", grid_values(C.LAMDAS_ACS)),
        ("ACS", "Adversarial", A.train_adversarial_alt, "alpha -> alpha/(1-alpha), inf at 1", grid_values(C.LAMDAS_ACS)),
        ("ACS", "FR-Train", A.train_fr, "alpha -> alpha/(1-alpha), inf at 1", grid_values(C.LAMDAS_ACS)),
        ("ACS", "FairDRO", A.train_fairdro, "alpha", grid_values(C.LAMDAS_ACS)),
        ("ACS", "InfoFair", A.train_infofair, "alpha", grid_values(C.LAMDAS_ACS)),
        ("ACS", "FERMI", MA.train_fermi_orig, "multiplier", grid_values(C.FERMI_GRID)),
        ("ACS", "FairProjection", MA.fit_fairprojection, "ratio-EO tolerance alpha",
         [C.FAIRPROJ_SLACK[0], C.FAIRPROJ_SLACK[5]] if smoke else C.FAIRPROJ_SLACK),
    ]
    rows = []
    for setting, name, fn, knob, grid in spec:
        batch_size = 256 if setting == "binary" else 2048
        effective = defaults(fn)
        effective.pop("lam", None); effective.pop("mu", None)
        effective.update(epochs=epochs, batch_size=batch_size)
        effective.setdefault("weight_decay", 0.0)
        backbone = "Net: MLP hidden widths [128,128], ReLU, dropout 0.2"
        z_input = "[scalar Z | X]" if setting == "binary" else "[onehot(Z) | X]"
        if "ERM-Deep" in name or "CMI /" in name:
            z_input += "; X-only variant omits Z"
            effective["use_sensitive"] = "True for (Z,X) variant; False for X-only variant"
        s_used = f"epochs={epochs}, batch_size={batch_size}, Adam lr=0.001"
        policy = "randomized posterior; deterministic validation-optimal global threshold (binary) / argmax (ACS)"
        notes = ""
        seed = "42"
        if setting == "ACS":
            offsets = {"Adversarial": "20 + int(1000*alpha)", "FR-Train": "30 + int(1000*alpha)",
                       "FairDRO": "40 + int(1000*alpha)", "InfoFair": "50 + int(1000*alpha)",
                       "FERMI": "70 + zero_based_grid_index", "FairProjection": "80 (base); fold (projection subsample)",
                       "ERM-Deep (X) / ([Z|X])": "0 (X) or 1 (Z,X)",
                       "CMI / CMI (X)": "10 (Z,X) or 60 (X), plus int(1000*alpha)"}
            seed = "42 + 1000*fold + " + offsets.get(name, "method offset")
            if name in ("Adversarial", "FR-Train", "FairDRO", "InfoFair", "CMI / CMI (X)"):
                notes = "alpha=0 shares normalized-CE ERM anchor; FERMI zero is trained separately"
        if name.startswith("ThresholdOptimizer"):
            effective = {"base": "StandardScaler + LogisticRegression", "solver": "lbfgs", "max_iter": 1000,
                         "C": 1.0, "penalty": "l2", "postprocess_val_frac": .25, "seed": 42,
                         "constraints": "equalized_odds", "prefit": True, "predict_method": "predict_proba",
                         "grid_size": 1000, "flip": False, "objective": "accuracy_score"}
            s_used = "Scaled logistic base on 75% of inner training; randomized ThresholdOptimizer fitted on remaining 25%; independent selection-validation"
            backbone = "LogisticRegression (L2 penalty, C=1, lbfgs, max_iter=1000); StandardScaler"
            z_input = "base classifier: X only; group-specific postprocessor: Z required at deployment"
            policy = "randomized policy; deterministic diagnostic uses PMF[1] > 0.5 (ties 0), with no inherited EO guarantee"
            if name.endswith("(mix)"):
                s_used += f"; mixed with ERM(X), epochs={epochs}, batch_size=256, Adam lr=0.001"
                policy = "randomized PMF mixture only; no straight-line information-plane claim"
        if name == "FairProjection":
            effective = defaults(PP.fit_fairprojection)
            effective.pop("slack"); effective.pop("lr")  # unused compatibility argument, not a learning rate
            effective.update(use_sensitive=True, solver="L-BFGS-B", zeta="n_fit**(-1/2)",
                             base_epochs=epochs, base_batch_size=batch_size, base_lr=.001,
                             base_weight_decay=.0001, base_normalize_ce=True, postprocess_val_frac=.25,
                             temperature_grid="exp(linspace(log(0.25), log(4), 41))",
                             solver_gtol=1e-8, solver_ftol=1e-12, solver_maxls=40)
            s_used = (f"ERM(X,Z) base: epochs={epochs}, batch_size={batch_size}, Adam lr=0.001, normalized CE; "
                      "base uses 75% of inner training, projection 25%; ratio-EO constraints and regularized KL "
                      "dual Eq.(8), L-BFGS-B maxiter=2000, zeta=n_fit^(-1/2); at most 20000 fitting samples; "
                      "temperature selected on projection-fitting data; observed zero-count cells omitted")
            backbone += "; ERM(X,Z) followed by KL(projected || base) projection"
            policy = "probabilistic policy; binary hard argmax diagnostic / ACS argmax do not inherit ratio-EO guarantees"
            notes = ("Reimplementation with alternate solver, all (label,group,output) ratio constraints; "
                     "plug-in posterior assumes conditional calibration; regularization permits constraint residual; "
                     "selection-validation and test labels never enter projection fitting")
            seed = ("base=42; projection fitting split=42; projection subsample=fold" if setting == "binary" else
                    "base=42+1000*fold+80; projection fitting split=42; projection subsample=fold")
        if name == "ExpGrad":
            effective.pop("epochs", None); effective["epochs_base"] = epochs
            effective.update(eps=.01, max_iter=50, difference_bound=.01)
            s_used = f"Fairlearn ExponentiatedGradient(EqualizedOdds()), eps=0.01, max_iter=50; sample-weighted Net base, {epochs} epochs, batch 256, Adam lr=0.001, weight_decay=0.0001"
            z_input = "X-only classifier; Z supplied to training constraints"
            policy = "own Fairlearn mixture PMF (C3); hard argmax diagnostic"
        if name == "FERMI":
            effective.update(lr=.001, lr_w=.1, kw=1)
            s_used += "; raw CE + multiplier*conditional ERMI; one W ascent SGD step per minibatch, lr_w=0.1; closed-form W initialization"
            notes = "lambda=0 trains raw CE (not the normalized-CE ERM anchor); objective cross-check is not training-equivalence proof"
        if name == "InfoFair":
            effective["nce_tau"] = .1
            effective["contrastive_projection_dim"] = 64
            backbone += "; bias-free linear logits-to-64 projection, L2-normalized for InfoNCE"
            notes += "; conditional InfoNCE adaptation, not the cited statistical-parity variational/density-ratio implementation"
        if name == "Adversarial":
            backbone += "; linear representation-to-sensitive discriminator"
        elif name == "FR-Train":
            backbone += "; label-conditioned discriminator, one hidden ReLU layer width64; no robustness discriminator"
        elif name == "FairDummy":
            backbone += "; discriminator hidden widths [128,128], ReLU, representation input"
        effective["seed"] = seed
        rows.append({"setting": setting, "method": name, "label": C.label(name),
                     "function": f"{fn.__module__}.{fn.__name__}", "tradeoff_knob": knob,
                     "grid": json.dumps(grid), "training": s_used,
                     "other_defaults": "; ".join(f"{k}={v}" for k, v in effective.items()),
                     "effective_settings_json": json.dumps(effective, sort_keys=True),
                     "backbone": backbone, "z_input": z_input, "seed": seed,
                     "policy": policy, "notes": notes, "variant": C.VARIANT.get(name, "paper pipeline")})
    cfg = TrainConfig(epochs=epochs, batch_size=256, lr=.001, seed=42, use_sensitive_input=True)
    for name, knob, grid, fn, kw in MA.fidelity_specs(smoke):
        effective = defaults(fn)
        effective.pop(knob, None)
        effective.update(kw)
        official = "official" in name
        if official:
            training = (f"Authors' learner; Adam lr={effective['lr']}, batch_size={effective['batch_size']}, "
                        f"epochs={effective['epochs']}; wrapper overrides included in effective_settings_json")
            backbone = "authors' deep_model: one hidden layer width 64, ReLU, dropout 0.5"
            notes = "Bundled authors/reference code"
            if "matched" in name:
                notes += "; wrapper uses 100 epochs and additional pretraining, not a 60-epoch match"
        else:
            common_keys = ("epochs", "batch_size", "lr", "weight_decay", "hidden", "dropout", "seed",
                           "use_sensitive_input", "infer_batch")
            effective = {**{k: asdict(cfg)[k] for k in common_keys}, **effective}
            if name.startswith(("FR-Train", "InfoFair", "Zhang")):
                effective["lr_adv"] = cfg.lr_adv
            training = f"sepfair MLP, epochs={epochs}, batch_size=256, Adam lr=0.001, weight_decay=0"
            backbone = "MLP hidden widths [128,128], ReLU, dropout 0.2"
            notes = "Paper-based implementation; see explicit method label for adaptation status"
        if name.startswith("FR-Train"):
            effective.update(disc_hidden=cfg.disc_hidden, warmup_epochs=epochs//8, reweight_every_epochs=1,
                             generator_updates_per_minibatch=1, clean_source="training-only random holdout, assumed clean")
            training += (f"; D_F and D_R: one hidden layer width64, Adam lr_adv=0.001; lam_r=0.1; clean_frac=0.1; "
                         f"warmup={epochs//8} epochs; published-form robustness weights on utility and fairness losses, refreshed each epoch")
            notes = ("SP: D_F(p); EO adaptation: D_F(p,Y). D_R distinguishes (X,Z,p) from training-holdout (X,Z,onehotY). "
                     "Matched-budget adaptation with differentiable robustness term; no official-code equivalence claim; "
                     "clean holdout is assumed clean and disjoint from classifier training, selection-validation, and test")
        elif name.startswith("InfoFair"):
            effective["disc_hidden"] = cfg.disc_hidden
            backbone += "; sensitive-attribute predictor has one hidden ReLU layer width64"
            notes = "Variational SP/EO adaptation; authors' density-ratio estimator omitted"
        elif name.startswith("Zhang"):
            backbone += "; linear discriminator, 2K probability/label-product inputs"
        if official:
            effective["seed"] = 42
            if name.startswith(("Adv.", "Fair Dummies")):
                backbone += "; discriminator hidden widths [32,32,32], ReLU"
        rows.append({"setting": "binary (A7 comparisons)", "method": name, "label": C.label(name),
                     "function": f"{fn.__module__}.{fn.__name__}", "tradeoff_knob": knob,
                     "grid": json.dumps(list(map(float, grid))), "training": training,
                     "other_defaults": "; ".join(f"{k}={v}" for k, v in effective.items()),
                     "effective_settings_json": json.dumps(effective, sort_keys=True), "backbone": backbone,
                     "z_input": "X-only classifier (authors' convention)" if official else "[onehot(Z) | X]",
                     "seed": "42", "notes": notes, "variant": C.VARIANT.get(name, "paper-based")})
    from .author_settings import export_author_settings
    author_rows, author_manifest = export_author_settings(out, smoke)
    rows.extend(author_rows)
    pd.DataFrame(rows).to_csv(out / "hyperparameters.csv", index=False)
    provenance = {
        "scope": "Configured revised defaults; this file does not assert that every method/fold was executed",
        "smoke": bool(smoke),
        "FERMI": {"paper": "https://arxiv.org/abs/2102.12586",
                  "code": "https://github.com/optimization-for-data-driven-science/FERMI",
                  "implementation": "conditional ERMI min-max, matched backbone; official DP objective cross-check only"},
        "FairProjection": {"paper": "https://papers.nips.cc/paper_files/paper/2022/file/fd5013ea0c3f96931dec77174eaf9d80-Paper-Conference.pdf",
                           "source_commit": "5f478cafbc2e9f6d07d58636bc677ea269c1b905",
                           "code": "https://github.com/HsiangHsu/Fair-Projection",
                           "implementation": "ratio-EO, regularized KL Eq.(8), L-BFGS-B instead of ADMM; X,Z base; no test-label inputs"},
        "FR-Train SP/EO+robust": {"paper": "https://proceedings.mlr.press/v119/roh20a.html",
                                "code": "https://github.com/yuji-roh/fr-train",
                                "source_commit": "7165502d62cacf75df3a40b760809c10865ecacc",
                                "implementation": "documented adaptations with both discriminators, training-only assumed-clean holdout and robustness reweighting"},
        "InfoFair": {"code": "https://github.com/jiank2/InfoFair",
                     "implementation": "historical: conditional contrastive and variational adaptations; separate source-tested released-estimator SP port and explicit EO adaptation include the released density term"},
        "author_comparisons": {"settings_manifest": "author_settings_manifest.json",
                               "settings_csv": author_manifest["settings_csv"],
                               "per_fit_grid_csv": author_manifest["grid_csv"],
                               "scope": author_manifest["scope"],
                               "implementation_sha256": author_manifest["source_sha256"]["author_baselines.py"]},
        "ThresholdOptimizer": {"docs": "https://fairlearn.org/main/user_guide/mitigation/postprocessing.html",
                               "implementation": "randomized Fairlearn policy; hard argmax diagnostic has no inherited EO guarantee"},
    }
    (out / "baseline_provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    return out
