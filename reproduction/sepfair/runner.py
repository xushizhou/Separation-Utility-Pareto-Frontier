"""
Experiment runner.

Protocol (identical for every method):
  for each of the 5 outer folds:
    split the training fold 80/20 into train / validation (stratified on (Y,Z));
    fit on train (post-processors: fit on validation, on top of ERM (X,Z));
    predict validation and test;
    compute all metrics on validation AND test, for the randomized policy
    (Yhat ~ P) and the deterministic policy (binary: threshold chosen on validation;
    multiclass: argmax).
Operating points are later chosen from validation rows only (selection.py); test rows
are only read for final reporting.  Each run is cached as runs/<key>.json, so the
runner can be stopped and resumed; predictions can be saved as .npz for re-analysis.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .diagnostics import score_level_separation, cell_summary
from .data import train_val_split, Dataset
from . import models as MD
from . import postproc as PP


# ----------------------------------------------------------------------------
# method registry
# ----------------------------------------------------------------------------
@dataclass
class MethodSpec:
    name: str                 # display name; adaptations are labelled as such
    kind: str                 # 'erm' | 'inproc' | 'post' | 'const'
    param: str | None = None  # name of the swept parameter
    grid: list = field(default_factory=lambda: [None])
    fn: object = None
    kwargs: dict = field(default_factory=dict)
    binary_only: bool = False
    note: str = ""


ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]
# multiplier grids, 13 values each.  Adversarial losses are O(1); information penalties
# (CMI, ERMI) are O(1e-3), and the measured mu_eff of CMI-GN reaches ~1e3-1e4, so the
# information-penalty grid extends to 1e4 to cover the same part of the frontier.
MU_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]          # adversarial
MU_GRID_INFO = [0.0] + [float(f"{v:.3g}") for v in np.logspace(-1, 4, 12)]                 # CMI-raw, FERMI
SLACK_GRID = [0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.003, 0.002, 0.001, 5e-4, 2e-4, 0.0]
MIX_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0]   # weight on ThresholdOptimizer vs ERM
EG_GRID = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002]
EPS_TARGET_GRID = [2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2]
SHRINK_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98, 0.99]   # weight on the class prior
DET_LAMS = (0.0, 1.0, 3.0, 10.0)   # decision thresholds maximizing acc - lam * EO on validation


def main_methods(alpha_grid=ALPHA_GRID, mu_grid=MU_GRID, mu_grid_info=None, slack_grid=SLACK_GRID,
                 mix_grid=MIX_GRID, eg_grid=EG_GRID, eg_base="mlp", include=None,
                 include_original_versions=True, mu01_grid=None, lamf_grid=None, rho_grid=None):
    """Main comparison set (13 grid values for every swept in-processing method)."""
    mu01_grid = MU01_GRID if mu01_grid is None else mu01_grid
    lamf_grid = LAMF_GRID if lamf_grid is None else lamf_grid
    rho_grid = RHO_GRID if rho_grid is None else rho_grid
    mu_grid_info = MU_GRID_INFO if mu_grid_info is None else mu_grid_info
    if mu_grid is not MU_GRID and mu_grid_info is MU_GRID_INFO:
        mu_grid_info = mu_grid  # smoke / custom grids
    specs = [
        MethodSpec("ERM (X)", "erm", kwargs={"use_z": False}),
        MethodSpec("ERM (X,Z)", "erm", kwargs={"use_z": True}),
        MethodSpec("CMI-GN (ours)", "inproc", "alpha", list(alpha_grid), MD.train_cmi,
                   {"variant": "gradnorm"}),
        MethodSpec("FERMI (reimpl.)", "inproc", "mu", list(mu_grid_info), MD.train_fermi, {},
                   note="Lowy et al. 2022, conditional ERMI, SGDA"),
        MethodSpec("Adversarial", "inproc", "mu", list(mu_grid), MD.train_adversarial),
        MethodSpec("Y-cond. adversary (FR-Train-style)", "inproc", "mu", list(mu_grid),
                   MD.train_ycond_adversary, note="fairness discriminator of FR-Train only"),
        MethodSpec("Fair Dummies-style", "inproc", "mu", list(mu_grid), MD.train_fair_dummies),
        MethodSpec("FairDRO", "inproc", "alpha", [a for a in alpha_grid] , MD.train_fairdro),
        MethodSpec("Cond. InfoNCE (InfoFair-style)", "inproc", "alpha", list(alpha_grid),
                   MD.train_cond_infonce, note="separation adaptation of InfoFair"),
        MethodSpec("ExpGrad", "post", "difference_bound", list(eg_grid), None,
                   {"base": eg_base}, binary_only=True),
        MethodSpec("ThresholdOptimizer (mix with ERM)", "post", "t", list(mix_grid), None, {},
                   binary_only=True, note="Hardt et al.; exact EO at t=1; Fairlearn has no relaxed EO"),
        MethodSpec("FairProjection-KL (reimpl.)", "post", "slack", list(slack_grid), None, {}),
        MethodSpec("Mean-gap L2 penalty", "inproc", "mu", list(mu_grid_info), MD.train_mean_gap, {},
                   note="direct statistic: squared gap of group vs class mean posteriors"),
        MethodSpec("ERM shrunk to prior (sanity)", "post", "t", list(SHRINK_GRID), None, {},
                   note="ERM (X,Z) mixed with the class prior; no fairness training at all"),
        MethodSpec("Uniform", "const"),
    ]
    if include_original_versions:
        specs += original_versions(mu01_grid=mu01_grid, lamf_grid=lamf_grid, rho_grid=rho_grid,
                                   beta_grid=list(mu_grid))
    if include is not None:
        specs = [s for s in specs if s.name in include]
    return specs


MU01_GRID = [0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.999, 0.9999, 0.99999]
LAMF_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.89]
RHO_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]


def original_versions(mu01_grid=MU01_GRID, lamf_grid=LAMF_GRID, rho_grid=RHO_GRID, beta_grid=MU_GRID):
    """
    The baselines' ORIGINAL formulations next to the paper's adaptations (see METHOD_AUDIT.md):
    official authors' code (binary Z; Z not an input, as in the originals; training budget matched to
    the shared protocol) and paper-based reimplementations where the official code is GitHub-only.
    """
    from . import official as OF, faithful as FT
    matched = {"lr": 1e-3, "batch_size": 256}
    return [
        MethodSpec("Adv. debiasing EO [official code]", "inproc", "mu", list(mu01_grid), OF.train_adv_debiasing_official,
                   {**matched, "steps": 60, "epochs": 100}, binary_only=True, note="fair_dummies/others/adv_debiasing.py"),
        MethodSpec("Fair Dummies [official code]", "inproc", "mu", list(mu01_grid), OF.train_fair_dummies_official,
                   {**matched, "pretrain": 60, "epochs": 100}, binary_only=True, note="fair_dummies.EquiClassLearner"),
        MethodSpec("HGR [official code]", "inproc", "mu", list(mu01_grid), OF.train_hgr_official, {}, binary_only=True,
                   note="Mary et al. 2019 via criteo facl"),
        MethodSpec("FR-Train [paper-based: D_F + D_R]", "inproc", "lam_f", list(lamf_grid), FT.train_frtrain_full,
                   note="verify against github.com/yuji-roh/fr-train"),
        MethodSpec("FairDRO [paper-based: classwise chi2]", "inproc", "rho", list(rho_grid), FT.train_fairdro_chi2,
                   note="verify against github.com/sangwon-jung94/FairDRO"),
        MethodSpec("InfoFair [paper-based: variational, SP target]", "inproc", "beta", list(beta_grid),
                   FT.train_infofair_variational, {"conditional": False}, note="verify against github.com/jiank2/InfoFair"),
    ]


def ablation_methods(alpha_grid=ALPHA_GRID, mu_grid=MU_GRID_INFO, eps_grid=EPS_TARGET_GRID):
    return [
        MethodSpec("ERM (X,Z)", "erm", kwargs={"use_z": True}),
        MethodSpec("CMI-GN (ours)", "inproc", "alpha", list(alpha_grid), MD.train_cmi, {"variant": "gradnorm"}),
        MethodSpec("CMI-raw (fixed mu)", "inproc", "mu", list(mu_grid), MD.train_cmi, {"variant": "raw"}),
        MethodSpec("CMI-GN debiased", "inproc", "alpha", list(alpha_grid), MD.train_cmi, {"variant": "debiased"}),
        MethodSpec("CMI-GN, MI utility", "inproc", "alpha", list(alpha_grid), MD.train_cmi, {"variant": "miutil"}),
        MethodSpec("CMI-dual (budget)", "inproc", "eps_target", list(eps_grid), MD.train_cmi, {"variant": "dual"}),
        MethodSpec("FERMI (reimpl.)", "inproc", "mu", list(mu_grid), MD.train_fermi, {}),
        MethodSpec("FERMI-GN", "inproc", "alpha", list(alpha_grid), MD.train_fermi, {"gradnorm": True}),
    ]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def _thr_grid(s, n=256):
    return np.unique(np.quantile(s, np.linspace(0.005, 0.995, n)))


def choose_threshold(p1_val, y_val, z_val, mode="acc", lam_det=1.0):
    best_t, best = 0.5, -np.inf
    for t in _thr_grid(p1_val):
        yhat = (p1_val >= t).astype(int)
        acc = (yhat == y_val).mean()
        obj = acc
        if mode == "fair":
            obj = acc - lam_det * M.eo_gaps(M.onehot(yhat, 2), y_val, z_val, 2, int(z_val.max()) + 1)["eo_gap_max"]
        if obj > best:
            best, best_t = obj, float(t)
    return best_t


PROTOCOL = "v3"  # v3: post-processors fit on one validation half; threshold grid; val score metrics


def _fit_predict(spec: MethodSpec, value, ds: Dataset, parts, cfg: MD.TrainConfig, base_cache):
    """
    Returns (P_val_soft, P_test_soft, deterministic_from_soft, info, val_part) where
    val_part is "val" (full validation split) or "val_sel" (selection half, post-processors).
    """
    (Xa, ya, za), (Xv, yv, zv), (Xt, yt, zt), (Xvf, yvf, zvf), (Xvs, yvs, zvs) = parts
    K, G = ds.K, ds.G
    if spec.kind == "const":
        pred = MD.ConstantPredictor(np.ones(K) / K)
        return pred.predict_proba(Xv, zv), pred.predict_proba(Xt, zt), True, {"runtime_sec": 0.0}, "val"
    if spec.kind == "erm":
        pred, info = MD.train_erm(Xa, ya, za, K, G, cfg, **spec.kwargs)
        if spec.kwargs.get("use_z", True):
            base_cache["erm_xz"] = pred
        return pred.predict_proba(Xv, zv), pred.predict_proba(Xt, zt), True, info, "val"
    if spec.kind == "inproc":
        kw = dict(spec.kwargs)
        if spec.param:
            kw[spec.param] = value
        pred, info = spec.fn(Xa, ya, za, K, G, cfg, **kw)
        return pred.predict_proba(Xv, zv), pred.predict_proba(Xt, zt), True, info, "val"
    # post-processor that carries its own fit function (e.g. the paper's train_threshold)
    if spec.fn is not None:
        kw = dict(spec.kwargs)
        if spec.param:
            kw[spec.param] = value
        pol, info = spec.fn(Xa, ya, za, K, G, cfg, **kw)
        return pol.policy_pmf(Xv, zv), pol.policy_pmf(Xt, zt), False, info, "val"
    # post-processing on top of ERM (X,Z)
    if "erm_xz" not in base_cache:
        base_cache["erm_xz"], _ = MD.train_erm(Xa, ya, za, K, G, cfg, use_z=True)
    base = base_cache["erm_xz"]
    if spec.name.startswith("ERM shrunk"):
        prior = np.bincount(ya, minlength=K) / len(ya)
        pol = PP.MixturePolicy(PP.ConstantPolicy(prior), base, value, K)
        # a soft score: binary deterministic thresholds are chosen on validation as for ERM
        return pol.policy_pmf(Xv, zv), pol.policy_pmf(Xt, zt), True, {"runtime_sec": 0.0}, "val"
    if spec.name.startswith("ThresholdOptimizer"):
        if "to" not in base_cache:
            base_cache["to"] = PP.fit_threshold_optimizer(base, Xvf, yvf, zvf)
        to_pol, info = base_cache["to"]
        pol, info = PP.MixturePolicy(to_pol, base, value, K), dict(info)
    elif spec.name.startswith("ExpGrad"):
        # reductions train on the training split like in-processing methods
        pol, info = PP.fit_expgrad(Xa, ya, za, cfg, G=G, difference_bound=value,
                                   base=spec.kwargs.get("base", "mlp"))
        return pol.policy_pmf(Xv, zv), pol.policy_pmf(Xt, zt), False, info, "val"
    elif spec.name.startswith("FairProjection"):
        pol, info = PP.fit_fairprojection(base, Xvf, yvf, zvf, K, G, slack=value, seed=cfg.seed)
    else:
        raise ValueError(spec.name)
    info["fit_on"] = "val_fit"
    return pol.policy_pmf(Xvs, zvs), pol.policy_pmf(Xt, zt), False, info, "val_sel"


def _rows_for_run(ds, spec, value, fold, Pv, Pt, yv, zv, yt, zt, info, *, det_lams,
                  n_perm_val, n_perm_test, score_probe, probe_max_n, seed, from_soft):
    K, G = ds.K, ds.G
    Pv, Pt = M.as_pmf(Pv, K), M.as_pmf(Pt, K)
    # deterministic policies: binary soft scores get one threshold per lam in det_lams, each
    # chosen on validation to maximize acc - lam * EO gap (lam = 0: accuracy only); the pair
    # (grid value, lam) is then one operating point for validation selection.
    dets = []
    if K == 2 and from_soft:
        for lam in det_lams:
            thr = choose_threshold(Pv[:, 1], yv, zv, "acc" if lam == 0 else "fair", lam)
            dets.append((float(lam), thr, M.harden_threshold(Pv[:, 1], thr), M.harden_threshold(Pt[:, 1], thr)))
    else:  # multiclass argmax, or argmax of a post-processor's randomized policy
        dets.append((np.nan, np.nan, M.harden_argmax(Pv), M.harden_argmax(Pt)))
    base = {"dataset": ds.name, "method": spec.name, "kind": spec.kind, "param": spec.param,
            "value": (np.nan if value is None else float(value)), "fold": fold, "protocol": PROTOCOL,
            **{f"info_{k}": v for k, v in info.items() if isinstance(v, (int, float, bool, str))}}
    rows = []
    for si, (split, P, y, z, nperm) in enumerate((("val", Pv, yv, zv, n_perm_val),
                                                  ("test", Pt, yt, zt, n_perm_test))):
        r = dict(base, split=split, policy="randomized", det_lam=np.nan, threshold=np.nan, n=len(y))
        r.update(M.evaluate_policy(P, y, z, K, G, n_perm=nperm, seed=seed))
        if score_probe:   # binned-score CMI on both splits; the (costlier) Z-probe on test only
            r.update(score_level_separation(P, y, z, K, G, n_perm=min(nperm, 100), probe=(split == "test"),
                                            max_n=probe_max_n, seed=seed))
        rows.append(r)
        for lam, thr, Dv, Dt in dets:
            D = Dv if split == "val" else Dt
            r = dict(base, split=split, policy="deterministic", det_lam=lam, threshold=thr, n=len(y))
            r.update(M.evaluate_policy(D, y, z, K, G, n_perm=nperm, seed=seed))
            r["auroc"] = M.auroc(P, y, K)   # ranking quality of the underlying score
            rows.append(r)
    return rows


def run_experiment(ds: Dataset, methods: list, out_dir, cfg: MD.TrainConfig | None = None, *,
                   folds=None, val_frac: float = 0.2, det_lams=DET_LAMS,
                   n_perm_val: int = 50, n_perm_test: int = 200, score_probe: bool = True,
                   probe_max_n: int | None = 20000, save_preds: bool = False,
                   overwrite: bool = False, verbose: bool = True) -> pd.DataFrame:
    cfg = cfg or MD.TrainConfig()
    out = Path(out_dir); (out / "runs").mkdir(parents=True, exist_ok=True)
    if save_preds:
        (out / "preds").mkdir(exist_ok=True)
    # record configuration (tuning-details table)
    conf = {"dataset": ds.summary(), "train_config": cfg.to_dict(), "val_frac": val_frac,
            "det_lams": list(det_lams), "n_perm_val": n_perm_val, "protocol": PROTOCOL,
            "n_perm_test": n_perm_test,
            "methods": [{"name": s.name, "kind": s.kind, "param": s.param, "grid": s.grid,
                         "kwargs": {k: v for k, v in s.kwargs.items()}, "note": s.note,
                         "binary_only": s.binary_only} for s in methods]}
    with open(out / f"config_{slug(ds.name)}.json", "w") as fh:
        json.dump(conf, fh, indent=2, default=str)

    folds = range(len(ds.folds)) if folds is None else folds
    keys_used = set()
    for k in folds:
        f = ds.folds[k]
        tr, va = train_val_split(f.Xtr, f.ytr, f.ztr, ds.G, val_frac, cfg.seed)
        vf_rel, vs_rel = train_val_split(f.Xtr[va], f.ytr[va], f.ztr[va], ds.G, 0.5, cfg.seed + 1)
        vf, vs = va[vf_rel], va[vs_rel]
        parts = ((f.Xtr[tr], f.ytr[tr], f.ztr[tr]), (f.Xtr[va], f.ytr[va], f.ztr[va]),
                 (f.Xte, f.yte, f.zte), (f.Xtr[vf], f.ytr[vf], f.ztr[vf]),
                 (f.Xtr[vs], f.ytr[vs], f.ztr[vs]))
        cells = {"fold": k, **{f"train_{a}": b for a, b in cell_summary(f.ytr[tr], f.ztr[tr], ds.K, ds.G).items()},
                 **{f"val_{a}": b for a, b in cell_summary(f.ytr[va], f.ztr[va], ds.K, ds.G).items()},
                 **{f"test_{a}": b for a, b in cell_summary(f.yte, f.zte, ds.K, ds.G).items()}}
        with open(out / f"cells_{slug(ds.name)}_fold{k}.json", "w") as fh:
            json.dump(cells, fh, indent=2)
        base_cache = {}
        for spec in methods:
            if spec.binary_only and ds.K != 2:
                continue
            # the run key hashes everything that changes a result, so edited settings re-run
            h = hashlib.sha1(json.dumps({"cfg": cfg.to_dict(), "kw": spec.kwargs, "val": val_frac,
                                         "det": list(det_lams), "p": PROTOCOL, "n": len(f.ytr),
                                         "perm": [n_perm_val, n_perm_test], "probe": score_probe},
                                        sort_keys=True, default=str).encode()).hexdigest()[:8]
            for value in spec.grid:
                key = f"{slug(ds.name)}__{slug(spec.name)}__{spec.param}={value}__fold{k}__{h}"
                jpath = out / "runs" / f"{key}.json"
                keys_used.add(key)
                if jpath.exists() and not overwrite:
                    try:
                        ok = json.load(open(jpath))["status"] == "ok"
                    except Exception:
                        ok = False
                    if ok:          # failed or unreadable runs are retried
                        continue
                t0 = time.time()
                try:
                    Pv, Pt, from_soft, info, vpart = _fit_predict(spec, value, ds, parts, cfg, base_cache)
                    yv_, zv_ = (parts[4][1], parts[4][2]) if vpart == "val_sel" else (parts[1][1], parts[1][2])
                    info["val_part"] = vpart
                    rows = _rows_for_run(ds, spec, value, k, Pv, Pt, yv_, zv_,
                                         parts[2][1], parts[2][2], info, det_lams=det_lams,
                                         n_perm_val=n_perm_val,
                                         n_perm_test=n_perm_test, score_probe=score_probe,
                                         probe_max_n=probe_max_n, seed=cfg.seed, from_soft=from_soft)
                    status = "ok"
                except Exception as e:  # keep going; record the failure
                    rows, status = [], f"error: {type(e).__name__}: {e}"
                    Pv = Pt = None
                with open(jpath, "w") as fh:
                    json.dump({"status": status, "rows": rows}, fh, default=float)
                if save_preds and Pv is not None:
                    np.savez_compressed(out / "preds" / f"{key}.npz", Pv=np.float32(Pv), Pt=np.float32(Pt),
                                        yv=yv_, zv=zv_, yt=parts[2][1], zt=parts[2][2])
                if verbose:
                    print(f"[{ds.name} f{k}] {spec.name} {spec.param}={value}: {status} "
                          f"({time.time() - t0:.1f}s)", flush=True)
    return collect_results(out, ds.name, keys=keys_used)


def collect_results(out_dir, dataset: str | None = None, keys=None) -> pd.DataFrame:
    """
    Gather cached runs.  `keys` (set by run_experiment) restricts to the runs of the current
    configuration; otherwise every run of the current PROTOCOL is read.  Adds the reference
    columns used for degeneracy checks (selection.add_reference_columns).
    """
    from .selection import add_reference_columns
    rows, errors = [], []
    for p in sorted(Path(out_dir, "runs").glob("*.json")):
        if dataset is not None and not p.name.startswith(slug(dataset) + "__"):
            continue
        if keys is not None and p.stem not in keys:
            continue
        d = json.load(open(p))
        if d["status"] != "ok":
            errors.append((p.name, d["status"]))
            continue
        rows.extend(r for r in d["rows"] if r.get("protocol") == PROTOCOL)
    df = pd.DataFrame(rows)
    if errors:
        print(f"{len(errors)} failed runs, e.g. {errors[0]}")
    if len(df):
        df = add_reference_columns(df)
        df.to_csv(Path(out_dir, f"results_{slug(dataset) if dataset else 'all'}.csv"), index=False)
    return df


def collect_cells(out_dir, dataset: str) -> pd.DataFrame:
    rows = [json.load(open(p)) for p in sorted(Path(out_dir).glob(f"cells_{slug(dataset)}_fold*.json"))]
    return pd.DataFrame(rows)
