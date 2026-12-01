"""
Row builders for the revised runners.

With corrections disabled, preserve the original metric functions for regression checks.
With C5 enabled, normalize the policy probabilities and use the exact soft-joint CMI
with 0 log 0 = 0; preserve the former epsilon-smoothed CMI as cmi_original_smoothed.
Signed covariance-bias diagnostics do not replace the raw primary constraint.
C1 adds validation rows and A9 adds score-level dependence diagnostics.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json

import numpy as np

from . import config as C

EPS = 1e-12


# ----------------------------------------------------------------------------------------------
# exact zero-support plug-in CMI and its score-exchangeability permutation reference
# ----------------------------------------------------------------------------------------------
def fast_cmi(pmf, y, z, K: int, G: int) -> float:
    from sepfair.metrics import as_pmf
    pmf = as_pmf(pmf)
    y = np.asarray(y, dtype=np.int64).ravel()
    z = np.asarray(z, dtype=np.int64).ravel()
    n, U = pmf.shape
    cell = y * G + z
    S = np.empty((K * G, U))
    for u in range(U):
        S[:, u] = np.bincount(cell, weights=pmf[:, u], minlength=K * G)
    S = S.reshape(K, G, U)
    n_yz = np.bincount(cell, minlength=K * G).reshape(K, G).astype(np.float64)
    n_y = n_yz.sum(1)
    tot = 0.0
    for k in range(K):
        if n_y[k] < 2:
            continue
        occ = n_yz[k] > 0
        J = S[k][occ] / n_y[k]                     # p(z, u | y) on occupied groups
        pz = n_yz[k][occ] / n_y[k]
        pu = J.sum(0)
        occupied = J > 0
        denom = pz[:, None] * pu[None, :]
        # Exact plug-in convention 0 log 0 = 0; no additive pseudo-counts.
        tot += n_y[k] / n * float((J[occupied] * np.log(J[occupied] / denom[occupied])).sum())
    return float(tot)


def fast_eo_tv(pmf, y, z, K: int, G: int) -> float:
    """max_y max_{z,z'} TV(E[pmf | y, z], E[pmf | y, z']) -- equals the original eo_gap of both pipelines
    (binary: max(|TPR gap|, |FPR gap|) of the soft or hard prediction; ACS: soft EO-TV)."""
    pmf = np.asarray(pmf, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).ravel()
    z = np.asarray(z, dtype=np.int64).ravel()
    U = pmf.shape[1]
    cell = y * G + z
    S = np.empty((K * G, U))
    for u in range(U):
        S[:, u] = np.bincount(cell, weights=pmf[:, u], minlength=K * G)
    n_yz = np.bincount(cell, minlength=K * G).astype(np.float64)
    occ = n_yz > 0
    M = np.where(occ[:, None], S / np.maximum(n_yz, 1)[:, None], np.nan).reshape(K, G, U)
    best = 0.0
    for k in range(K):
        m = M[k][occ.reshape(K, G)[k]]
        if len(m) >= 2:
            best = max(best, 0.5 * float(np.abs(m[:, None, :] - m[None, :, :]).sum(-1).max()))
    return best


def null_stats(pmf, y, z, K: int, G: int, n_perm: int, seed: int = 0) -> dict:
    """Mean and 95% quantile of the plug-in CMI and of the EO gap with Z permuted within each Y stratum
    (a reference requiring SCORE VECTOR exchangeability within Y; sampled-label
    separation alone does not imply this stronger assumption). These are descriptive
    diagnostics, not distribution-free bias corrections or confidence bounds."""
    if n_perm <= 0:
        return {"cmi_mean": np.nan, "cmi_q95": np.nan, "eo_mean": np.nan, "eo_q95": np.nan}
    y = np.asarray(y, dtype=np.int64).ravel()
    z = np.asarray(z, dtype=np.int64).ravel()
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(y == k) for k in range(K)]
    zp = z.copy()
    c, e = np.empty(n_perm), np.empty(n_perm)
    for r in range(n_perm):
        for idx in strata:
            if len(idx) > 1:
                zp[idx] = z[idx[rng.permutation(len(idx))]]
        c[r] = fast_cmi(pmf, y, zp, K, G)
        e[r] = fast_eo_tv(pmf, y, zp, K, G)
    return {"cmi_mean": float(c.mean()), "cmi_q95": float(np.quantile(c, 0.95)),
            "eo_mean": float(e.mean()), "eo_q95": float(np.quantile(e, 0.95))}


def perm_null(pmf, y, z, K: int, G: int, n_perm: int, seed: int = 0):
    """Mean and 95% quantile of the plug-in CMI with Z permuted within each Y stratum."""
    s = null_stats(pmf, y, z, K, G, n_perm, seed)
    return s["cmi_mean"], s["cmi_q95"]


def soft_mm_bias(pmf, y, z, K: int, G: int) -> float:
    from sepfair.metrics import soft_cmi_bias_estimate
    return float(soft_cmi_bias_estimate(pmf, y, z, K, G))


# ----------------------------------------------------------------------------------------------
# evaluation context of one fold
# ----------------------------------------------------------------------------------------------
@dataclass
class FoldCtx:
    dataset: str
    fold: int
    K: int
    G: int
    Xtr: np.ndarray
    Ytr: np.ndarray
    Ztr: np.ndarray
    Xte: np.ndarray
    Yte: np.ndarray
    Zte: np.ndarray
    Xva: np.ndarray | None = None
    Yva: np.ndarray | None = None
    Zva: np.ndarray | None = None
    corrections: tuple = C.ALL_CORRECTIONS
    additions: tuple = C.ALL_ADDITIONS
    n_perm: int = C.N_PERM
    probe_max_n: int = 20000
    probe: bool = True
    extra: dict = field(default_factory=dict)

    def has(self, key: str) -> bool:
        return key in self.corrections or key in self.additions

    @property
    def splits(self):
        return ["test", "val"] if ("C1" in self.corrections and self.Xva is not None) else ["test"]

    def data(self, split):
        return (self.Xte, self.Yte, self.Zte) if split == "test" else (self.Xva, self.Yva, self.Zva)


def _base(ctx: FoldCtx, method, lam, policy, split, lam_train, runtime, block, note=""):
    return {"dataset": ctx.dataset, "method": method, "lambda": lam, "fold": ctx.fold, "policy": policy,
            "split": split, "lambda_train": lam_train, "label": C.label(method), "family": C.family(method),
            "variant": C.VARIANT.get(method, "baseline"), "z_input": C.Z_INPUT.get(method, True),
            "runtime_sec": runtime, "block": block, "note": note}


def _extras(ctx: FoldCtx, row: dict, pmf, y, z, *, score_pmf=None):
    """C5 columns for every row; A9 columns for randomized test rows."""
    if ctx.extra.get("predictions_dir"):
        out = Path(ctx.extra["predictions_dir"])
        out.mkdir(parents=True, exist_ok=True)
        identity = {k: str(row.get(k)) for k in ("dataset", "method", "lambda", "fold", "policy", "split")}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        np.savez_compressed(out / f"{key}.npz", pmf=np.asarray(pmf, dtype=np.float32),
                            y=np.asarray(y), z=np.asarray(z), metadata=json.dumps(identity),
                            **({"score_pmf": np.asarray(score_pmf, dtype=np.float32)} if score_pmf is not None else {}))
        row["prediction_archive"] = str(out / f"{key}.npz")
    if "C5" in ctx.corrections:
        from sepfair.metrics import as_pmf
        ok = np.all(np.isfinite(pmf))
        if ok:
            pmf = as_pmf(pmf)
        s = null_stats(pmf, y, z, ctx.K, ctx.G, ctx.n_perm, seed=1000 + ctx.fold) if ok else \
            {"cmi_mean": np.nan, "cmi_q95": np.nan, "eo_mean": np.nan, "eo_q95": np.nan}
        if ok:
            from sepfair.metrics import soft_cmi_bias_diagnostics
            row.update(soft_cmi_bias_diagnostics(pmf, y, z, ctx.K, ctx.G))
            row["cmi_original_smoothed"] = row["cmi_yhat_z_given_y"]
            row["cmi_yhat_z_given_y"] = row["cmi_raw"]
            row["cmi_estimator"] = "normalized soft joint; exact 0log0 convention; no pseudocount"
        row["permutation_null_assumption"] = "score vector independent of Z given Y; stronger than sampled-label separation"
        obs = row["cmi_yhat_z_given_y"]
        fin = ok and np.isfinite(obs)
        row.update({"n_eval": int(len(y)), "cmi_null_mean": s["cmi_mean"], "cmi_null_q95": s["cmi_q95"],
                    "cmi_calibrated": max(obs - s["cmi_mean"], 0.0) if fin else np.nan,
                    "cmi_resolved": bool(obs > s["cmi_q95"]) if fin else False,
                    "cmi_softmm_bias": soft_mm_bias(pmf, y, z, ctx.K, ctx.G) if ok else np.nan,
                    "eo_gap_null_mean": s["eo_mean"], "eo_gap_null_q95": s["eo_q95"]})
    if "A9" in ctx.additions and score_pmf is not None and ctx.probe:
        from sepfair.diagnostics import score_level_separation
        try:
            r = score_level_separation(np.asarray(score_pmf, float), y, z, ctx.K, ctx.G,
                                       n_perm=max(ctx.n_perm // 2, 10), probe=True,
                                       max_n=ctx.probe_max_n, seed=ctx.fold)
            row.update({"score_cmi": r["score_cmi"], "score_cmi_null_q95": r["score_cmi_null_q95"],
                        "score_cmi_calibrated": r["score_cmi_calibrated"], "probe_gain": r["probe_ce_gain"],
                        "probe_auc": r["probe_auc"]})
        except Exception as e:  # never lose a trained model because a diagnostic failed
            row.update({"score_cmi": np.nan, "probe_gain": np.nan, "note": f"{row.get('note', '')} probe:{e}"})
    return row


# ----------------------------------------------------------------------------------------------
# binary rows (original metric code from _orig_binary)
# ----------------------------------------------------------------------------------------------
def _bin_metrics(B, pmf, y, z, auc, deterministic: bool) -> dict:
    if deterministic:
        yhat = np.argmax(pmf, axis=1)
        gap, l2 = B.eo_metrics(y, yhat, z)
        eopp = B.eopp_gap(y, yhat, z)
    else:
        gap, l2 = B.eo_metrics_from_pmf(y, pmf, z)
        eopp = B.eopp_gap_from_pmf(y, pmf, z)
    return {"acc": B._acc_from_pmf(pmf, y), "auroc": auc, "eo_gap": gap, "eo_l2": l2, "eopp_gap": eopp,
            "mi_yhat_y": B.mutual_info_yhat_y_from_probs(pmf, y),
            "cmi_yhat_z_given_y": B.cmi_yhat_z_given_y_from_probs(pmf, z, y)}


def binary_score_rows(B, ctx: FoldCtx, method, lam, s_te, s_va, *, lam_det, lam_train=None,
                      runtime=np.nan, block="", note=""):
    """Score model: randomized = [1-s, s]; deterministic = lambda-aware threshold chosen on validation
    (original add_score_model / _add_rows_score_method)."""
    rows = []
    threshold_fn = B.best_threshold_fair
    if ctx.corrections:
        # Identical quantile grid, >= ties and first-max convention, vectorized.
        from .thresholds import best_threshold_fair
        threshold_fn = best_threshold_fair
    thr = threshold_fn(ctx.Yva, ctx.Zva, s_va, float(lam_det), fairness="eo_gap", power=1, grid=256)
    for split in ctx.splits:
        s = s_te if split == "test" else s_va
        _, y, z = ctx.data(split)
        auc = B._safe_auc(y, s)
        pr = B._ensure_two_col_probs(s)
        pdet = B._one_hot_from_scores(s, thr)
        r = _base(ctx, method, lam, "randomized", split, lam_train, runtime, block, note)
        r.update(_bin_metrics(B, pr, y, z, auc, False))
        rows.append(_extras(ctx, r, pr, y, z, score_pmf=pr if split == "test" else None))
        r = _base(ctx, method, lam, "deterministic", split, lam_train, runtime, block, note)
        r.update(_bin_metrics(B, pdet, y, z, auc, True))
        r["threshold"] = thr
        r["policy_variant"] = "validation-thresholded score"
        r["threshold_selected_on"] = "same-fold validation"
        rows.append(_extras(ctx, r, pdet, y, z))
    return rows


def binary_policy_rows(B, ctx: FoldCtx, method, lam, te: dict, va: dict | None, *, lam_train=None,
                       runtime=np.nan, block="", note="", deterministic=True):
    """Policy model (ExpGrad, ThresholdOptimizer, mixtures): te/va = {"rand": pmf, "det": pmf, "auc": float}."""
    rows = []
    for split in ctx.splits:
        d = te if split == "test" else va
        if d is None:
            continue
        _, y, z = ctx.data(split)
        r = _base(ctx, method, lam, "randomized", split, lam_train, runtime, block, note)
        r.update(_bin_metrics(B, d["rand"], y, z, d["auc"], False))
        rows.append(_extras(ctx, r, d["rand"], y, z, score_pmf=d.get("score", d["rand"]) if split == "test" else None))
        if deterministic and d.get("det") is not None:
            r = _base(ctx, method, lam, "deterministic", split, lam_train, runtime, block, note)
            r.update(_bin_metrics(B, d["det"], y, z, d["auc"], True))
            r["policy_variant"] = "deterministic derandomization of randomized policy"
            r["guarantee_transfer"] = "randomized EO guarantee does not transfer to this decision rule"
            if method == "ExpGrad":
                r["label"] = r["label"] + " (argmax derandomization)"
            rows.append(_extras(ctx, r, d["det"], y, z))
    return rows


# ----------------------------------------------------------------------------------------------
# ACS rows (original compute_metric_dict_from_pmf, soft = randomized, hard argmax = deterministic)
# ----------------------------------------------------------------------------------------------
def acs_rows(A, ctx: FoldCtx, method, lam, lam_train, pmf_te, pmf_va, *, runtime=np.nan, block="",
             anchor_note="", note=""):
    rows = []
    for split in ctx.splits:
        pmf = pmf_te if split == "test" else pmf_va
        if pmf is None:
            continue
        _, y, z = ctx.data(split)
        pmf = A._ensure_two_col_probs(pmf)
        hard = A.harden_pmf_argmax(pmf)
        for pol, P in (("randomized", pmf), ("deterministic", hard)):
            r = _base(ctx, method, lam, pol, split, lam_train, runtime, block, note)
            r["anchor_note"] = anchor_note
            r.update(A.compute_metric_dict_from_pmf(P, y, z, prefix=""))
            rows.append(_extras(ctx, r, P, y, z, score_pmf=P if (pol == "randomized" and split == "test") else None))
    return rows


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.sec = time.time() - self.t0
