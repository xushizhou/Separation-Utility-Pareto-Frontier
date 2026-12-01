"""
Evaluation metrics for separation (equalized odds) experiments.

Everything here is numpy-only and works for any number of classes K and groups G.
Conventions
-----------
P : (n, K) array of predicted class probabilities (rows sum to 1).
    * randomized policy  -> P is the softmax posterior; Yhat ~ Categorical(P_i)
    * deterministic policy -> P is one-hot (argmax or threshold)
y : (n,) int labels in {0..K-1};  z : (n,) int groups in {0..G-1}

Soft-count estimators average P within (y, z) cells.  They estimate I(Yhat; Z | Y)
for the *sampled* label Yhat ~ Cat(P(X, Z)), which is zero iff the class-conditional
mean posterior E[P | Y=y, Z=z] does not depend on z (mean balance).  Score-level
separation (P itself independent of Z given Y) is measured separately in
`diagnostics.score_level_separation`.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


# ----------------------------------------------------------------------------
# basic helpers
# ----------------------------------------------------------------------------
def as_pmf(P, K: int | None = None) -> np.ndarray:
    """Accept (n,) positive-class scores or (n,K) pmfs; return a clean (n,K) pmf."""
    P = np.asarray(P, dtype=np.float64)
    if P.ndim == 1:
        P = np.c_[1.0 - P, P]
    if K is not None and P.shape[1] != K:
        raise ValueError(f"expected {K} columns, got {P.shape[1]}")
    P = np.clip(P, 0.0, None)
    s = P.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return P / s


def onehot(idx, K: int) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.int64).ravel()
    out = np.zeros((idx.size, K), dtype=np.float64)
    out[np.arange(idx.size), idx] = 1.0
    return out


def harden_argmax(P) -> np.ndarray:
    P = np.asarray(P)
    return onehot(P.argmax(1), P.shape[1])


def harden_threshold(p1, thr: float) -> np.ndarray:
    """Binary deterministic decision 1{p1 >= thr} as a one-hot pmf."""
    yhat = (np.asarray(p1).ravel() >= thr).astype(np.int64)
    return onehot(yhat, 2)


def soft_joint(P, y, z, K: int, G: int) -> np.ndarray:
    """J[y, z, u] = (1/n) sum_i P_i[u] 1{y_i=y, z_i=z}."""
    P = np.asarray(P, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).ravel()
    z = np.asarray(z, dtype=np.int64).ravel()
    n, KU = P.shape
    cell = y * G + z
    J = np.zeros((K * G, KU))
    np.add.at(J, cell, P)
    return (J / max(n, 1)).reshape(K, G, KU)


def _mi_2d(Pxy: np.ndarray) -> float:
    Pxy = np.asarray(Pxy, dtype=np.float64)
    px = Pxy.sum(1, keepdims=True)
    py = Pxy.sum(0, keepdims=True)
    m = Pxy > 0
    return float((Pxy[m] * np.log(Pxy[m] / (px @ py)[m])).sum())


def mi_from_joint(J: np.ndarray) -> float:
    """I(U; Y) from J[y, z, u]."""
    return _mi_2d(J.sum(1))  # (y, u)


def cmi_from_joint(J: np.ndarray) -> float:
    """I(U; Z | Y) from J[y, z, u] (plug-in)."""
    tot = 0.0
    for y in range(J.shape[0]):
        Jy = J[y]  # (z, u), total mass p(y)
        py = Jy.sum()
        if py <= 0:
            continue
        tot += py * _mi_2d(Jy / py)  # p(y) * I(U; Z | Y=y)
    return float(tot)


def mi_yhat_y(P, y, K: int) -> float:
    z0 = np.zeros(len(np.asarray(y)), dtype=np.int64)
    return mi_from_joint(soft_joint(P, y, z0, K, 1))


def cmi_yhat_z_given_y(P, y, z, K: int, G: int) -> float:
    return cmi_from_joint(soft_joint(P, y, z, K, G))


# ----------------------------------------------------------------------------
# Signed soft-count delta-method bias (fixed predictor, fixed interior support)
# ----------------------------------------------------------------------------
def soft_cmi_bias_estimate(P, y, z, K: int, G: int) -> float:
    """
    Leading-order bias of the soft plug-in CMI (full-support asymptotics):
        (1/2n) [ sum_{y,z} s_yz - sum_y s_y - sum_y (G_y - 1) ],
        s_yz = sum_u E[p_u^2 | y,z] / E[p_u | y,z]
    computed over *occupied* cells (G_y = #groups observed in class y).
    This covariance-dependent term is SIGNED and can be negative. For one-hot P
    it reduces to the hard-count Miller-Madow term. It is an asymptotic expansion
    for an independently evaluated fixed predictor on fixed positive support, not
    a distribution-free correction or a certificate for sparse/boundary cells.
    A within-Y permutation requires score exchangeability, a stronger null than
    equality of conditional mean scores, and does not repair sparse-cell validity.
    """
    P = np.asarray(P, dtype=np.float64)
    y = np.asarray(y).ravel()
    z = np.asarray(z).ravel()
    n = len(y)
    tot = 0.0
    for yy in range(K):
        my = y == yy
        if my.sum() == 0:
            continue
        q = P[my].mean(0)
        nz = q > 0
        s_y = float(((P[my] ** 2).mean(0)[nz] / q[nz]).sum())
        s_sum, occ = 0.0, 0
        for zz in range(G):
            m = my & (z == zz)
            if m.sum() == 0:
                continue
            occ += 1
            qz = P[m].mean(0)
            nzz = qz > 0
            s_sum += float(((P[m] ** 2).mean(0)[nzz] / qz[nzz]).sum())
        tot += s_sum - s_y - (occ - 1)
    return tot / (2.0 * max(n, 1))


def soft_cmi_bias_diagnostics(P, y, z, K: int, G: int, min_cell: int = 30) -> dict:
    """Raw estimate, signed leading bias and untruncated correction.

    `cmi_bias_valid` only checks empirical support/count screens. Fixed-predictor
    independence and fixed-support asymptotics remain assumptions, not certified
    by this flag. Absent declared cells conservatively fail the screen.
    """
    P = as_pmf(P)
    y, z = np.asarray(y, int).ravel(), np.asarray(z, int).ravel()
    raw = cmi_yhat_z_given_y(P, y, z, K, G)
    bias = soft_cmi_bias_estimate(P, y, z, K, G)
    counts = cell_counts(y, z, K, G)
    positive = True
    for yy in range(K):
        for zz in range(G):
            mask = (y == yy) & (z == zz)
            if not mask.any() or np.any(P[mask].mean(0) <= 1e-8):
                positive = False
    return {"cmi_raw": raw, "cmi_soft_bias_signed": bias,
            "cmi_bias_corrected_signed": raw - bias,
            "cmi_bias_valid": bool(len(y) and counts.min() >= min_cell and positive),
            "cmi_bias_min_cell": int(counts.min()),
            "cmi_bias_validity": "empirical interior/count screen only; independent fixed predictor assumed"}


# ----------------------------------------------------------------------------
# permutation diagnostic: requires score-vector exchangeability within Y
# ----------------------------------------------------------------------------
def _within_strata_permutation(z, y, rng):
    zp = z.copy()
    for yy in np.unique(y):
        idx = np.flatnonzero(y == yy)
        zp[idx] = z[rng.permutation(idx)]
    return zp


def cmi_permutation_null(P, y, z, K: int, G: int, n_perm: int = 200, seed: int = 0):
    """
    Permutation reference under SCORE VECTOR P independent of Z given Y.
    This is stronger than sampled-label separation (equal conditional means).
    Heteroscedastic scores can satisfy sampled-label separation without the
    exchangeability needed here. This reference is not a universal CMI bias
    correction or a confidence bound for the sampled-label CMI.
    Returns dict(obs, null_mean, null_q95, p_value, calibrated) where
    `calibrated` is a legacy alias for max(obs - null_mean, 0), a diagnostic only.
    """
    P = np.asarray(P, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).ravel()
    z = np.asarray(z, dtype=np.int64).ravel()
    rng = np.random.default_rng(seed)
    obs = cmi_yhat_z_given_y(P, y, z, K, G)
    null = np.empty(n_perm)
    for r in range(n_perm):
        null[r] = cmi_yhat_z_given_y(P, y, _within_strata_permutation(z, y, rng), K, G)
    return {
        "obs": obs,
        "null_mean": float(null.mean()),
        "null_q95": float(np.quantile(null, 0.95)),
        "p_value": float((1 + (null >= obs).sum()) / (n_perm + 1)),
        "calibrated": float(max(obs - null.mean(), 0.0)),
    }


# ----------------------------------------------------------------------------
# operational metrics
# ----------------------------------------------------------------------------
def expected_accuracy(P, y) -> float:
    P = np.asarray(P)
    y = np.asarray(y, dtype=np.int64).ravel()
    return float(P[np.arange(len(y)), y].mean())


def auroc(P, y, K: int) -> float:
    """Binary: AUROC of P[:,1]. Multiclass: macro one-vs-rest over classes present."""
    from sklearn.metrics import roc_auc_score
    P = np.asarray(P)
    y = np.asarray(y, dtype=np.int64).ravel()
    try:
        if K == 2:
            return float(roc_auc_score(y, P[:, 1]))
        vals = []
        for c in range(K):
            t = (y == c).astype(int)
            if 0 < t.sum() < len(t):
                vals.append(roc_auc_score(t, P[:, c]))
        return float(np.mean(vals)) if vals else np.nan
    except Exception:
        return np.nan


def eo_gaps(P, y, z, K: int, G: int, min_cell: int = 1) -> dict:
    """
    Equalized-odds gaps of the (randomized or deterministic) policy given by P.
    Per class y and group z: q_yz = E[P | Y=y, Z=z] (the conditional law of Yhat).
      eo_tv_max  : max_y max_{z,z'} TV(q_yz, q_yz')            (any K)
      eo_tv_mean : sum_y p(y) max_{z,z'} TV(q_yz, q_yz')        (any K)
    Binary only (K == 2), with TPR/FPR of the positive decision:
      eo_gap_max : max(dTPR, dFPR)    -- definition used in the original notebooks
      eo_gap_avg : (dFPR + dFNR) / 2  -- definition stated in the paper (Table 3)
    Cells with fewer than `min_cell` samples are skipped.
    """
    P = np.asarray(P, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).ravel()
    z = np.asarray(z, dtype=np.int64).ravel()
    n = len(y)
    tv_per_y, py = [], []
    rate = {}
    for yy in range(K):
        qs = []
        for zz in range(G):
            m = (y == yy) & (z == zz)
            if m.sum() >= min_cell and m.sum() > 0:
                q = P[m].mean(0)
                qs.append(q)
                rate[(yy, zz)] = q
        if len(qs) >= 2:
            Q = np.stack(qs)
            tv = 0.5 * np.abs(Q[:, None, :] - Q[None, :, :]).sum(-1).max()
        else:
            tv = 0.0
        tv_per_y.append(tv)
        py.append((y == yy).mean())
    out = {
        "eo_tv_max": float(np.max(tv_per_y)) if tv_per_y else np.nan,
        "eo_tv_mean": float(np.dot(py, tv_per_y)) if tv_per_y else np.nan,
    }
    if K == 2:
        tpr = [rate[(1, g)][1] for g in range(G) if (1, g) in rate]
        fpr = [rate[(0, g)][1] for g in range(G) if (0, g) in rate]
        dt = (max(tpr) - min(tpr)) if len(tpr) >= 2 else 0.0
        df = (max(fpr) - min(fpr)) if len(fpr) >= 2 else 0.0
        out["eo_gap_max"] = float(max(dt, df))
        out["eo_gap_avg"] = float(0.5 * (dt + df))  # dFNR == dTPR
    return out


def cell_counts(y, z, K: int, G: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64).ravel()
    z = np.asarray(z, dtype=np.int64).ravel()
    C = np.zeros((K, G), dtype=np.int64)
    np.add.at(C, (y, z), 1)
    return C


def is_degenerate(P, y, K: int, auc_floor: float = 0.52, std_floor: float = 1e-3) -> bool:
    """Flag (near-)constant predictors: chance-level AUROC or almost no variation."""
    P = np.asarray(P)
    a = auroc(P, y, K)
    flat = float(P.std(0).max()) < std_floor
    return bool(flat or (not np.isnan(a) and a < auc_floor))


def evaluate_policy(P, y, z, K: int, G: int, *, n_perm: int = 0, seed: int = 0,
                    prefix: str = "") -> dict:
    """All scalar metrics for one policy on one split."""
    P = as_pmf(P, K)
    out = {
        "acc": expected_accuracy(P, y),
        "auroc": auroc(P, y, K),
        "mi": mi_yhat_y(P, y, K),
        "cmi": cmi_yhat_z_given_y(P, y, z, K, G),
        "cmi_mm_bias": soft_cmi_bias_estimate(P, y, z, K, G),
        "degenerate": is_degenerate(P, y, K),
    }
    out.update(soft_cmi_bias_diagnostics(P, y, z, K, G))
    out.update(eo_gaps(P, y, z, K, G))
    if K > 2:  # multiclass: also restrict to (y, z) cells with >= 5 samples (less noisy)
        out.update({f"{k}_c5": v for k, v in eo_gaps(P, y, z, K, G, min_cell=5).items()})
    if n_perm > 0:
        nl = cmi_permutation_null(P, y, z, K, G, n_perm=n_perm, seed=seed)
        out.update({
            "cmi_null_mean": nl["null_mean"],
            "cmi_null_q95": nl["null_q95"],
            "cmi_pvalue": nl["p_value"],
            "cmi_calibrated": nl["calibrated"],
        })
    return {f"{prefix}{k}": v for k, v in out.items()}
