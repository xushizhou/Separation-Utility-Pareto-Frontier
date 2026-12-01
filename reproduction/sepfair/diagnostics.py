"""
Diagnostics requested by the reviews.

* score_level_separation : does the full probability vector P depend on Z given Y?
    (a) binned-score CMI  I(bin(P); Z | Y) with a within-Y permutation null
    (b) a held-out Z-probe on (P, Y) versus Y alone (cross-entropy gain, in nats)
  Soft-count CMI only checks E[P | Y, Z]; these check the whole distribution of P
  (meta-review item 3).
* conditional_dependence_probe : estimates I(X; Z | Y) from below with the same
  probe on (X, Y), to check the assumption of Theorem 2.8 (meta-review item 1).
* cell_table : label-group sample counts (meta-review item 5, ACS).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import (cmi_permutation_null, cmi_yhat_z_given_y, onehot, cell_counts)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _subsample(n, max_n, seed):
    if max_n is None or n <= max_n:
        return np.arange(n)
    return np.random.default_rng(seed).choice(n, size=max_n, replace=False)


def score_symbols(P, K: int, n_bins: int = 10) -> tuple[np.ndarray, int]:
    """
    Discretize the probability vector into a finite alphabet.
      K == 2 : quantile bins of P[:,1]                       -> n_bins symbols
      K  > 2 : (argmax class) x (tertile of max probability) -> 3K symbols
    Bin edges are quantiles of the evaluated sample itself.
    """
    P = np.asarray(P, dtype=np.float64)
    if K == 2:
        s = P[:, 1]
        edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)[1:-1]))
        sym = np.searchsorted(edges, s, side="right")
        return sym.astype(np.int64), len(edges) + 1
    top = P.argmax(1)
    conf = P.max(1)
    edges = np.unique(np.quantile(conf, [1 / 3, 2 / 3]))
    cb = np.searchsorted(edges, conf, side="right")
    nb = len(edges) + 1
    return (top * nb + cb).astype(np.int64), K * nb


def _probe_ce_gain(F, y, z, K: int, G: int, *, n_splits: int = 3, seed: int = 0,
                   max_iter: int = 150, shrink: float = 0.1):
    """
    Cross-fitted log-loss of a gradient-boosting probe predicting Z from (F, onehot(Y)),
    compared with the empirical P(Z | Y) fitted on the same training folds.
    Returns (ce_y_only, ce_probe, gain = ce_y_only - ce_probe, probe_auc) in nats.
    gain estimates a lower bound on I(F; Z | Y); it can be slightly negative from noise.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y, dtype=np.int64).ravel()
    z = np.asarray(z, dtype=np.int64).ravel()
    feats = np.c_[np.asarray(F, dtype=np.float32), onehot(y, K).astype(np.float32)]
    strat = y * G + z
    _, cnt = np.unique(strat, return_counts=True)
    if cnt.min() < n_splits:
        strat = z
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    ll_y, ll_p = np.zeros(len(z)), np.zeros(len(z))
    pz_probe = np.zeros((len(z), G))
    for tr, te in skf.split(feats, strat):
        # Y-only reference with add-one smoothing
        C = cell_counts(y[tr], z[tr], K, G).astype(float) + 1.0
        pzy = C / C.sum(1, keepdims=True)
        ll_y[te] = -np.log(pzy[y[te], z[te]])
        _, zc = np.unique(z[tr], return_counts=True)
        es = bool(zc.min() >= 20)
        clf = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=50, l2_regularization=1.0,
                                             early_stopping=es, n_iter_no_change=10,
                                             random_state=seed)
        if not es:
            clf.set_params(max_iter=50)
        clf.fit(feats[tr], z[tr])
        proba = np.full((len(te), G), 1e-6)
        proba[:, clf.classes_] = clf.predict_proba(feats[te])
        proba /= proba.sum(1, keepdims=True)
        # shrink toward the Y-only reference (guards against over-confident probes)
        proba = (1 - shrink) * proba + shrink * pzy[y[te]]
        pz_probe[te] = proba
        ll_p[te] = -np.log(np.clip(proba[np.arange(len(te)), z[te]], 1e-12, 1))
    try:
        if G == 2:
            auc = roc_auc_score(z, pz_probe[:, 1])
        else:  # macro one-vs-rest over groups present
            aucs = [roc_auc_score((z == g).astype(int), pz_probe[:, g])
                    for g in range(G) if 0 < (z == g).sum() < len(z)]
            auc = float(np.mean(aucs)) if aucs else np.nan
    except Exception:
        auc = np.nan
    return float(ll_y.mean()), float(ll_p.mean()), float(ll_y.mean() - ll_p.mean()), float(auc)


# ----------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------
def score_level_separation(P, y, z, K: int, G: int, *, n_bins: int = 10,
                           n_perm: int = 100, probe: bool = True,
                           max_n: int | None = 20000, seed: int = 0) -> dict:
    """Score-level (full posterior) separation metrics for one prediction set."""
    P = np.asarray(P, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).ravel()
    z = np.asarray(z, dtype=np.int64).ravel()
    sym, S = score_symbols(P, K, n_bins)
    nl = cmi_permutation_null(onehot(sym, S), y, z, K, G, n_perm=n_perm, seed=seed)
    out = {
        "score_cmi": nl["obs"],
        "score_cmi_null_mean": nl["null_mean"],
        "score_cmi_null_q95": nl["null_q95"],
        "score_cmi_calibrated": nl["calibrated"],
        "score_cmi_pvalue": nl["p_value"],
    }
    if probe:
        idx = _subsample(len(y), max_n, seed)
        ce_y, ce_p, gain, auc = _probe_ce_gain(P[idx], y[idx], z[idx], K, G, seed=seed)
        out.update({"probe_ce_gain": gain, "probe_auc": auc})
    return out


def conditional_dependence_probe(X, y, z, K: int, G: int, *, max_n: int | None = 30000,
                                 n_null: int = 3, seed: int = 0) -> dict:
    """
    Lower-bound estimate of I(X; Z | Y) (nats) via a cross-fitted probe, plus a small
    within-Y permutation null for the same estimator.  Used for Theorem 2.8's
    assumption X independent of Z given Y.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64).ravel()
    z = np.asarray(z, dtype=np.int64).ravel()
    idx = _subsample(len(y), max_n, seed)
    X, y, z = X[idx], y[idx], z[idx]
    ce_y, ce_x, gain, auc = _probe_ce_gain(X, y, z, K, G, seed=seed)
    rng = np.random.default_rng(seed)
    null = []
    for r in range(n_null):
        zp = z.copy()
        for yy in np.unique(y):
            ii = np.flatnonzero(y == yy)
            zp[ii] = z[rng.permutation(ii)]
        null.append(_probe_ce_gain(X, y, zp, K, G, seed=seed + r + 1)[2])
    return {
        "I_XZ_given_Y_lower": gain,
        "probe_auc": auc,
        "ce_y_only": ce_y,
        "ce_probe": ce_x,
        "null_max": float(np.max(null)) if null else np.nan,
        "H_Z_given_Y": ce_y,  # entropy scale for reference (smoothed plug-in)
        "n_used": int(len(y)),
    }


def cell_table(y, z, K: int, G: int, class_names=None, group_names=None) -> pd.DataFrame:
    C = cell_counts(y, z, K, G)
    return pd.DataFrame(C,
                        index=class_names if class_names is not None else range(K),
                        columns=group_names if group_names is not None else range(G))


def cell_summary(y, z, K: int, G: int) -> dict:
    C = cell_counts(y, z, K, G)
    occ = C > 0
    return {
        "n": int(C.sum()),
        "cells_possible": int(K * G),
        "cells_occupied": int(occ.sum()),
        "cells_ge5": int((C >= 5).sum()),
        "min_occupied_count": int(C[occ].min()) if occ.any() else 0,
        "median_occupied_count": float(np.median(C[occ])) if occ.any() else 0.0,
        "samples_per_cell": float(C.sum() / (K * G)),
    }
