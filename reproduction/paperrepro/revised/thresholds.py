"""Fast, numerically equivalent threshold selection for the revised binary runner.

The original source remains untouched. This fast path implements its active
best_threshold_fair definition (eo_gap, power=1) using integer exceedance counts
instead of rescanning all observations for each of 256 thresholds. Quantiles,
score ties, absent cells, nonfinite scores, and first-maximum selection retain the
original behavior. No test-fold information enters this function.
"""
from __future__ import annotations

import numpy as np


def _counts_ge(scores, thresholds):
    """Counts for numpy's score >= threshold, including NaN and infinite values."""
    # NaN scores compare false for every threshold, but +/-inf remain legitimate.
    ordered = np.sort(scores[~np.isnan(scores)])
    counts = len(ordered) - np.searchsorted(ordered, thresholds, side="left")
    return np.where(np.isnan(thresholds), 0, counts)


def best_threshold_fair(y_val, z_val, s_val, lam, fairness="eo_gap", power=1, grid=256):
    """Original acc - lam*EO-gap rule, computed from sorted validation scores.

    Supported fast path: fairness='eo_gap', power=1, any original quantile grid.
    Other metrics/powers should call the original implementation explicitly.
    Predictions use >= threshold (distinct from PMF-argmax derandomization).
    """
    if fairness != "eo_gap" or power != 1:
        raise ValueError("The equivalent fast path supports only eo_gap with power=1")
    yv = np.asarray(y_val).ravel().astype(int)
    zv = np.asarray(z_val).ravel().astype(int)
    sv = np.asarray(s_val).ravel().astype(float)
    thresholds = np.quantile(sv, np.linspace(.01, .99, grid))
    if not len(thresholds):
        return .5

    zero, one = yv == 0, yv == 1
    accuracy = (_counts_ge(sv[one], thresholds) + zero.sum() -
                _counts_ge(sv[zero], thresholds)) / len(yv)
    gaps = []
    groups = np.unique(zv)
    for label in (1, 0):
        rates = []
        for group in groups:
            cell = (zv == group) & (yv == label)
            count = int(cell.sum())
            if count:
                rates.append(_counts_ge(sv[cell], thresholds) / count)
        gaps.append(np.ptp(np.stack(rates), axis=0) if len(rates) >= 2 else np.zeros(len(thresholds)))
    penalty = np.maximum(gaps[0], gaps[1])
    # Python scalar inf*0 yields NaN silently in the original loop.
    with np.errstate(invalid="ignore"):
        objectives = accuracy - float(lam) * penalty
    eligible = objectives > -np.inf  # NaN and -inf never improve the original initializer.
    if not eligible.any():
        return .5
    index = int(np.argmax(np.where(eligible, objectives, -np.inf)))
    return float(thresholds[index])
