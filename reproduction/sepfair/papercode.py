"""
Adapters that run the PAPER'S OWN baseline implementations (verbatim, from paperrepro._orig_binary)
inside the shared protocol (same folds, validation selection, metrics).  Only the trade-off grid is
changed where the original produced overflowing multipliers (alpha/(1-alpha) applied to alpha >= 1);
the multiplier mu is passed directly instead, which is the same map without the overflow.
Binary datasets only (the paper's binary notebook).
"""
from __future__ import annotations

import time

import numpy as np


def _B():
    from paperrepro import _orig_binary as B
    return B


class _PaperPredictor:
    def __init__(self, wrap):
        self.w = wrap

    def predict_proba(self, X, z):
        return np.asarray(self.w.predict_proba(np.asarray(X), np.asarray(z).reshape(-1, 1)), dtype=np.float64)


def _run(fn_name, X, y, z, **kw):
    B = _B()
    t0 = time.time()
    w = getattr(B, fn_name)(np.asarray(X, dtype=np.float32), np.asarray(y).reshape(-1, 1),
                            np.asarray(z).reshape(-1, 1), seed=42, **kw)
    return _PaperPredictor(w), {"runtime_sec": time.time() - t0, "code": f"paper notebook: {fn_name}"}


def paper_cmi(X, y, z, K, G, cfg, *, alpha=0.5, **_):
    return _run("train_cmi", X, y, z, lam=float(alpha), use_sensitive=True)


def paper_adversarial(X, y, z, K, G, cfg, *, mu=1.0, **_):
    return _run("train_adversarial_alt", X, y, z, lam=float(mu), use_sensitive_input=True)


def paper_frtrain(X, y, z, K, G, cfg, *, mu=1.0, **_):
    return _run("train_fr", X, y, z, lam=float(mu), use_sensitive_input=True)


def paper_fairdro(X, y, z, K, G, cfg, *, alpha=0.5, **_):
    return _run("train_fairdro", X, y, z, lam=float(alpha), use_sensitive_input=True)


def paper_infofair(X, y, z, K, G, cfg, *, alpha=0.5, **_):
    return _run("train_infofair", X, y, z, lam=float(alpha), use_sensitive=True)


def paper_fairdummy(X, y, z, K, G, cfg, *, mu=1.0, **_):
    return _run("train_fairdummy", X, y, z, lam=float(mu), use_sensitive_input=True)


class _ThresholdPolicy:
    def __init__(self, w):
        self.w = w

    def policy_pmf(self, X, z):
        return np.asarray(self.w.policy_pmf(np.asarray(X), np.asarray(z).ravel()), dtype=np.float64)


def paper_threshold(X, y, z, K, G, cfg, **_):
    """The paper's train_threshold (logistic base on X, Fairlearn ThresholdOptimizer on a 25% hold-out)."""
    B = _B()
    t0 = time.time()
    w = B.train_threshold(np.asarray(X, dtype=np.float64), np.asarray(y).reshape(-1, 1), np.asarray(z).ravel(), seed=42)
    return _ThresholdPolicy(w), {"runtime_sec": time.time() - t0, "code": "paper notebook: train_threshold (never run in the paper)"}
