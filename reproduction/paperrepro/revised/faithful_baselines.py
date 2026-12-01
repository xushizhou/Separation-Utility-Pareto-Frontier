"""Baselines rebuilt to follow the authors' released code as closely as the shared protocol allows.

The shared protocol fixes the backbone, the [Z|X] input, the data splits, 60 epochs, the minibatch size, Adam
with learning rate 1e-3 for the network, and the evaluator. Everything that is specific to a method follows the
authors' released code, with no tuning for this benchmark. Earlier reimplementations are kept unchanged
(methods_added.py, fixed_baselines.py, sepfair/postproc.py); these are new code with a new output root.

FERMI  (Lowy et al., TMLR 2022; released BinaryFERMI.ipynb, commit a0c1276)
  released code                                   earlier reimplementation (fixed_baselines.py)
  W initialized at zero                           W initialized at its closed-form optimum
  one optimizer for (theta, W); W's gradient      separate SGD optimizer for W (lr 0.1), one ascent step on the
    sign-flipped (simultaneous descent-ascent)      detached probabilities before every network step
  plain CE + lambda * regularizer                 (CE + lambda * ERMI) / ||dCE/dh|| and weight decay 1e-4
  The conditional (EO) ERMI of the FERMI paper replaces the released demographic-parity regularizer; its
  W-maximized value is the same chi-square information (sum_y P(y) chi2(P(U,Z|y) || P(U|y)P(Z|y))).
  Not adopted from the demo: plain SGD on a logistic model (the protocol uses Adam on the shared MLP) and the
  demo's ERM pre-training phase (FERMI's Algorithm 1 has none). lambda = 0 is plain cross-entropy training.
  The authors' neural-network code (Toxic_Comment.ipynb, checked against the clone in third_party_official/FERMI)
  uses exactly this scheme: W = zeros, one Adam over the model parameters and W, W's gradient multiplied by
  -lr_max/lr_min before the step (a sign flip under Adam), no pre-training. It sums the regularizer over the
  minibatch; the batch mean is used here, which rescales lambda only (the multiplier grid spans 1e-2 to 1e3).

FairProjection  (Alghamdi et al., NeurIPS 2022; released fair-projection/*/GroupFair.py, coreMP.py and run-mp.py,
                 commit 5f478ca; checked against the clone in third_party_official/Fair-Projection)
  released code ('meo', run-mp.py)                earlier reimplementation (sepfair/postproc.py, v2 refit)
  constraints only on output u = Y:               constraints on every output u (all y, g, u)
    P(U=y|Y=y,S=s) within (1 +/- alpha) of P(U=y|Y=y)
  base probabilities with fudge 1e-4              no fudge
  constraint matrix jittered by N(0, 1e-5)        no jitter
  coreMP.admm_tf: rho = 2, 500 iterations,        L-BFGS-B on a regularized dual (not the same fixed point:
    reg = n^(-1/2)                                  the ADMM step adds reg to rho in the v and mu updates)
  projection fitted on the base model's own       projection fitted on a disjoint 25% split
    training data (gf.project(X=X_train, s=s_train))
  observed group, protected attribute as a feature (use_protected = True): the same here.
  fit_fairprojection_meo_admm is the faithful version; fit_fairprojection_meo (L-BFGS-B) is kept for comparison.
  Data budget (tools/run_faithful_baselines.py): the base model is the fold's ERM-Deep ([Z|X]) network, trained on
  the whole inner-training part, and the projection is fitted on that same part, so FairProjection sees exactly
  the rows every in-processing method trains on; validation rows only select the tolerance.
  Remaining differences: the shared MLP base network (released: GBM, logistic regression, random forest), KL
  divergence only (released runs KL and cross-entropy), jitter on the structural entries of G only, and empty
  (y, s) cells left unconstrained (the released code divides by zero there).
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .methods_added import conditional_ermi_objective


# ----------------------------------------------------------------------------------------------
# FERMI, released-code recipe
# ----------------------------------------------------------------------------------------------
def train_fermi_released(M, X, y, z, *, lam: float, K: int, G: int, append, epochs: int = 60,
                         lr: float = 1e-3, batch_size: int = 256, seed: int = 42):
    if lam < 0 or not np.isfinite(lam):
        raise ValueError("FERMI requires a finite nonnegative multiplier")
    M.set_seed(seed)
    dev = M.device
    X_in = np.asarray(append(X, z))
    Xt = torch.tensor(X_in, dtype=torch.float32, device=dev)
    ynp, znp = np.asarray(y).ravel().astype(np.int64), np.asarray(z).ravel().astype(np.int64)
    yt, zt = torch.tensor(ynp, device=dev), torch.tensor(znp, device=dev)
    Cnt = np.zeros((K, G)); np.add.at(Cnt, (ynp, znp), 1.0)
    Py = torch.tensor(Cnt.sum(1) / Cnt.sum(), dtype=torch.float32, device=dev)          # fixed training marginals,
    Pz_y = Cnt / np.maximum(Cnt.sum(1, keepdims=True), 1)                                 # as P_s in the released code
    Dz = torch.tensor(np.where(Pz_y > 0, 1.0 / np.sqrt(np.maximum(Pz_y, 1e-12)), 0.0), dtype=torch.float32, device=dev)
    net = M.build_backbone(X_in.shape[1]).to(dev)
    W = torch.zeros(K, G, K, device=dev, requires_grad=True)                               # released: W = 0
    opt = torch.optim.Adam(list(net.parameters()) + [W], lr=lr)                            # one optimizer, both players
    ce = nn.CrossEntropyLoss()
    net.train()
    N = Xt.size(0)
    t0 = time.time()
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            logits, _ = net(Xt[idx])
            loss = ce(logits, yt[idx])
            if lam > 0:
                loss = loss + float(lam) * conditional_ermi_objective(F.softmax(logits, 1), yt[idx], zt[idx], W, Py, Dz)
            opt.zero_grad()
            loss.backward()
            if W.grad is not None:
                W.grad.neg_()                       # ascent for W: fermi.W.grad.data.mul_(-lr_max / lr) in the release
            opt.step()
    net.eval()
    wrap = M.TorchWrap(net, concatZ=True)
    wrap.fix_info = {"variant": "FERMI, released-code recipe (joint descent-ascent, W = 0 init, plain CE)",
                     "objective": "CE + lambda * conditional ERMI (min over theta, max over W)",
                     "optimizer": "one Adam over (theta, W), W gradient negated", "weight_decay": 0.0,
                     "gradient_normalization": False, "w_init": "zeros", "erm_pretraining_epochs": 0,
                     "runtime_sec": time.time() - t0,
                     "source_url": "https://github.com/optimization-for-data-driven-science/FERMI",
                     "source_commit": "a0c127619d00c3b79d110225a389a13e6694299b"}
    return wrap


# ----------------------------------------------------------------------------------------------
# FairProjection, released 'meo' constraints
# ----------------------------------------------------------------------------------------------
FUDGE = 1e-4
JITTER = 1e-5


def _fudged(H):
    H = np.asarray(H, dtype=np.float64)
    return (H + FUDGE) / (H + FUDGE).sum(1, keepdims=True)


def meo_coefficients(H, z, Py, Pyg, mask, alpha, rng=None):
    """Released buildG for 'meo' with the observed group: for every (y, s), coefficients on output u = y only.

    upper[i, y, s] = H[i, y] * (1{z_i = s} / P(y, s) - (1 + alpha) / P(y))
    lower[i, y, s] = H[i, y] * ((1 - alpha) / P(y) - 1{z_i = s} / P(y, s))
    """
    z = np.asarray(z).ravel().astype(int)
    so = np.eye(Pyg.shape[1])[z]                                          # (n, G)
    ratio = so[:, None, :] / np.where(Pyg > 0, Pyg, 1.0)[None]            # (n, K, G)
    up = H[:, :, None] * (ratio - (1 + alpha) / np.maximum(Py, 1e-12)[None, :, None])
    lo = H[:, :, None] * ((1 - alpha) / np.maximum(Py, 1e-12)[None, :, None] - ratio)
    if rng is not None:                                                    # released: G + N(0, 1e-5)
        up = up + rng.normal(0.0, JITTER, size=up.shape)
        lo = lo + rng.normal(0.0, JITTER, size=lo.shape)
    return up * mask[None], lo * mask[None]


def _tilt(up, lo, mp, mm):
    return (up * mp[None]).sum(2) + (lo * mm[None]).sum(2)                # (n, K): output y tilted by its own (y, s)


def _meo_dual(flat, up, lo, logH, zeta):
    from scipy.special import logsumexp
    n, K, G = up.shape
    mp, mm = flat[:K * G].reshape(K, G), flat[K * G:].reshape(K, G)
    tilt = _tilt(up, lo, mp, mm)
    logits = logH - tilt
    norm = logsumexp(logits, axis=1, keepdims=True)
    P = np.exp(logits - norm)
    value = float(norm.mean() + zeta / 2 * ((tilt ** 2).sum() / n + (flat ** 2).sum()))
    d = (-P + zeta * tilt) / n                                             # d value / d tilt
    gp = (up * d[:, :, None]).sum(0) + zeta * mp
    gm = (lo * d[:, :, None]).sum(0) + zeta * mm
    return value, np.concatenate([gp.ravel(), gm.ravel()])


class FairProjectionMEOPolicy:
    def __init__(self, base, mp, mm, Py, Pyg, mask, K, G, alpha, seed):
        self.base, self.mp, self.mm = base, mp, mm
        self.Py, self.Pyg, self.mask, self.K, self.G, self.alpha, self.seed = Py, Pyg, mask, K, G, alpha, seed

    def policy_pmf(self, X, z, chunk=20000):
        from scipy.special import softmax
        from sepfair.metrics import as_pmf
        z = np.asarray(z).ravel().astype(int)
        rng = np.random.default_rng(self.seed + 1)
        out = []
        for s in range(0, len(z), chunk):
            H = _fudged(as_pmf(self.base.predict_proba(X[s:s + chunk], z[s:s + chunk]), self.K))
            up, lo = meo_coefficients(H, z[s:s + chunk], self.Py, self.Pyg, self.mask, self.alpha, rng)
            out.append(softmax(np.log(H) - _tilt(up, lo, self.mp, self.mm), axis=1))
        return np.concatenate(out, axis=0) if out else np.empty((0, self.K))


def _nonneg_qp(Q, d, x0):
    """min_{l >= 0} l'Ql + d'l (the cvxpy step of coreMP.admm_tf), solved to high accuracy."""
    from scipy.optimize import minimize
    fun = lambda l: (float(l @ Q @ l + d @ l), 2 * Q @ l + d)
    r = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(d),
                 options={"maxiter": 5000, "gtol": 1e-12, "ftol": 1e-15})
    return r.x


def admm_released(up, lo, logy, rho=2.0, max_iter=500):
    """numpy port of coreMP.admm_tf (div='kl'), the solver called by the released run-mp.py
    (gf.project(..., rho=2, max_iter=500, method='tf')). G is kept in its block form: column (c, s) of the
    upper (lower) constraints is nonzero only in output row c, where it equals up[:, c, s] (lo[:, c, s]).
    Like admm_tf, all max_iter iterations are run (its stopping test sits after the loop)."""
    n, K, Gs = up.shape
    k = 2 * K * Gs
    reg = 1 / np.sqrt(n)
    B = np.concatenate([up, lo], axis=2)                                  # (n, K, 2G): row c's nonzero block

    def Gl(l):                                                            # G @ l -> (n, K)
        L = l.reshape(2, K, Gs).transpose(1, 0, 2).reshape(K, 2 * Gs)
        return (B * L[None]).sum(2)

    def Gt(w):                                                            # G' @ w, w (n, K) -> (k,)
        V = (B * w[:, :, None]).sum(0).reshape(K, 2, Gs)                  # (K, 2, G)
        return V.transpose(1, 0, 2).ravel()

    Qb = np.zeros((k, k))
    for c in range(K):                                                    # block diagonal in c
        blk = B[:, c, :].T @ B[:, c, :]
        idx = np.r_[c * Gs + np.arange(Gs), K * Gs + c * Gs + np.arange(Gs)]
        Qb[np.ix_(idx, idx)] = blk
    Q = rho / 2 * Qb / n + reg / 2 * np.eye(k)
    l = np.ones(k)
    mu = np.ones((n, K))
    v = np.ones((n, K))
    gl = Gl(l)
    from scipy.special import softmax
    for _ in range(max_iter):
        c_ = mu + rho * gl
        a = c_ - rho * logy
        x = np.zeros((n, K))
        for _ in range(100):
            x_old = x
            x = -(softmax(x, axis=1) + a) / (rho + reg)
            if np.abs(x - x_old).max() < 1e-10:
                break
        v = x - logy
        d = Gt(mu + rho * v) / n
        l = _nonneg_qp(Q, d, l)
        gl = Gl(l)
        mu = mu + (rho + reg) * (v + gl)
    return l


def fit_fairprojection_meo_admm(base, X, y, z, K, G, alpha, *, seed=0, max_iter=500, rho=2.0):
    """FairProjection exactly as the released driver runs it: meo constraints with the observed group, fudge and
    jitter as in GroupFair.buildG, and coreMP.admm_tf (rho = 2, 500 iterations, reg = n^(-1/2)). The caller passes
    the base model's own training data, as run-mp.py projects on X_train."""
    from sepfair.metrics import as_pmf
    t0 = time.time()
    y, z = np.asarray(y).ravel().astype(int), np.asarray(z).ravel().astype(int)
    n = len(y)
    H = _fudged(np.concatenate([as_pmf(base.predict_proba(X[s:s + 20000], z[s:s + 20000]), K)
                                for s in range(0, n, 20000)]))           # chunked: same values, lower peak memory
    counts = np.zeros((K, G)); np.add.at(counts, (y, z), 1)
    Pyg, Py = counts / n, counts.sum(1) / n
    mask = (counts > 0).astype(float)
    up, lo = meo_coefficients(H, z, Py, Pyg, mask, alpha, np.random.default_rng(seed))
    lam = admm_released(up, lo, np.log(H), rho=rho, max_iter=max_iter)
    mp, mm = lam[:K * G].reshape(K, G), lam[K * G:].reshape(K, G)
    from scipy.special import softmax
    P = softmax(np.log(H) - _tilt(up, lo, mp, mm), axis=1)
    resid = float(max(((up * P[:, :, None]).sum(0) / n).max(), ((lo * P[:, :, None]).sum(0) / n).max()))
    info = {"runtime_sec": time.time() - t0, "solver": "coreMP.admm_tf port (rho=2, 500 iterations)",
            "iters": max_iter, "solver_success": True, "projected_gradient_max": np.nan,
            "zeta": 1 / np.sqrt(n), "slack": float(alpha), "fudge": FUDGE, "jitter_sd": JITTER,
            "constraint": "released meo: P(U=y|Y=y,S=s) within (1 +/- alpha) P(U=y|Y=y), posterior plug-in",
            "max_proxy_constraint_residual_fit": resid, "cells_constrained": int(mask.sum()),
            "cells_omitted": int(K * G - mask.sum()), "n_postprocessor_fit": n, "warm_start": False,
            "implementation_version": "fairprojection-meo-released-admm-v2",
            "source_url": "https://github.com/HsiangHsu/Fair-Projection",
            "source_commit": "5f478cafbc2e9f6d07d58636bc677ea269c1b905"}
    return FairProjectionMEOPolicy(base, mp, mm, Py, Pyg, mask, K, G, alpha, seed), info


def fit_fairprojection_meo(base, X, y, z, K, G, alpha, *, seed=0, n_iter=20000, x0=None, tol=1e-6):
    from scipy.optimize import minimize
    from scipy.special import softmax
    from sepfair.metrics import as_pmf
    t0 = time.time()
    y, z = np.asarray(y).ravel().astype(int), np.asarray(z).ravel().astype(int)
    n = len(y)
    zeta = 1 / np.sqrt(n)                                                  # admm_tf: reg = 1/sqrt(n)
    H = _fudged(as_pmf(base.predict_proba(X, z), K))
    counts = np.zeros((K, G)); np.add.at(counts, (y, z), 1)
    Pyg, Py = counts / n, counts.sum(1) / n
    mask = (counts > 0).astype(float)
    up, lo = meo_coefficients(H, z, Py, Pyg, mask, alpha, np.random.default_rng(seed))
    logH = np.log(H)
    start = np.zeros(2 * K * G) if x0 is None else x0
    r = minimize(_meo_dual, start, args=(up, lo, logH, zeta), method="L-BFGS-B", jac=True,
                 bounds=[(0, None)] * (2 * K * G), options={"maxiter": n_iter, "gtol": tol * .01, "ftol": 1e-12,
                                                             "maxls": 40})
    mp, mm = r.x[:K * G].reshape(K, G), r.x[K * G:].reshape(K, G)
    P = softmax(logH - _tilt(up, lo, mp, mm), axis=1)
    resid = float(max(((up * P[:, :, None]).sum(0) / n).max(), ((lo * P[:, :, None]).sum(0) / n).max()))
    pg = np.where(r.x > 0, r.jac, np.minimum(r.jac, 0))
    info = {"runtime_sec": time.time() - t0, "iters": int(r.nit), "solver": "L-BFGS-B on the regularized dual",
            "solver_success": bool(r.success), "projected_gradient_max": float(np.abs(pg).max()),
            "zeta": zeta, "slack": float(alpha), "fudge": FUDGE, "jitter_sd": JITTER,
            "constraint": "released meo: P(U=y|Y=y,S=s) within (1 +/- alpha) P(U=y|Y=y), posterior plug-in",
            "max_proxy_constraint_residual_fit": resid, "cells_constrained": int(mask.sum()),
            "cells_omitted": int(K * G - mask.sum()), "n_postprocessor_fit": n, "warm_start": x0 is not None,
            "implementation_version": "fairprojection-meo-released-v1",
            "source_url": "https://github.com/HsiangHsu/Fair-Projection",
            "source_commit": "5f478cafbc2e9f6d07d58636bc677ea269c1b905"}
    return FairProjectionMEOPolicy(base, mp, mm, Py, Pyg, mask, K, G, alpha, seed), info, r.x
