"""
Methods ADDED in the revision (A6, A7), implemented on the paper's own backbone, optimizer, epochs,
batch size and input convention, so that they differ from the paper's methods only in the penalty.

  FERMI : Lowy et al. (TMLR 2022), conditional ERMI (chi^2 information) for equalized odds in its
          min-max form; theta descends CE + lam * ERMI_EO, W ascends (SGDA).  Penalty value equals
          the official FERMI-ODDS package for its DP special case (objective cross-check only;
          not equivalence of optimization trajectories or the original experimental settings).
  HGR   : Mary et al. (ICML 2019); the official facl chi^2_cond KDE penalty
          (fair_dummies/others/continuous_fairness.chi_squared_l1_kde), (1-mu) CE + mu * penalty.
  FairProjection : Alghamdi et al. (NeurIPS 2022), KL exponential-tilt projection with ratio-EO
          constraints and the paper's regularized dual, solved by L-BFGS-B (sepfair.postproc).
  Fidelity block (A7): adapters to sepfair.official (authors' code) and sepfair.faithful
          (paper-based re-implementations).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _append_binary(X, z):
    return np.hstack([np.asarray(z).reshape(-1, 1), np.asarray(X)])


# ----------------------------------------------------------------------------------------------
# FERMI on the paper backbone
# ----------------------------------------------------------------------------------------------
def conditional_ermi_objective(p, y, z, W, Py, inv_sqrt_pz_given_y):
    """FERMI conditional min-max objective with fixed full-training marginals.

    A uniformly sampled minibatch is an unbiased estimator for each fixed W.
    Maximizing over W yields sum_y P(y) chi2(P(U,Z|y) || P(U|y)P(Z|y)); taking
    a maximizer fitted to a minibatch would not preserve this unbiasedness claim.
    """
    K, G, _ = W.shape
    yo = F.one_hot(y, K).to(p.dtype)
    zo = F.one_hot(z, G).to(p.dtype)
    denominator = Py.clamp_min(torch.finfo(p.dtype).tiny)
    Pu = torch.einsum("by,bu->yu", yo, p) / len(p) / denominator[:, None]
    Puz = torch.einsum("by,bu,bz->yuz", yo, p, zo) / len(p) / denominator[:, None, None]
    quad = torch.einsum("ygu,yu,ygu->y", W, Pu, W)
    lin = torch.einsum("ygu,yug,yg->y", W, Puz, inv_sqrt_pz_given_y)
    return (Py * (-quad + 2.0 * lin - 1.0)).sum()


def train_fermi_orig(M, X, y, z, *, lam: float, K: int, G: int, append, epochs: int = 60, lr: float = 1e-3,
                     batch_size: int = 256, seed: int = 42, lr_w: float = 0.1, kw: int = 1):
    """M = paperrepro._orig_binary or _orig_acs (backbone, device, TorchWrap, set_seed)."""
    if lam < 0 or not np.isfinite(lam) or kw < 1:
        raise ValueError("FERMI requires a finite nonnegative multiplier and at least one W step")
    M.set_seed(seed)
    dev = M.device
    X_in = append(X, z)
    Xt = torch.tensor(np.asarray(X_in), dtype=torch.float32, device=dev)
    ynp = np.asarray(y).ravel().astype(np.int64)
    znp = np.asarray(z).ravel().astype(np.int64)
    yt = torch.tensor(ynp, dtype=torch.long, device=dev)
    zt = torch.tensor(znp, dtype=torch.long, device=dev)
    Cnt = np.zeros((K, G)); np.add.at(Cnt, (ynp, znp), 1.0)
    Py = Cnt.sum(1) / Cnt.sum()
    Pz_y = Cnt / np.maximum(Cnt.sum(1, keepdims=True), 1)
    inv_sqrt = np.where(Pz_y > 0, 1.0 / np.sqrt(np.maximum(Pz_y, 1e-12)), 0.0)
    Py_t = torch.tensor(Py, dtype=torch.float32, device=dev)
    Dz = torch.tensor(inv_sqrt, dtype=torch.float32, device=dev)
    net = M.build_backbone(X_in.shape[1]).to(dev)
    W = torch.zeros(K, G, K, device=dev, requires_grad=True)

    def ermi(p, yb, zb):
        return conditional_ermi_objective(p, yb, zb, W, Py_t, Dz)

    with torch.no_grad():  # closed-form initialisation of W
        idx0 = torch.randperm(len(Xt), device=dev)[: min(len(Xt), 8192)]
        p0 = F.softmax(net(Xt[idx0])[0], 1)
        yo = F.one_hot(yt[idx0], K).float(); zo = F.one_hot(zt[idx0], G).float()
        B0 = len(idx0)
        Pu0 = torch.einsum("by,bu->yu", yo, p0) / B0 / (Py_t[:, None] + 1e-12)
        Puz0 = torch.einsum("by,bu,bz->yuz", yo, p0, zo) / B0 / (Py_t[:, None, None] + 1e-12)
        W.copy_(torch.einsum("yg,yug,yu->ygu", Dz, Puz0, 1.0 / (Pu0 + 1e-8)))

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    optW = torch.optim.SGD([W], lr=lr_w)
    ce = nn.CrossEntropyLoss()
    net.train()
    N = Xt.size(0)
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            for _ in range(kw):
                with torch.no_grad():
                    p_det = F.softmax(net(xb)[0], 1)
                val = ermi(p_det, yb, zb)
                optW.zero_grad(); (-val).backward(); optW.step()
            logits, _ = net(xb)
            loss = ce(logits, yb) + float(lam) * ermi(F.softmax(logits, 1), yb, zb)
            opt.zero_grad(); W.grad = None
            loss.backward(); opt.step()
    net.eval()
    return M.TorchWrap(net, concatZ=True)


# ----------------------------------------------------------------------------------------------
# HGR (official facl penalty) on the paper backbone, binary
# ----------------------------------------------------------------------------------------------
def _facl_penalty():
    from sepfair.official import _paths
    _paths()
    from others.continuous_fairness import chi_squared_l1_kde
    return chi_squared_l1_kde


def train_hgr_orig(B, X, y, z, *, mu: float, epochs: int = 60, lr: float = 1e-3, batch_size: int = 256,
                   seed: int = 42):
    """(1-mu) CE + mu * sum_out chi^2_cond(logit_out, Z_std | Y) as in HGR_Class_Learner, paper backbone,
    [Z|X] input.  The KDE penalty runs on CPU (the facl grid is created on CPU)."""
    pen_fn = _facl_penalty()
    B.set_seed(seed)
    dev = B.device
    X_in = _append_binary(X, z)
    Xt = torch.tensor(X_in, dtype=torch.float32, device=dev)
    yt = torch.tensor(np.asarray(y).ravel(), dtype=torch.long, device=dev)
    zf = np.asarray(z, dtype=np.float64).ravel()
    z_std = (zf - zf.mean()) / (zf.std() + 1e-12)
    at = torch.tensor(z_std, dtype=torch.float32)                 # CPU
    yc = torch.tensor(np.asarray(y).ravel(), dtype=torch.float32)  # CPU
    net = B.build_backbone(X_in.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    net.train()
    N = Xt.size(0)
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            logits, _ = net(Xt[idx])
            loss = (1.0 - mu) * ce(logits, yt[idx])
            if mu > 0 and len(idx) > 2:
                ic = idx.cpu()
                lc = logits.cpu() if logits.device.type != "cpu" else logits
                pen = sum(pen_fn(lc[:, o], at[ic], yc[ic]) for o in range(lc.shape[1]))
                if torch.isfinite(pen):
                    loss = loss + mu * pen.to(logits.device)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return B.TorchWrap(net, concatZ=True)


# ----------------------------------------------------------------------------------------------
# post-processing adapters
# ----------------------------------------------------------------------------------------------
class XOnly:
    """TorchWrap trained without Z -> predict_proba(X, z) interface used by sepfair.postproc."""

    def __init__(self, wrap):
        self.w = wrap

    def predict_proba(self, X, z=None):
        return np.asarray(self.w.predict_proba(X), dtype=np.float64)


class WithSensitive:
    """Paper TorchWrap trained on appended sensitive features -> predictor interface."""
    def __init__(self, wrap):
        self.w = wrap

    def predict_proba(self, X, z):
        return np.asarray(self.w.predict_proba(X, z), dtype=np.float64)


def fit_fairprojection(base_wrap, Xfit, yfit, zfit, K, G, slack, seed=0, use_sensitive=False, **kwargs):
    from sepfair.postproc import fit_fairprojection as _fit
    base = WithSensitive(base_wrap) if use_sensitive else XOnly(base_wrap)
    pol, info = _fit(base, Xfit, yfit, zfit, K, G, slack=float(slack), seed=seed, **kwargs)
    info["base_uses_sensitive"] = bool(use_sensitive)
    return pol, info


# ----------------------------------------------------------------------------------------------
# fidelity block (A7): official code and paper-based versions, binary only
# ----------------------------------------------------------------------------------------------
def fidelity_specs(smoke: bool = False):
    """(method, knob, grid, fn, kwargs) -- names as in config.LABELS."""
    from . import config as C
    from sepfair import official as OF, faithful as FT
    sg = (lambda g: [g[0], g[len(g) // 2]]) if smoke else (lambda g: list(g))
    matched = {"lr": 1e-3, "batch_size": 256}
    quick = {"epochs": 1, "pretrain": 1} if smoke else {}
    return [
        ("Adv. debiasing EO [official]", "mu", sg(C.MU01_GRID), OF.train_adv_debiasing_official,
         {"epochs": 1} if smoke else {}),
        ("Adv. debiasing EO [official, matched]", "mu", sg(C.MU01_GRID), OF.train_adv_debiasing_official,
         {**matched, "steps": 60, "epochs": 1 if smoke else 100}),
        ("Zhang projection [paper-based]", "alpha", sg(C.MU_GRID), FT.train_zhang_projection, {}),
        ("FR-Train SP+robust [adaptation]", "lam_f", sg(C.LAMF_GRID), FT.train_frtrain_reweighted,
         {"conditional": False}),
        ("FR-Train EO+robust [adaptation]", "lam_f", sg(C.LAMF_GRID), FT.train_frtrain_reweighted,
         {"conditional": True}),
        ("FairDRO chi2 [paper-based]", "rho", sg(C.RHO_GRID), FT.train_fairdro_chi2, {}),
        ("InfoFair SP [paper-based]", "beta", sg(C.MU_GRID), FT.train_infofair_variational, {"conditional": False}),
        ("InfoFair EO [paper-based]", "beta", sg(C.MU_GRID), FT.train_infofair_variational, {"conditional": True}),
        ("Fair Dummies [official]", "mu", sg(C.MU01_GRID), OF.train_fair_dummies_official, dict(quick)),
        ("Fair Dummies [official, matched]", "mu", sg(C.MU01_GRID), OF.train_fair_dummies_official,
         {**matched, "pretrain": 1 if smoke else 60, "epochs": 1 if smoke else 100}),
        ("HGR [official learner]", "mu", sg(C.MU01_GRID), OF.train_hgr_official, {"epochs": 1} if smoke else {}),
    ]


def run_fidelity_model(fn, knob, value, kwargs, Xtr, Ytr, Ztr, *, epochs, device, seed=42):
    from sepfair.models import TrainConfig
    cfg = TrainConfig(epochs=epochs, batch_size=256, lr=1e-3, seed=seed, device=str(device),
                      use_sensitive_input=True)
    pred, info = fn(np.asarray(Xtr, np.float32), np.asarray(Ytr).ravel().astype(int),
                    np.asarray(Ztr).ravel().astype(int), 2, 2, cfg, **{knob: float(value)}, **kwargs)
    return pred, info
