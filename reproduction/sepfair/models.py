"""
In-processing methods on a shared MLP backbone (any K classes, G groups).

All methods use the same backbone, optimizer (Adam), epochs, batch size, input
convention ([onehot(Z) | X] when `use_sensitive_input`), and folds.  Each `train_*`
function returns (Predictor, info) where info holds runtime and method diagnostics.

Trade-off parameters (two scales only, never mixed):
  alpha in [0, 1)  -- convex weight between normalized task and fairness terms
                     (CMI-GN, Cond-InfoNCE, FairDRO, FERMI-GN)
  mu    >= 0       -- fixed Lagrange-type multiplier on an unnormalized penalty
                     (CMI-raw, FERMI, Adversarial, Y-cond adversary, Fair Dummies)
The original notebooks mapped alpha -> alpha/(1-alpha) and then fed alpha values
above 1 into that map, giving multipliers up to 1e8-1e11 (collapsed baselines).
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import autograd


# ----------------------------------------------------------------------------
# config / device
# ----------------------------------------------------------------------------
def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    hidden: int = 128
    dropout: float = 0.2
    seed: int = 42
    device: str | None = None
    use_sensitive_input: bool = True
    # adversarial methods
    kD: int = 3
    lr_adv: float = 1e-3
    disc_hidden: int = 64
    # FairDRO
    dro_eta: float = 10.0
    # InfoNCE
    nce_tau: float = 0.1
    # FERMI
    fermi_lr_w: float = 0.1
    fermi_kw: int = 1
    # CMI-dual
    dual_eta: float = 0.01
    dual_mu_max: float = 1e4
    # ERM normalization (paper used gradient-normalized CE for ERM)
    erm_normalize_ce: bool = True
    infer_batch: int = 8192

    def to_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------
# backbone / predictor
# ----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, d_in: int, K: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, K)

    def forward(self, x):
        h = self.feature(x)
        return self.head(h), h


def make_input(X, z, G: int, use_z: bool) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if not use_z:
        return X
    zo = np.zeros((len(X), G), dtype=np.float32)
    zo[np.arange(len(X)), np.asarray(z, dtype=np.int64).ravel()] = 1.0
    return np.hstack([zo, X])


class Predictor:
    """Wraps a trained backbone; predict_proba(X, z) -> (n, K) numpy."""

    def __init__(self, net: nn.Module, G: int, use_z: bool, device, infer_batch: int = 8192):
        self.net = net.eval()
        self.G, self.use_z, self.device, self.bs = G, use_z, device, infer_batch

    @torch.no_grad()
    def predict_proba(self, X, z):
        Xin = make_input(X, z, self.G, self.use_z)
        out = []
        for s in range(0, len(Xin), self.bs):
            xb = torch.from_numpy(Xin[s:s + self.bs]).to(self.device)
            logits, _ = self.net(xb)
            out.append(F.softmax(logits.float(), 1).cpu().numpy())
        return np.concatenate(out, 0).astype(np.float64)


class DecodedPredictor:
    """Applies a fixed output->label map: P'[:, y] = sum_{u: map(u)=y} P[:, u]."""

    def __init__(self, pred, mapping, K):
        self.pred, self.M = pred, np.zeros((K, K))
        self.M[np.arange(K), np.asarray(mapping)] = 1.0

    def predict_proba(self, X, z):
        return self.pred.predict_proba(X, z) @ self.M


class ConstantPredictor:
    def __init__(self, probs):
        self.p = np.asarray(probs, dtype=np.float64)

    def predict_proba(self, X, z):
        return np.tile(self.p, (len(X), 1))


# ----------------------------------------------------------------------------
# differentiable plug-in estimators (soft counts)
# ----------------------------------------------------------------------------
def soft_cmi(p, y, z, K: int, G: int, eps: float = 1e-10):
    """Soft plug-in I(Yhat; Z | Y) on a batch; p = softmax probabilities (B, K)."""
    B = p.shape[0]
    yo = F.one_hot(y, K).float()
    zo = F.one_hot(z, G).float()
    J = torch.einsum("by,bz,bu->yzu", yo, zo, p) / B
    p_y = J.sum((1, 2), keepdim=True)
    p_yz = J.sum(2, keepdim=True)
    p_yu = J.sum(1, keepdim=True)
    return (J * torch.log((J * p_y + eps) / (p_yz * p_yu + eps))).sum()


def soft_mi(p, y, K: int, eps: float = 1e-10):
    """Soft plug-in I(Yhat; Y) on a batch."""
    B = p.shape[0]
    J = F.one_hot(y, K).float().T @ p / B  # (y, u)
    py = J.sum(1, keepdim=True)
    pu = J.sum(0, keepdim=True)
    return (J * torch.log((J + eps) / (py * pu + eps))).sum()


def soft_cmi_bias(p, y, z, K: int, G: int, eps: float = 1e-10):
    """
    Differentiable leading-order bias of the soft plug-in CMI (occupied cells):
      (1/2B)[sum_{yz} s_yz - sum_y s_y - sum_y (G_y - 1)],  s = sum_u E[p_u^2]/E[p_u].
    """
    B = p.shape[0]
    yo = F.one_hot(y, K).float()
    zo = F.one_hot(z, G).float()
    n_yz = torch.einsum("by,bz->yz", yo, zo)
    m1_yz = torch.einsum("by,bz,bu->yzu", yo, zo, p)
    m2_yz = torch.einsum("by,bz,bu->yzu", yo, zo, p * p)
    occ = (n_yz > 0).float()
    s_yz = (m2_yz / (m1_yz + eps)).sum(-1) * occ          # E-ratio equals sum p^2 / sum p
    n_y = n_yz.sum(1)
    m1_y, m2_y = m1_yz.sum(1), m2_yz.sum(1)
    s_y = (m2_y / (m1_y + eps)).sum(-1) * (n_y > 0).float()
    G_y = occ.sum(1)
    corr = s_yz.sum() - s_y.sum() - torch.clamp(G_y - 1, min=0).sum()
    return corr / (2.0 * B)


def grad_norm_wrt(loss, h, eps: float = 1e-12):
    """Mean per-sample norm of d loss / d h (detached scalar)."""
    g = autograd.grad(loss, h, retain_graph=True, allow_unused=True)[0]
    if g is None:
        return torch.tensor(0.0, device=h.device)
    return g.norm(dim=1).mean().detach()


# ----------------------------------------------------------------------------
# shared loop pieces
# ----------------------------------------------------------------------------
def _prep(X, y, z, K, G, cfg: TrainConfig, use_z=None):
    use_z = cfg.use_sensitive_input if use_z is None else use_z
    dev = get_device(cfg.device)
    Xin = make_input(X, z, G, use_z)
    Xt = torch.from_numpy(Xin).to(dev)
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64).ravel()).to(dev)
    zt = torch.from_numpy(np.asarray(z, dtype=np.int64).ravel()).to(dev)
    net = MLP(Xin.shape[1], K, cfg.hidden, cfg.dropout).to(dev)
    return dev, use_z, Xt, yt, zt, net


def _batches(N, bs, dev):
    perm = torch.randperm(N, device=dev)
    for s in range(0, N, bs):
        yield perm[s:s + bs]


def _finish(net, G, use_z, dev, cfg, t0, info):
    info["runtime_sec"] = time.time() - t0
    info["sec_per_epoch"] = info["runtime_sec"] / max(cfg.epochs, 1)
    return Predictor(net, G, use_z, dev, cfg.infer_batch), info


# ----------------------------------------------------------------------------
# ERM
# ----------------------------------------------------------------------------
def train_erm(X, y, z, K, G, cfg: TrainConfig, *, use_z: bool = True, **_):
    set_seed(cfg.seed)
    dev, use_z, Xt, yt, zt, net = _prep(X, y, z, K, G, cfg, use_z)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    t0 = time.time()
    net.train()
    for _ in range(cfg.epochs):
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            logits, h = net(Xt[idx])
            L = F.cross_entropy(logits, yt[idx])
            if cfg.erm_normalize_ce:
                L = L / (grad_norm_wrt(L, h) + 1e-6)
            opt.zero_grad(); L.backward(); opt.step()
    return _finish(net, G, use_z, dev, cfg, t0, {})


# ----------------------------------------------------------------------------
# CMI family (ours + ablations)
# ----------------------------------------------------------------------------
def train_cmi(X, y, z, K, G, cfg: TrainConfig, *, alpha: float = 0.5, mu: float | None = None,
              variant: str = "gradnorm", eps_target: float | None = None, **_):
    """
    variant:
      "gradnorm"  (ours, Eq. 7):  (1-a) CE/||dCE/dh|| + a CMI/||dCMI/dh||
      "raw"       fixed multiplier: CE + mu * CMI                     (mu >= 0)
      "debiased"  gradnorm with penalty CMI - soft bias estimate      (alpha)
      "miutil"    gradnorm with utility -I(Yhat;Y) instead of CE      (alpha)
      "dual"      CE + mu_t * CMI with mu_t from dual ascent so that the batch
                  (bias-corrected) CMI tracks eps_target              (eps_target)
    info["mu_eff"] (gradnorm variants): lam * n_task / ((1-lam) n_cmi) averaged over the
    last epoch -- the fixed multiplier whose stationary points match (Remark, M2).
    """
    set_seed(cfg.seed)
    dev, use_z, Xt, yt, zt, net = _prep(X, y, z, K, G, cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    t0 = time.time()
    rho = 0.0  # log mu for dual
    mu_trace, ratio_last, cmi_last = [], [], []
    net.train()
    for ep in range(cfg.epochs):
        last = ep == cfg.epochs - 1
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            logits, h = net(xb)
            p = F.softmax(logits, 1)
            ce = F.cross_entropy(logits, yb)
            cmi = soft_cmi(p, yb, zb, K, G)
            if variant == "raw":
                loss = ce + float(mu) * cmi
            elif variant == "dual":
                with torch.no_grad():
                    c_hat = float(cmi - soft_cmi_bias(p, yb, zb, K, G))  # no clamp: keeps the signal unbiased
                    rho = float(np.clip(rho + cfg.dual_eta * (c_hat / eps_target - 1.0),
                                        math.log(1e-3), math.log(cfg.dual_mu_max)))
                mu_t = math.exp(rho)
                mu_trace.append(mu_t)
                loss = ce + mu_t * cmi
            else:
                pen = cmi
                if variant == "debiased":
                    pen = cmi - soft_cmi_bias(p, yb, zb, K, G)
                util = ce if variant != "miutil" else -soft_mi(p, yb, K)
                if alpha <= 0:
                    loss = util / (grad_norm_wrt(util, h) + 1e-6)
                else:
                    n_u = grad_norm_wrt(util, h)
                    n_c = grad_norm_wrt(pen, h)
                    loss = (1 - alpha) * util / (n_u + 1e-6) + alpha * pen / (n_c + 1e-6)
                    if last and alpha < 1:
                        ratio_last.append(float(n_u / (n_c + 1e-12)))
            if last:
                cmi_last.append(float(cmi.detach()))
            opt.zero_grad(); loss.backward(); opt.step()
    info = {"train_batch_cmi_last_epoch": float(np.mean(cmi_last)) if cmi_last else np.nan}
    if variant == "miutil":
        # I(Yhat;Y) is invariant to relabeling the outputs, so the network may learn e.g. an
        # inverted classifier. Decode each output class to the label it co-occurs with most on
        # the training data (a fixed garbling; bijective in the usual case, then MI/CMI unchanged).
        pred0 = _finish(net, G, use_z, dev, cfg, t0, {})[0]
        Ptr = pred0.predict_proba(np.asarray(X), np.asarray(z))
        Cm = np.zeros((K, K)); np.add.at(Cm, np.asarray(y).ravel(), Ptr)        # [label, output]
        mapping = Cm.argmax(0)                                                   # output -> label
        info["decode_map"] = ",".join(str(int(v)) for v in mapping)
        pred, info2 = _finish(net, G, use_z, dev, cfg, t0, info)
        return DecodedPredictor(pred, mapping, K), info2
    if ratio_last and 0 < alpha < 1:
        info["mu_eff"] = float(alpha / (1 - alpha) * np.mean(ratio_last))
    if variant == "dual":
        info["mu_final"] = float(mu_trace[-1]) if mu_trace else np.nan
        info["eps_target"] = eps_target
    return _finish(net, G, use_z, dev, cfg, t0, info)


# ----------------------------------------------------------------------------
# FERMI (Lowy et al., TMLR 2022) -- reimplementation, equalized-odds variant
# ----------------------------------------------------------------------------
def train_fermi(X, y, z, K, G, cfg: TrainConfig, *, mu: float = 1.0, alpha: float | None = None,
                gradnorm: bool = False, **_):
    """
    Conditional ERMI (chi^2-information) penalty, sum_y P(y) ERMI(Yhat; Z | Y=y), via
    its min-max form (unbiased stochastic gradients, any batch size):
      ERMI_y = max_W  -Tr(W P_u|y W^T) + 2 Tr(W P_uz|y P_z|y^{-1/2}) - 1,  W in R^{G x K}
    P_u|y, P_uz|y are batch means of p and p (x) onehot(z) over class-y samples, divided
    by the full-data P(y) (unbiased); P_z|y is fixed from the full training data.
    theta descends CE + mu * ERMI_EO; W ascends (SGDA, `fermi_kw` steps, lr `fermi_lr_w`).
    gradnorm=True gives "FERMI-GN": the same penalty with our gradient balancing (alpha).
    Reimplemented from the paper; cross-check against the official code
    (github.com/optimization-for-data-driven-science/FERMI) before publication.
    """
    set_seed(cfg.seed)
    dev, use_z, Xt, yt, zt, net = _prep(X, y, z, K, G, cfg)
    ynp = np.asarray(y, dtype=np.int64).ravel()
    znp = np.asarray(z, dtype=np.int64).ravel()
    C = np.zeros((K, G))
    np.add.at(C, (ynp, znp), 1.0)
    Py = C.sum(1) / C.sum()
    Pz_y = C / np.maximum(C.sum(1, keepdims=True), 1)
    inv_sqrt = np.where(Pz_y > 0, 1.0 / np.sqrt(np.maximum(Pz_y, 1e-12)), 0.0)
    Py_t = torch.tensor(Py, dtype=torch.float32, device=dev)
    Dz = torch.tensor(inv_sqrt, dtype=torch.float32, device=dev)  # (K, G)
    W = torch.zeros(K, G, K, device=dev, requires_grad=True)       # W_y in R^{G x K}

    def ermi_value(p, yb, zb):
        B = p.shape[0]
        yo = F.one_hot(yb, K).float()
        zo = F.one_hot(zb, G).float()
        Pu = torch.einsum("by,bu->yu", yo, p) / B / (Py_t[:, None] + 1e-12)
        Puz = torch.einsum("by,bu,bz->yuz", yo, p, zo) / B / (Py_t[:, None, None] + 1e-12)
        quad = torch.einsum("ygu,yu,ygu->y", W, Pu, W)                 # Tr(W P_u W^T)
        lin = torch.einsum("ygu,yug,yg->y", W, Puz, Dz)                # Tr(W P_uz D_z)
        return (Py_t * (-quad + 2.0 * lin - 1.0)).sum()

    # closed-form initialisation of W on a large batch
    with torch.no_grad():
        idx0 = torch.randperm(len(Xt), device=dev)[: min(len(Xt), 8192)]
        p0 = F.softmax(net(Xt[idx0])[0], 1)
        yo = F.one_hot(yt[idx0], K).float(); zo = F.one_hot(zt[idx0], G).float()
        B0 = len(idx0)
        Pu0 = torch.einsum("by,bu->yu", yo, p0) / B0 / (Py_t[:, None] + 1e-12)
        Puz0 = torch.einsum("by,bu,bz->yuz", yo, p0, zo) / B0 / (Py_t[:, None, None] + 1e-12)
        W.copy_(torch.einsum("yg,yug,yu->ygu", Dz, Puz0, 1.0 / (Pu0 + 1e-8)))

    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    optW = torch.optim.SGD([W], lr=cfg.fermi_lr_w)
    t0 = time.time()
    ermi_last = []
    net.train()
    for ep in range(cfg.epochs):
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            # ascent on W
            for _ in range(cfg.fermi_kw):
                with torch.no_grad():
                    p_det = F.softmax(net(xb)[0], 1)
                val = ermi_value(p_det, yb, zb)
                optW.zero_grad(); (-val).backward(); optW.step()
            # descent on theta
            logits, h = net(xb)
            p = F.softmax(logits, 1)
            ce = F.cross_entropy(logits, yb)
            pen = ermi_value(p, yb, zb)
            if gradnorm:
                a = float(alpha if alpha is not None else 0.5)
                if a <= 0:
                    loss = ce / (grad_norm_wrt(ce, h) + 1e-6)
                else:
                    loss = (1 - a) * ce / (grad_norm_wrt(ce, h) + 1e-6) + \
                        a * pen / (grad_norm_wrt(pen, h) + 1e-6)
            else:
                loss = ce + float(mu) * pen
            opt.zero_grad(); W.grad = None
            loss.backward(); opt.step()
            if ep == cfg.epochs - 1:
                ermi_last.append(float(pen.detach()))
    return _finish(net, G, use_z, dev, cfg, t0,
                   {"train_ermi_last_epoch": float(np.mean(ermi_last)) if ermi_last else np.nan})


# ----------------------------------------------------------------------------
# adversarial family
# ----------------------------------------------------------------------------
def _disc(d_in, d_out, hidden, dev):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, d_out)).to(dev)


def _adv_loop(X, y, z, K, G, cfg, mu, disc_in_fn, disc_out, disc_loss_fn, d_in_extra):
    set_seed(cfg.seed)
    dev, use_z, Xt, yt, zt, net = _prep(X, y, z, K, G, cfg)
    disc = _disc(d_in_extra, disc_out, cfg.disc_hidden, dev)
    opt_p = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg.lr_adv)
    t0 = time.time()
    net.train()
    for _ in range(cfg.epochs):
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            for _k in range(cfg.kD):
                with torch.no_grad():
                    logits, h = net(xb)
                dl = disc_loss_fn(disc, disc_in_fn(logits, h, yb, zb), yb, zb)
                opt_d.zero_grad(); dl.backward(); opt_d.step()
            logits, h = net(xb)
            ce = F.cross_entropy(logits, yb)
            dl = disc_loss_fn(disc, disc_in_fn(logits, h, yb, zb), yb, zb)
            loss = ce - float(mu) * dl
            opt_p.zero_grad(); loss.backward(); opt_p.step()
    return _finish(net, G, use_z, dev, cfg, t0, {})


def train_adversarial(X, y, z, K, G, cfg: TrainConfig, *, mu: float = 1.0, **_):
    """Adversarial debiasing (Zhang et al.; Madras et al.): D predicts Z from h."""
    def din(logits, h, yb, zb):
        return h
    def dloss(disc, inp, yb, zb):
        return F.cross_entropy(disc(inp), zb)
    return _adv_loop(X, y, z, K, G, cfg, mu, din, G, dloss, cfg.hidden)


def train_ycond_adversary(X, y, z, K, G, cfg: TrainConfig, *, mu: float = 1.0, **_):
    """
    Y-conditional adversary on the full posterior (FR-Train-style fairness discriminator):
    D predicts Z from (p, onehot(Y)). Omits FR-Train's robustness discriminator and clean
    validation set. Targets p independent of Z given Y (stronger than mean balance).
    """
    def din(logits, h, yb, zb):
        return torch.cat([F.softmax(logits, 1), F.one_hot(yb, K).float()], 1)
    def dloss(disc, inp, yb, zb):
        return F.cross_entropy(disc(inp), zb)
    return _adv_loop(X, y, z, K, G, cfg, mu, din, G, dloss, 2 * K)


def train_fair_dummies(X, y, z, K, G, cfg: TrainConfig, *, mu: float = 1.0, **_):
    """
    Fair Dummies-style (Romano et al. 2020): D distinguishes (p, Y, Z) from (p, Y, Z~),
    Z~ ~ P_hat(Z | Y) drawn fresh each step (categorical, so it covers G > 2).
    """
    ynp = np.asarray(y, dtype=np.int64).ravel(); znp = np.asarray(z, dtype=np.int64).ravel()
    C = np.ones((K, G)) * 1e-9
    np.add.at(C, (ynp, znp), 1.0)
    dev = get_device(cfg.device)
    Pzy = torch.tensor(C / C.sum(1, keepdims=True), dtype=torch.float32, device=dev)

    def din(logits, h, yb, zb):
        return torch.cat([F.softmax(logits, 1), F.one_hot(yb, K).float()], 1)

    def dloss(disc, inp, yb, zb):
        zf = torch.multinomial(Pzy[yb], 1).squeeze(1)
        real = torch.cat([inp, F.one_hot(zb, G).float()], 1)
        fake = torch.cat([inp, F.one_hot(zf, G).float()], 1)
        lr_, lf_ = disc(real).squeeze(1), disc(fake).squeeze(1)
        return F.binary_cross_entropy_with_logits(lr_, torch.ones_like(lr_)) + \
            F.binary_cross_entropy_with_logits(lf_, torch.zeros_like(lf_))
    return _adv_loop(X, y, z, K, G, cfg, mu, din, 1, dloss, 2 * K + G)


# ----------------------------------------------------------------------------
# FairDRO-style reweighting and conditional InfoNCE
# ----------------------------------------------------------------------------
def train_fairdro(X, y, z, K, G, cfg: TrainConfig, *, alpha: float = 0.5, **_):
    """Group-loss reweighting over (Y,Z) cells: w = (1-a) w_erm + a softmax(eta L_g)."""
    set_seed(cfg.seed)
    dev, use_z, Xt, yt, zt, net = _prep(X, y, z, K, G, cfg)
    gid_all = (yt * G + zt)
    pi = torch.bincount(gid_all, minlength=K * G).float()
    pi = pi / pi.sum()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    t0 = time.time()
    net.train()
    for _ in range(cfg.epochs):
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            logits, _ = net(Xt[idx])
            li = F.cross_entropy(logits, yt[idx], reduction="none")
            g = gid_all[idx]
            cnt = torch.bincount(g, minlength=K * G).float()
            Lg_sum = torch.zeros(K * G, device=dev).index_add(0, g, li)
            present = cnt > 0
            Lg = Lg_sum[present] / cnt[present]
            w_erm = pi[present] / pi[present].sum()
            w_dro = torch.softmax(cfg.dro_eta * Lg.detach(), 0)
            w = (1 - alpha) * w_erm + alpha * w_dro
            loss = (w * Lg).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return _finish(net, G, use_z, dev, cfg, t0, {})


def _cond_infonce(latent, zb, yb, tau):
    total = latent.sum() * 0.0
    n_terms = 0
    for yv in torch.unique(yb):
        idx = (yb == yv).nonzero(as_tuple=True)[0]
        if idx.numel() < 2:
            continue
        H = latent[idx]; zz = zb[idx]
        sim = H @ H.T / tau
        eye = torch.eye(idx.numel(), dtype=torch.bool, device=latent.device)
        sim = sim.masked_fill(eye, -1e9)
        pos = zz[:, None].eq(zz[None, :]) & ~eye
        valid = pos.any(1)
        if valid.sum() == 0:
            continue
        sv, pv = sim[valid], pos[valid]
        total = total + (torch.logsumexp(sv.masked_fill(~pv, -1e9), 1) - torch.logsumexp(sv, 1)).mean()
        n_terms += 1
    return total / max(n_terms, 1)


def train_cond_infonce(X, y, z, K, G, cfg: TrainConfig, *, alpha: float = 0.5, **_):
    """
    Conditional InfoNCE proxy within Y strata on a latent of the logits (InfoFair-style).
    InfoFair itself targets statistical parity with a variational bound; this is a
    separation adaptation, trained with the same gradient balancing as CMI-GN.
    """
    set_seed(cfg.seed)
    dev, use_z, Xt, yt, zt, net = _prep(X, y, z, K, G, cfg)
    enc = nn.Linear(K, 64, bias=False).to(dev)
    opt = torch.optim.Adam(list(net.parameters()) + list(enc.parameters()),
                           lr=cfg.lr, weight_decay=cfg.weight_decay)
    t0 = time.time()
    net.train()
    for _ in range(cfg.epochs):
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            logits, h = net(xb)
            lat = F.normalize(enc(logits), dim=1)
            ce = F.cross_entropy(logits, yb)
            pen = _cond_infonce(lat, zb, yb, cfg.nce_tau)
            if alpha <= 0 or not pen.requires_grad:
                loss = ce / (grad_norm_wrt(ce, h) + 1e-6)
            else:
                loss = (1 - alpha) * ce / (grad_norm_wrt(ce, h) + 1e-6) + \
                    alpha * pen / (grad_norm_wrt(pen, h) + 1e-6)
            opt.zero_grad(); loss.backward(); opt.step()
    return _finish(net, G, use_z, dev, cfg, t0, {})



# ----------------------------------------------------------------------------
# direct statistics-based penalty (rate / moment matching family)
# ----------------------------------------------------------------------------
def mean_gap_penalty(p, y, z, K: int, G: int):
    """sum_y P(y) sum_z P(z|y) || E[p | y,z] - E[p | y] ||^2 on a batch (first-moment matching)."""
    B = p.shape[0]
    yo = F.one_hot(y, K).float(); zo = F.one_hot(z, G).float()
    n_yz = torch.einsum("by,bz->yz", yo, zo)
    s_yz = torch.einsum("by,bz,bu->yzu", yo, zo, p)
    n_y = n_yz.sum(1)
    m_y = s_yz.sum(1) / n_y.clamp(min=1)[:, None]
    m_yz = s_yz / n_yz.clamp(min=1)[:, :, None]
    w = n_yz / B                                            # P(y, z) on the batch
    return (w * ((m_yz - m_y[:, None, :]) ** 2).sum(-1) * (n_yz > 0).float()).sum()


def train_mean_gap(X, y, z, K, G, cfg: TrainConfig, *, mu: float = 1.0, **_):
    """
    CE + mu * squared gap between group-conditional and class-conditional mean posteriors:
    a direct, discriminator-free statistic of the same mean-balance condition that
    soft-count CMI = 0 expresses (cf. rate/covariance constraints, Cho et al. 2020).
    """
    set_seed(cfg.seed)
    dev, use_z, Xt, yt, zt, net = _prep(X, y, z, K, G, cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    t0 = time.time()
    net.train()
    for _ in range(cfg.epochs):
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            logits, h = net(Xt[idx])
            p = F.softmax(logits, 1)
            loss = F.cross_entropy(logits, yt[idx]) + float(mu) * mean_gap_penalty(p, yt[idx], zt[idx], K, G)
            opt.zero_grad(); loss.backward(); opt.step()
    return _finish(net, G, use_z, dev, cfg, t0, {})
