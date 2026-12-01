"""Adversarial, FR-Train and FERMI with the same two sampling changes that were applied to the CMI penalty.

paperrepro/revised/cmi_estimation.py changes only how the CMI penalty's dependence estimate is formed: on more rows
(est) or on a stratified sample with at least m rows per occupied label-group cell (strat). The cross-entropy term
stays on the 2,048-row minibatch and the number of optimizer steps is unchanged. This module applies the same two
changes to the dependence estimate of each baseline, and nothing else:

  method       dependence estimate          est_mode = "est" (M rows)              est_mode = "strat" (>= m per cell)
  Adversarial  discriminator D(h) -> Z      D is trained on the minibatch plus     D and the predictor's adversarial term
  FR-Train     discriminator D(U, Y) -> Z     M - B extra rows each step; the        use the minibatch plus top-up rows,
                                              predictor's adversarial term is on     each row weighted by
                                              the minibatch rows (the extra rows     P_train(y, z) / n_cell (top-up rows
                                              carry no predictor gradient)           carry gradient)
  FERMI        batch averages P(U|y),        the averages are formed on M rows;     the averages use the same weighted
               P(U, Z|y) in the min-max       W's update uses all M rows; the        stratified sample (top-up rows carry
               objective, and its W            predictor gradient is that of the      gradient)
                                              2,048-row term (as for CMI's est arm)

est_mode = "batch" is the original code path: train_adversarial_est(kind="adv") reproduces
paperrepro._orig_acs.train_adversarial_alt, kind="fr" reproduces train_fr, and train_fermi_est reproduces
faithful_baselines.train_fermi_released exactly. Extra and top-up rows come from a separate NumPy stream and are passed
through the backbone inside torch.random.fork_rng, so the original dropout stream is unchanged; at a zero multiplier
every mode reproduces the original fit. For a uniform minibatch the stratified weights of well-populated cells are
about 1/B, so the scale of each term matches the original. FERMI's objective is linear in the batch averages for a
fixed W, so its minibatch estimate is already unbiased; the larger or stratified sample only lowers its variance.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Sampler:
    """Extra (uniform) and top-up (stratified) rows, from a NumPy stream separate from torch's."""

    def __init__(self, ynp, znp, K, G, seed, dev):
        self.rng = np.random.default_rng(seed + 7919)
        self.N, self.K, self.G, self.dev = len(ynp), K, G, dev
        self.cell = ynp * G + znp
        self.cell_rows = [np.flatnonzero(self.cell == c) for c in range(K * G)]
        self.occupied = np.array([len(r) > 0 for r in self.cell_rows])
        self.p_cell = np.bincount(self.cell, minlength=K * G) / self.N

    def extra(self, n_extra):
        return torch.as_tensor(self.rng.choice(self.N, size=min(max(n_extra, 0), self.N), replace=False), device=self.dev)

    def topup(self, idx, m):
        """Top-up rows and the stratified weight of every minibatch and top-up row (weights sum to 1)."""
        ib = idx.cpu().numpy()
        bc = np.bincount(self.cell[ib], minlength=self.K * self.G)
        need = np.where(self.occupied, np.maximum(m - bc, 0), 0)
        top = [self.rng.choice(self.cell_rows[c], size=need[c], replace=True) for c in np.flatnonzero(need)]
        top = np.concatenate(top) if top else np.zeros(0, dtype=np.int64)
        n_c = np.maximum(bc + need, 1)
        w_cell = self.p_cell / n_c
        w = np.concatenate([w_cell[self.cell[ib]], w_cell[self.cell[top]]])
        return torch.as_tensor(top, device=self.dev), torch.tensor(w, dtype=torch.float32, device=self.dev)


def _wce(logits, target, w):
    return (w * F.cross_entropy(logits, target, reduction="none")).sum()


class _LabelConditionedHead(nn.Module):
    """D(h, y): logits W_y h + b_y for Z, one linear map per label class. Input: [h, one-hot(y)]."""

    def __init__(self, hdim, K, G):
        super().__init__()
        self.hdim, self.K, self.G = hdim, K, G
        self.lin = nn.Linear(hdim, K * G)

    def forward(self, x):
        h, yo = x[:, :self.hdim], x[:, self.hdim:]
        out = self.lin(h).view(-1, self.K, self.G)
        return (out * yo.unsqueeze(-1)).sum(1)              # select the block of each row's label


def train_adversarial_est(A, X, y, z, *, kind: str, lam: float, epochs: int = 60, batch_size: int = 2048,
                          lr_pred: float = 1e-3, lr_adv: float = 1e-3, kD: int = 3, seed: int = 42,
                          use_sensitive_input: bool = True, est_mode: str = "batch", est_size: int | None = None,
                          min_per_cell: int = 32):
    """kind = "adv" (A.train_adversarial_alt: D on the representation h), "fr" (A.train_fr: D on (U, Y)), or
    "advsep" (the separation version of "adv": D(h, Y) -> Z, one linear discriminator on h per label class, so the
    adversary is maximally confused only when h is independent of Z given Y)."""
    if kind not in ("adv", "fr", "advsep") or est_mode not in ("batch", "est", "strat"):
        raise ValueError((kind, est_mode))
    K, G, dev = A.N_CLASSES, A.N_GROUPS, A.device
    A.set_seed(seed)
    X_in = A._append_sensitive(X, z) if use_sensitive_input else np.asarray(X)
    Xt = torch.tensor(X_in, dtype=torch.float32, device=dev)
    ynp, znp = np.asarray(y).ravel().astype(np.int64), np.asarray(z).ravel().astype(np.int64)
    yt, zt = torch.tensor(ynp, dtype=torch.long, device=dev), torch.tensor(znp, dtype=torch.long, device=dev)

    if kind == "advsep":
        class Net(nn.Module):
            def __init__(self, d_in):
                super().__init__()
                self.backbone = A.build_backbone(d_in)
                hdim = self.backbone.logits.in_features
                # consume the random draws of the original adversary (Linear(hdim, G)), then initialize the
                # label-conditioned head without touching the random stream: the predictor's initialization,
                # dropout masks and minibatch order are then exactly those of the original Adversarial-style fit
                nn.Linear(hdim, G)
                with torch.random.fork_rng(devices=[]):
                    self.adv = _LabelConditionedHead(hdim, K, G).to(dev)

            def d_in(self, logits, h, yl):
                return torch.cat([h, F.one_hot(yl, num_classes=K).float()], dim=1)
    elif kind == "adv":
        class Net(nn.Module):                      # same construction order as A.train_adversarial_alt
            def __init__(self, d_in):
                super().__init__()
                self.backbone = A.build_backbone(d_in)
                self.adv = nn.Linear(self.backbone.logits.in_features, G).to(dev)

            def d_in(self, logits, h, yl):
                return h
    else:
        class Net(nn.Module):                      # same construction order as A.train_fr
            def __init__(self, d_in):
                super().__init__()
                self.backbone = A.build_backbone(d_in)
                self.adv = nn.Sequential(nn.Linear(2 * K, 64), nn.ReLU(), nn.Linear(64, G)).to(dev)

            def d_in(self, logits, h, yl):
                return torch.cat([F.softmax(logits, dim=1), F.one_hot(yl, num_classes=K).float()], dim=1)

    net = Net(X_in.shape[1]).to(dev)
    opt_pred = torch.optim.Adam(net.backbone.parameters(), lr=lr_pred)
    opt_adv = torch.optim.Adam(net.adv.parameters(), lr=lr_adv)
    ceY, ceZ = nn.CrossEntropyLoss(), nn.CrossEntropyLoss()
    S = _Sampler(ynp, znp, K, G, seed, dev)
    net.train()
    N = Xt.size(0)
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            use_extra = est_mode != "batch" and lam != 0
            if use_extra:
                if est_mode == "est":
                    rows, w = S.extra(int(est_size) - len(idx)), None
                else:
                    rows, w = S.topup(idx, min_per_cell)
                with torch.no_grad(), torch.random.fork_rng(devices=[]):
                    le, he = net.backbone(Xt[rows])
                    din_extra = net.d_in(le, he, yt[rows])
            # 1. discriminator
            for p in net.backbone.parameters():
                p.requires_grad = False
            for p in net.adv.parameters():
                p.requires_grad = True
            for _ in range(kD):
                with torch.no_grad():
                    lb, hb = net.backbone(xb)
                    din = net.d_in(lb, hb, yb)
                if not use_extra:
                    loss_D = ceZ(net.adv(din), zb)
                elif est_mode == "est":
                    loss_D = ceZ(net.adv(torch.cat([din, din_extra])), torch.cat([zb, zt[rows]]))
                else:
                    loss_D = _wce(net.adv(torch.cat([din, din_extra])), torch.cat([zb, zt[rows]]), w)
                opt_adv.zero_grad()
                loss_D.backward()
                opt_adv.step()
            # 2. predictor against D
            for p in net.backbone.parameters():
                p.requires_grad = True
            for p in net.adv.parameters():
                p.requires_grad = False
            logits, hb = net.backbone(xb)
            y_loss = ceY(logits, yb)
            if use_extra and est_mode == "strat":
                with torch.random.fork_rng(devices=[]):
                    lt, ht = net.backbone(Xt[rows])        # top-up rows carry predictor gradient
                adv_loss = _wce(net.adv(torch.cat([net.d_in(logits, hb, yb), net.d_in(lt, ht, yt[rows])])),
                                torch.cat([zb, zt[rows]]), w)
            else:
                adv_loss = ceZ(net.adv(net.d_in(logits, hb, yb)), zb)
            loss_P = -adv_loss if np.isinf(lam) else y_loss - float(lam) * adv_loss
            opt_pred.zero_grad()
            loss_P.backward()
            opt_pred.step()
    wrap = A.TorchWrap(net.backbone, concatZ=use_sensitive_input)
    wrap.est_info = {"kind": kind, "est_mode": est_mode, "est_size": est_size, "min_per_cell": min_per_cell,
                     "batch_size": batch_size, "epochs": epochs, "kD": kD}
    return wrap


def _ermi_weighted(p, yl, zl, w, W, Py, Dz):
    """methods_added.conditional_ermi_objective with row weights w (summing to 1) instead of 1/len(p)."""
    K, G, _ = W.shape
    yo, zo = F.one_hot(yl, K).to(p.dtype), F.one_hot(zl, G).to(p.dtype)
    den = Py.clamp_min(torch.finfo(p.dtype).tiny)
    Pu = torch.einsum("b,by,bu->yu", w, yo, p) / den[:, None]
    Puz = torch.einsum("b,by,bu,bz->yuz", w, yo, p, zo) / den[:, None, None]
    quad = torch.einsum("ygu,yu,ygu->y", W, Pu, W)
    lin = torch.einsum("ygu,yug,yg->y", W, Puz, Dz)
    return (Py * (-quad + 2.0 * lin - 1.0)).sum()


def train_fermi_est(M, X, y, z, *, lam: float, K: int, G: int, append, epochs: int = 60, lr: float = 1e-3,
                    batch_size: int = 2048, seed: int = 42, est_mode: str = "batch", est_size: int | None = None,
                    min_per_cell: int = 32):
    from .methods_added import conditional_ermi_objective
    if lam < 0 or not np.isfinite(lam) or est_mode not in ("batch", "est", "strat"):
        raise ValueError((lam, est_mode))
    M.set_seed(seed)                               # identical set-up to faithful_baselines.train_fermi_released
    dev = M.device
    X_in = np.asarray(append(X, z))
    Xt = torch.tensor(X_in, dtype=torch.float32, device=dev)
    ynp, znp = np.asarray(y).ravel().astype(np.int64), np.asarray(z).ravel().astype(np.int64)
    yt, zt = torch.tensor(ynp, device=dev), torch.tensor(znp, device=dev)
    Cnt = np.zeros((K, G)); np.add.at(Cnt, (ynp, znp), 1.0)
    Py = torch.tensor(Cnt.sum(1) / Cnt.sum(), dtype=torch.float32, device=dev)
    Pz_y = Cnt / np.maximum(Cnt.sum(1, keepdims=True), 1)
    Dz = torch.tensor(np.where(Pz_y > 0, 1.0 / np.sqrt(np.maximum(Pz_y, 1e-12)), 0.0), dtype=torch.float32, device=dev)
    net = M.build_backbone(X_in.shape[1]).to(dev)
    W = torch.zeros(K, G, K, device=dev, requires_grad=True)
    opt = torch.optim.Adam(list(net.parameters()) + [W], lr=lr)
    ce = nn.CrossEntropyLoss()
    S = _Sampler(ynp, znp, K, G, seed, dev)
    net.train()
    N = Xt.size(0)
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            logits, _ = net(Xt[idx])
            loss = ce(logits, yt[idx])
            if lam > 0:
                p = F.softmax(logits, 1)
                if est_mode == "batch":
                    reg = conditional_ermi_objective(p, yt[idx], zt[idx], W, Py, Dz)
                elif est_mode == "est":
                    rows = S.extra(int(est_size) - len(idx))
                    with torch.no_grad(), torch.random.fork_rng(devices=[]):
                        pe = F.softmax(net(Xt[rows])[0], 1)
                    Mrows, B = len(idx) + len(rows), len(idx)
                    # value of the M-row averages (W's update uses all M rows); predictor gradient of the B-row term
                    p_eff = p.detach() + (Mrows / B) * (p - p.detach())
                    w = torch.full((Mrows,), 1.0 / Mrows, device=dev)
                    reg = _ermi_weighted(torch.cat([p_eff, pe]), torch.cat([yt[idx], yt[rows]]),
                                         torch.cat([zt[idx], zt[rows]]), w, W, Py, Dz)
                else:
                    rows, w = S.topup(idx, min_per_cell)
                    with torch.random.fork_rng(devices=[]):
                        pt = F.softmax(net(Xt[rows])[0], 1)
                    reg = _ermi_weighted(torch.cat([p, pt]), torch.cat([yt[idx], yt[rows]]),
                                         torch.cat([zt[idx], zt[rows]]), w, W, Py, Dz)
                loss = loss + float(lam) * reg
            opt.zero_grad()
            loss.backward()
            if W.grad is not None:
                W.grad.neg_()
            opt.step()
    net.eval()
    wrap = M.TorchWrap(net, concatZ=True)
    wrap.est_info = {"est_mode": est_mode, "est_size": est_size, "min_per_cell": min_per_cell,
                     "batch_size": batch_size, "epochs": epochs}
    return wrap
