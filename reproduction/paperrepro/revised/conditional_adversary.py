"""Adversarial-style baseline with a separation (equalized-odds) adversary.

The original Adversarial-style baseline (paperrepro._orig_binary.train_adversarial_alt and
paperrepro._orig_acs.train_adversarial_alt) trains a discriminator D(h) -> Z on the representation h alone. Its
objective is maximized when h carries no information about Z at all, i.e. h independent of Z, which is a
statistical-parity target and also removes the part of h that predicts Y through its association with Z.
Separation asks for h independent of Z given Y. The corrected adversary therefore conditions on the label, as the
equalized-odds adversaries of Zhang et al. (2018) and Madras et al. (2018) do: D(h, Y) -> Z with one linear map
per label class, logit_Z = W_y h + b_y. Its loss is maximal exactly when h is independent of Z within every label
class, which implies Y_hat independent of Z given Y for any prediction computed from h.

Everything else is the original method: the backbone, the [Z|X] input, the cross-entropy / BCE losses, the
predictor objective CE(Y) - lambda * CE_D(Z), three discriminator steps per minibatch, Adam with learning rate 1e-3
for both players, the batch size, epochs, seeds and multiplier grids. The original adversary's parameters are drawn
and discarded before the new head is initialized under torch.random.fork_rng, so the predictor's initialization,
dropout masks and minibatch order are identical to the original fit; at lambda = 0 the predictor is the original
lambda = 0 model exactly.

    train_adversarial_sep_binary(B, ...)   binary tasks (B = paperrepro._orig_binary)
    train_adversarial_sep_acs(A, ...)      ACS tasks (A = paperrepro._orig_acs); this is
                                           baseline_estimation.train_adversarial_est(kind="advsep"), so the
                                           sampling-ablation arms share the code path
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class _BinaryLabelHead(nn.Module):
    """D(h, y) for binary Z: logit = w_y . h + b_y, y in {0, 1}."""

    def __init__(self, hdim, K=2):
        super().__init__()
        self.lin = nn.Linear(hdim, K)

    def forward(self, h, y):
        return self.lin(h).gather(1, y.view(-1, 1))


def train_adversarial_sep_binary(B, X, y, z, lam: float = 0.5, epochs: int = 60, batch_size: int = 256,
                                 lr_pred: float = 1e-3, lr_adv: float = 1e-3, kD: int = 3, seed: int = 42,
                                 use_sensitive_input: bool = True):
    B.set_seed(seed)
    X_in = np.hstack([np.asarray(z).reshape(-1, 1), X]) if use_sensitive_input else X
    dev = B.device
    Xt = torch.tensor(X_in, dtype=torch.float32, device=dev)
    yt = torch.tensor(np.asarray(y).ravel(), dtype=torch.long, device=dev)
    zt = torch.tensor(np.asarray(z).ravel(), dtype=torch.float32, device=dev).view(-1, 1)

    class AdvSepNet(nn.Module):
        def __init__(self, d_in):
            super().__init__()
            self.backbone = B.build_backbone(d_in)
            hdim = self.backbone.logits.in_features
            nn.Linear(hdim, 1)                        # the original adversary's draws (discarded)
            with torch.random.fork_rng(devices=[]):
                self.adv = _BinaryLabelHead(hdim).to(dev)

    net = AdvSepNet(X_in.shape[1]).to(dev)
    opt_pred = optim.Adam(net.backbone.parameters(), lr=lr_pred)
    opt_adv = optim.Adam(net.adv.parameters(), lr=lr_adv)
    ceY, bceZ = nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss()
    net.train()
    N = Xt.size(0)
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            for p in net.backbone.parameters():
                p.requires_grad = False
            for p in net.adv.parameters():
                p.requires_grad = True
            for _ in range(kD):
                with torch.no_grad():
                    _, h_b = net.backbone(xb)
                loss_D = bceZ(net.adv(h_b, yb), zb)
                opt_adv.zero_grad()
                loss_D.backward()
                opt_adv.step()
            for p in net.backbone.parameters():
                p.requires_grad = True
            for p in net.adv.parameters():
                p.requires_grad = False
            logits, h_b = net.backbone(xb)
            adv_loss = bceZ(net.adv(h_b, yb), zb)
            loss_P = -adv_loss if np.isinf(lam) else ceY(logits, yb) - float(lam) * adv_loss
            opt_pred.zero_grad()
            loss_P.backward()
            opt_pred.step()
    wrap = B.TorchWrap(net.backbone, concatZ=use_sensitive_input)
    wrap.fix_info = {"variant": "Adversarial-style, separation adversary D(h, Y) -> Z (one linear map per label)"}
    return wrap


def train_adversarial_sep_acs(A, X, y, z, *, lam: float, epochs: int = 60, batch_size: int = 2048,
                              lr_pred: float = 1e-3, lr_adv: float = 1e-3, kD: int = 3, seed: int = 42,
                              use_sensitive_input: bool = True, **sampling):
    from .baseline_estimation import train_adversarial_est
    return train_adversarial_est(A, X, y, z, kind="advsep", lam=lam, epochs=epochs, batch_size=batch_size,
                                 lr_pred=lr_pred, lr_adv=lr_adv, kD=kD, seed=seed,
                                 use_sensitive_input=use_sensitive_input, **sampling)
