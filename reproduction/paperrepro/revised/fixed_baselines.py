"""Corrected baseline trainers from the reviewer-revision audit (new code; the frozen trainers are untouched).

1. train_frtrain_reweighted_detached
   sepfair.faithful.train_frtrain_reweighted kept the gradient through the model probabilities in the
   generator's robustness term. The robustness discriminator separates clean (X, Z, one-hot Y) from
   (X, Z, p_theta), so that gradient rewards one-hot (saturated) probabilities; on Adult at lambda_f = 0.89,
   99% of test rows reached max probability >= 0.99. The authors' released clean notebook builds the
   discriminator input from gen_y.detach(), so the robustness discriminator acts only through the example
   weights. This copy is identical except for that one detach (marked below).

2. train_fairdro_author_xonly
   The FairDRO author-code port with the authors' input convention: the released data handlers delete the
   sensitive attribute from the features (np.delete(features, sen_attr_idx)). With Z as an input, the signed
   chi-square weights (negative for the better-off group once rho > 1/2 with two groups) let the network raise
   that group's loss through Z, so CMI increased with rho.

3. train_fermi_erm_recipe
   FERMI's conditional ERMI penalty added to the ERM-Deep training recipe (Adam with weight decay 1e-4,
   gradient-normalized cross-entropy, the same seed and minibatch stream). At lambda = 0 no ERMI machinery runs,
   so the fit is exactly the ERM-Deep ([Z|X]) model; the original FERMI reimplementation used plain
   cross-entropy without weight decay and drew extra random numbers, so its lambda = 0 point was a different
   model. For lambda > 0 the W player takes kw ascent steps on the detached probabilities of the current
   minibatch, then the network takes one descent step on (CE + lambda * ERMI) / ||dCE/dh||: FERMI's objective
   with ERM-Deep's detached gradient-norm step normalization, so lambda keeps FERMI's meaning.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import autograd

from sepfair.models import TrainConfig, _prep, _batches, _finish, set_seed, make_input
from sepfair.faithful import frtrain_robustness_weights
from .methods_added import conditional_ermi_objective
from . import author_baselines as AB


# ----------------------------------------------------------------------------------------------
# 1. FR-Train EO+robust, released-notebook detach
# ----------------------------------------------------------------------------------------------
def train_frtrain_reweighted_detached(X, y, z, K, G, cfg: TrainConfig, *, lam_f: float = 0.5,
                                      lam_r: float = 0.1, clean_frac: float = 0.1,
                                      conditional: bool = True, warmup_epochs: int | None = None, **_):
    if not (0 <= lam_f and 0 <= lam_r and lam_f + lam_r < 1):
        raise ValueError("Require lam_f >= 0, lam_r >= 0, and lam_f + lam_r < 1")
    if not 0 < clean_frac < 1:
        raise ValueError("clean_frac must be between zero and one")
    set_seed(cfg.seed)
    Xn = np.asarray(X, np.float32)
    yn, zn = np.asarray(y).ravel().astype(int), np.asarray(z).ravel().astype(int)
    if len(yn) < 4:
        raise ValueError("FR-Train needs at least four training examples for a clean holdout")
    from sklearn.model_selection import train_test_split
    n_clean = min(max(int(np.ceil(clean_frac * len(yn))), 2), len(yn) - 2)
    strata = yn * G + zn
    _, counts = np.unique(strata, return_counts=True)
    stratify = strata if counts.min() >= 2 and min(n_clean, len(yn)-n_clean) >= len(counts) else None
    tr, cl = train_test_split(np.arange(len(yn)), test_size=n_clean, random_state=cfg.seed, stratify=stratify)
    dev, use_z, Xt, yt, zt, net = _prep(Xn[tr], yn[tr], zn[tr], K, G, cfg)
    Xc = torch.from_numpy(make_input(Xn[cl], zn[cl], G, use_z)).to(dev)
    yc = torch.from_numpy(yn[cl]).long().to(dev)
    zc = torch.from_numpy(zn[cl]).long().to(dev)
    rt = torch.cat([Xt, F.one_hot(zt, G).float()], 1) if not use_z else Xt
    rc = torch.cat([Xc, F.one_hot(zc, G).float()], 1) if not use_z else Xc
    df_dim = 2 * K if conditional else K
    DF = nn.Sequential(nn.Linear(df_dim, cfg.disc_hidden), nn.ReLU(), nn.Linear(cfg.disc_hidden, G)).to(dev)
    DR = nn.Sequential(nn.Linear(rt.shape[1] + K, cfg.disc_hidden), nn.ReLU(), nn.Linear(cfg.disc_hidden, 1)).to(dev)
    opt_g = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    opt_f = torch.optim.Adam(DF.parameters(), lr=cfg.lr_adv)
    opt_r = torch.optim.Adam(DR.parameters(), lr=cfg.lr_adv)
    warmup = max(0, cfg.epochs // 8) if warmup_epochs is None else int(warmup_epochs)
    weights = torch.ones(len(yt), device=dev)
    previous_g, previous_r = 1.0, 1.0
    t0 = time.time()

    def fair_input(p, yb):
        return torch.cat([p, F.one_hot(yb, K).float()], 1) if conditional else p

    net.train()
    for epoch in range(cfg.epochs):
        if epoch >= warmup:
            net.eval()
            with torch.no_grad():
                for start in range(0, len(yt), cfg.batch_size):
                    end = start + cfg.batch_size
                    p = F.softmax(net(Xt[start:end])[0], 1)
                    clean_p = torch.sigmoid(DR(torch.cat([rt[start:end], p], 1))).ravel()
                    weights[start:end] = frtrain_robustness_weights(clean_p, previous_g, previous_r)
            net.train()
        gs, rs = [], []
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            logits, _ = net(Xt[idx])
            p = F.softmax(logits, 1)
            with torch.no_grad():
                ci = torch.randint(0, len(yc), (len(idx),), device=dev)
            lf = F.cross_entropy(DF(fair_input(p.detach(), yt[idx])), zt[idx])
            opt_f.zero_grad(); lf.backward(); opt_f.step()
            real = DR(torch.cat([rc[ci], F.one_hot(yc[ci], K).float()], 1))
            fake = DR(torch.cat([rt[idx], p.detach()], 1))
            lr_disc = 0.5 * (F.binary_cross_entropy_with_logits(real, torch.ones_like(real)) +
                             F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake)))
            opt_r.zero_grad(); lr_disc.backward(); opt_r.step()
            for parameter in list(DF.parameters()) + list(DR.parameters()):
                parameter.requires_grad_(False)
            ce_i = F.cross_entropy(logits, yt[idx], reduction="none")
            if epoch < warmup:
                loss = ce_i.mean()
            else:
                fair_i = F.cross_entropy(DF(fair_input(p, yt[idx])), zt[idx], reduction="none")
                fake = DR(torch.cat([rt[idx], p.detach()], 1))   # <-- the fix: released notebook detaches gen_y
                robust_loss = F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))
                loss = (1-lam_f-lam_r) * (ce_i * weights[idx]).mean() - \
                    lam_f * (fair_i * weights[idx]).mean() - lam_r * robust_loss
            opt_g.zero_grad(); loss.backward(); opt_g.step()
            for parameter in list(DF.parameters()) + list(DR.parameters()):
                parameter.requires_grad_(True)
            gs.append(float(loss.detach())); rs.append(float(lr_disc.detach()))
        previous_g, previous_r = float(np.mean(gs)), float(np.mean(rs))
    p_all = []
    net.eval()
    with torch.no_grad():
        for start in range(0, len(yt), cfg.batch_size):
            p_all.append(F.softmax(net(Xt[start:start + cfg.batch_size])[0], 1).max(1).values)
    net.train()
    info = {"variant": "FR-Train EO+robust adaptation (released-notebook detach)" if conditional
            else "FR-Train SP+robust adaptation (released-notebook detach)",
            "implementation_version": "reweighted-detached-v1", "conditional_fairness_discriminator": conditional,
            "robustness_discriminator": True, "robustness_reweighting": True,
            "robustness_generator_gradient": "detached (as gen_y.detach() in the released clean notebook)",
            "clean_source": "training-only random holdout; assumed clean", "n_clean": len(cl),
            "n_classifier_train": len(tr), "warmup_epochs": warmup, "reweight_every_epochs": 1,
            "weight_min": float(weights.min()), "weight_max": float(weights.max()), "lam_r": float(lam_r),
            "train_share_max_prob_ge_0.99": float((torch.cat(p_all) >= 0.99).float().mean()),
            "source_url": "https://github.com/yuji-roh/fr-train",
            "source_commit": "7165502d62cacf75df3a40b760809c10865ecacc"}
    return _finish(net, G, use_z, dev, cfg, t0, info)


# ----------------------------------------------------------------------------------------------
# 2. FairDRO author-code port with X-only input
# ----------------------------------------------------------------------------------------------
def train_fairdro_author_xonly(M, X, y, z, *, lam, K, G, epochs=60, lr=1e-3, batch_size=256, seed=42):
    xonly = lambda X_, z_: np.asarray(X_, dtype=np.float32)
    wrap = AB.train_author_fairdro(M, X, y, z, lam=lam, K=K, G=G, append=xonly, epochs=epochs,
                                   lr=lr, batch_size=batch_size, seed=seed)
    wrap.concatZ = False                       # deployment uses X only, like the released data handlers
    info = dict(getattr(wrap, "author_info", {}))
    info.update({"input": "X only (released data handlers delete the sensitive attribute from the features)",
                 "classifier_uses_sensitive_attribute": False})
    info["controlled_changes"] = [c for c in info.get("controlled_changes", []) if "input convention" not in c] + \
        ["shared backbone; authors' X-only input convention"]
    wrap.author_info = info
    return wrap


# ----------------------------------------------------------------------------------------------
# 3. FERMI on the ERM-Deep recipe
# ----------------------------------------------------------------------------------------------
def train_fermi_erm_recipe(M, X, y, z, *, lam: float, K: int, G: int, append, epochs: int = 60,
                           lr: float = 1e-3, batch_size: int = 256, seed: int = 42,
                           weight_decay: float = 1e-4, lr_w: float = 0.1, kw: int = 1):
    if lam < 0 or not np.isfinite(lam) or kw < 1:
        raise ValueError("FERMI requires a finite nonnegative multiplier and at least one W step")
    M.set_seed(seed)                                   # same call order as M.train_base_erm
    dev = M.device
    X_in = np.asarray(append(X, z))
    Xt = torch.tensor(X_in, dtype=torch.float32, device=dev)
    ynp = np.asarray(y).ravel().astype(np.int64)
    znp = np.asarray(z).ravel().astype(np.int64)
    yt = torch.tensor(ynp, dtype=torch.long, device=dev)
    zt = torch.tensor(znp, dtype=torch.long, device=dev)
    net = M.build_backbone(X_in.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    ce = nn.CrossEntropyLoss()
    eps = 1e-6
    use_fermi = lam > 0
    if use_fermi:
        Cnt = np.zeros((K, G)); np.add.at(Cnt, (ynp, znp), 1.0)
        Py_t = torch.tensor(Cnt.sum(1) / Cnt.sum(), dtype=torch.float32, device=dev)
        Pz_y = Cnt / np.maximum(Cnt.sum(1, keepdims=True), 1)
        Dz = torch.tensor(np.where(Pz_y > 0, 1.0 / np.sqrt(np.maximum(Pz_y, 1e-12)), 0.0),
                          dtype=torch.float32, device=dev)
        W = torch.zeros(K, G, K, device=dev, requires_grad=True)
        with torch.no_grad():   # closed-form initialisation on the first rows (no random draw, eval mode)
            net.eval()
            n0 = min(len(Xt), 8192)
            p0 = F.softmax(net(Xt[:n0])[0], 1)
            net.train()
            yo, zo = F.one_hot(yt[:n0], K).float(), F.one_hot(zt[:n0], G).float()
            Pu0 = torch.einsum("by,bu->yu", yo, p0) / n0 / (Py_t[:, None] + 1e-12)
            Puz0 = torch.einsum("by,bu,bz->yuz", yo, p0, zo) / n0 / (Py_t[:, None, None] + 1e-12)
            W.copy_(torch.einsum("yg,yug,yu->ygu", Dz, Puz0, 1.0 / (Pu0 + 1e-8)))
        optW = torch.optim.SGD([W], lr=lr_w)
    net.train()
    N = Xt.size(0)
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            logits, h = net(Xt[idx])
            L_ce = ce(logits, yt[idx])
            g_ce = autograd.grad(L_ce, h, retain_graph=True)[0]
            scale = g_ce.norm(dim=1).mean().detach() + eps             # ERM-Deep's step normalization
            objective = L_ce
            if use_fermi:
                p = F.softmax(logits, 1)
                for _ in range(kw):                                   # W ascent on the detached probabilities
                    val = conditional_ermi_objective(p.detach(), yt[idx], zt[idx], W, Py_t, Dz)
                    optW.zero_grad(); (-val).backward(); optW.step()
                objective = L_ce + float(lam) * conditional_ermi_objective(p, yt[idx], zt[idx], W, Py_t, Dz)
                W.grad = None
            loss = objective / scale        # FERMI's CE + lambda*ERMI with ERM-Deep's adaptive step size
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    wrap = M.TorchWrap(net, concatZ=True)
    wrap.fix_info = {"variant": "FERMI conditional ERMI on the ERM-Deep recipe",
                     "weight_decay": weight_decay, "objective": "(CE + lambda*ERMI) / ||dCE/dh|| (ERM-Deep step normalization)",
                     "lambda0_equals_erm": True, "lr_w": lr_w, "kw": kw}
    return wrap
