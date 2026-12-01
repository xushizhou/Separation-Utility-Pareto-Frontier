"""
Paper-based baseline implementations and explicitly identified adaptations. These are not
interchangeable with the authors' implementations. In particular, the FR-Train extension below
uses our multiclass backbone and matched budget, and InfoFair omits its density-ratio estimator:
  * FR-Train            github.com/yuji-roh/fr-train            (Roh et al., ICML 2020)
  * FairDRO             github.com/sangwon-jung94/FairDRO       (Jung et al. ICLR 2023 / Park et al. NN 2025)
  * InfoFair            github.com/jiank2/InfoFair              (Kang et al., IEEE BigData 2022)
Also: Zhang et al. (2018) adversarial debiasing with the gradient-projection update (the
reference code in fair_dummies/others omits the projection term).

All use the shared MLP backbone and training budget of sepfair.models, Z as an input like the
paper's other in-processing methods ([Z|X]), and return (Predictor, info).
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import (TrainConfig, _prep, _batches, _finish, set_seed, get_device, MLP, make_input,
                     Predictor)


# ----------------------------------------------------------------------------
# Zhang, Lemoine & Mitchell (2018): adversarial debiasing for equalized odds, with projection
# ----------------------------------------------------------------------------
def train_zhang_projection(X, y, z, K, G, cfg: TrainConfig, *, alpha: float = 1.0, **_):
    """
    Adversary A predicts Z from (p, p * onehot(Y)) -- the equalized-odds variant (A sees the label).
    Predictor update (Zhang et al., Eq. 1):  g_P - proj_{g_A} g_P - alpha * g_A,
    where g_P = d L_P / d theta and g_A = d L_A / d theta (L_A = adversary's cross-entropy).
    """
    set_seed(cfg.seed)
    dev, use_z, Xt, yt, zt, net = _prep(X, y, z, K, G, cfg)
    adv = nn.Linear(2 * K, G).to(dev)
    opt_p = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    opt_a = torch.optim.Adam(adv.parameters(), lr=cfg.lr_adv)
    params = [p for p in net.parameters()]
    t0 = time.time()
    net.train()
    for _ in range(cfg.epochs):
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            logits, _ = net(xb)
            p = F.softmax(logits, 1)
            a_in = torch.cat([p, p * F.one_hot(yb, K).float()], 1)
            # adversary step
            la = F.cross_entropy(adv(a_in.detach()), zb)
            opt_a.zero_grad(); la.backward(); opt_a.step()
            # predictor step with projection
            lp = F.cross_entropy(logits, yb)
            la_p = F.cross_entropy(adv(a_in), zb)
            gP = torch.autograd.grad(lp, params, retain_graph=True)
            gA = torch.autograd.grad(la_p, params, allow_unused=True)
            gA = [torch.zeros_like(q) if g is None else g for g, q in zip(gA, params)]
            flatA = torch.cat([g.reshape(-1) for g in gA])
            flatP = torch.cat([g.reshape(-1) for g in gP])
            coef = (flatP @ flatA) / (flatA @ flatA + 1e-12)
            opt_p.zero_grad()
            for q, g_p, g_a in zip(params, gP, gA):
                q.grad = g_p - coef * g_a - float(alpha) * g_a
            opt_p.step()
    return _finish(net, G, use_z, dev, cfg, t0, {"variant": "Zhang et al. 2018 with projection"})


# ----------------------------------------------------------------------------
# FR-Train (Roh et al. 2020), paper-based: fairness + robustness discriminators, clean val set
# ----------------------------------------------------------------------------
def train_frtrain_full(X, y, z, K, G, cfg: TrainConfig, *, lam_f: float = 0.5, lam_r: float = 0.1,
                       clean_frac: float = 0.1, **_):
    """
    Generator G (classifier) vs
      D_F: predicts Z from (p, onehot(Y))   -- FR-Train's fairness discriminator for equalized odds
      D_R: tells clean validation pairs (x, onehot(y)) from training pairs (x, p)   -- robustness
    Generator loss: (1 - lam_f - lam_r) CE - lam_f * BCE/CE(D_F) + lam_r * L_R(fool D_R);
    lam_r = 0.1 and lam_f in [0.2, 0.85] as in the official clean-mode notebook.  A `clean_frac`
    share of the training split serves as the clean validation set.  The official code's example
    re-weighting by D_R is not reproduced (not documented in the main text).
    """
    set_seed(cfg.seed)
    dev = get_device(cfg.device)
    Xn, yn, zn = np.asarray(X, np.float32), np.asarray(y).ravel(), np.asarray(z).ravel()
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(len(yn)); n_c = max(int(clean_frac * len(yn)), 16)
    cl, tr = perm[:n_c], perm[n_c:]
    dev, use_z, Xt, yt, zt, net = _prep(Xn[tr], yn[tr], zn[tr], K, G, cfg)
    Xc = torch.from_numpy(make_input(Xn[cl], zn[cl], G, use_z)).to(dev)
    yc = torch.from_numpy(yn[cl].astype(np.int64)).to(dev)
    d_in = Xt.shape[1]
    DF = nn.Sequential(nn.Linear(2 * K, cfg.disc_hidden), nn.ReLU(), nn.Linear(cfg.disc_hidden, G)).to(dev)
    DR = nn.Sequential(nn.Linear(d_in + K, cfg.disc_hidden), nn.ReLU(), nn.Linear(cfg.disc_hidden, 1)).to(dev)
    opt_g = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    opt_f = torch.optim.Adam(DF.parameters(), lr=cfg.lr_adv)
    opt_r = torch.optim.Adam(DR.parameters(), lr=cfg.lr_adv)
    bce = nn.BCEWithLogitsLoss()
    w_u = max(1.0 - lam_f - lam_r, 0.0)
    t0 = time.time()
    net.train()
    for _ in range(cfg.epochs):
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            ci = torch.randint(0, len(yc), (len(idx),), device=dev)
            xc_b, yc_b = Xc[ci], F.one_hot(yc[ci], K).float()
            # discriminators
            with torch.no_grad():
                p_det = F.softmax(net(xb)[0], 1)
            lf = F.cross_entropy(DF(torch.cat([p_det, F.one_hot(yb, K).float()], 1)), zb)
            opt_f.zero_grad(); lf.backward(); opt_f.step()
            real = DR(torch.cat([xc_b, yc_b], 1)); fake = DR(torch.cat([xb, p_det], 1))
            lr_ = bce(real, torch.ones_like(real)) + bce(fake, torch.zeros_like(fake))
            opt_r.zero_grad(); lr_.backward(); opt_r.step()
            # generator
            logits, _ = net(xb); p = F.softmax(logits, 1)
            ce = F.cross_entropy(logits, yb)
            l_fair = F.cross_entropy(DF(torch.cat([p, F.one_hot(yb, K).float()], 1)), zb)
            fake = DR(torch.cat([xb, p], 1))
            l_rob = bce(fake, torch.ones_like(fake))           # make training predictions look clean
            loss = w_u * ce - float(lam_f) * l_fair + float(lam_r) * l_rob
            opt_g.zero_grad(); loss.backward(); opt_g.step()
    return _finish(net, G, use_z, dev, cfg, t0, {"variant": "FR-Train (paper-based, D_F + D_R)"})


def frtrain_robustness_weights(clean_probability, previous_generator_loss, discriminator_loss):
    """Roh et al.'s clean-notebook weight rule; all weights are detached from training.

    The rule is w_i = (1-a) + a D_R(i), a = sigmoid(L_G/L_R - 3). The authors'
    notebook refreshes it every 100 of 4000 full-batch epochs. Our matched-budget
    extension refreshes every epoch; this schedule difference is recorded below.
    """
    with torch.no_grad():
        ratio = torch.as_tensor(previous_generator_loss, device=clean_probability.device) / \
            torch.as_tensor(discriminator_loss, device=clean_probability.device).clamp_min(1e-8)
        a = torch.sigmoid(ratio - 3.0)
        return (1.0 - a) + a * clean_probability.detach().clamp(0.0, 1.0)


def train_frtrain_reweighted(X, y, z, K, G, cfg: TrainConfig, *, lam_f: float = 0.5,
                            lam_r: float = 0.1, clean_frac: float = 0.1,
                            conditional: bool = False, warmup_epochs: int | None = None, **_):
    """FR-Train components with explicit matched-budget and EO adaptations.

    D_F predicts Z from probabilities (SP) or (probabilities,Y) (EO adaptation).
    D_R distinguishes held-out training pairs (X,Z,onehot(Y)) from (X,Z,p_theta).
    Detached robustness weights multiply both examplewise CE and fairness losses.
    The generator maximizes D_R's fake-label CE, as in the paper minimax objective.

    This reimplements components, not the authors' binary full-batch notebook: the
    backbone is a multiclass MLP, both discriminators use Adam, updates are per
    minibatch, warmup is one eighth of the budget, and weights refresh every epoch.
    We retain the gradient through p_theta in the robustness generator loss; the
    published clean notebook constructs its gen_data from detached predictions.
    A random training subset is assumed clean; it is not independently verified
    clean data. Selection-validation and test data never enter this function.
    """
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
    tr, cl = train_test_split(np.arange(len(yn)), test_size=n_clean, random_state=cfg.seed,
                             stratify=stratify)
    dev, use_z, Xt, yt, zt, net = _prep(Xn[tr], yn[tr], zn[tr], K, G, cfg)
    Xc = torch.from_numpy(make_input(Xn[cl], zn[cl], G, use_z)).to(dev)
    yc = torch.from_numpy(yn[cl]).long().to(dev)
    zc = torch.from_numpy(zn[cl]).long().to(dev)
    # D_R always receives Z, even if the classifier itself does not use Z.
    rt = torch.cat([Xt, F.one_hot(zt, G).float()], 1) if not use_z else Xt
    rc = torch.cat([Xc, F.one_hot(zc, G).float()], 1) if not use_z else Xc
    df_dim = 2 * K if conditional else K
    DF = nn.Sequential(nn.Linear(df_dim, cfg.disc_hidden), nn.ReLU(),
                       nn.Linear(cfg.disc_hidden, G)).to(dev)
    DR = nn.Sequential(nn.Linear(rt.shape[1] + K, cfg.disc_hidden), nn.ReLU(),
                       nn.Linear(cfg.disc_hidden, 1)).to(dev)
    opt_g = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    opt_f = torch.optim.Adam(DF.parameters(), lr=cfg.lr_adv)
    opt_r = torch.optim.Adam(DR.parameters(), lr=cfg.lr_adv)
    warmup = max(0, cfg.epochs // 8) if warmup_epochs is None else int(warmup_epochs)
    if not 0 <= warmup <= cfg.epochs:
        raise ValueError("warmup_epochs must be in [0, epochs]")
    weights = torch.ones(len(yt), device=dev)
    previous_g, previous_r = 1.0, 1.0
    t0 = time.time()

    def fair_input(p, yb):
        return torch.cat([p, F.one_hot(yb, K).float()], 1) if conditional else p

    net.train()
    for epoch in range(cfg.epochs):
        if epoch >= warmup:
            # Fixed example weights for this epoch; evaluated without dropout.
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
                fake = DR(torch.cat([rt[idx], p], 1))
                robust_loss = F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))
                loss = (1-lam_f-lam_r) * (ce_i * weights[idx]).mean() - \
                    lam_f * (fair_i * weights[idx]).mean() - lam_r * robust_loss
            opt_g.zero_grad(); loss.backward(); opt_g.step()
            for parameter in list(DF.parameters()) + list(DR.parameters()):
                parameter.requires_grad_(True)
            gs.append(float(loss.detach())); rs.append(float(lr_disc.detach()))
        previous_g, previous_r = float(np.mean(gs)), float(np.mean(rs))
    info = {"variant": "FR-Train EO+robust adaptation" if conditional else "FR-Train SP+robust adaptation",
            "implementation_version": "reweighted-v1", "conditional_fairness_discriminator": conditional,
            "robustness_discriminator": True, "robustness_reweighting": True,
            "clean_source": "training-only random holdout; assumed clean", "n_clean": len(cl),
            "n_classifier_train": len(tr), "clean_indices": cl.tolist(), "training_indices": tr.tolist(),
            "warmup_epochs": warmup, "reweight_every_epochs": 1,
            "weight_min": float(weights.min()), "weight_max": float(weights.max()),
            "lam_r": float(lam_r), "source_url": "https://github.com/yuji-roh/fr-train",
            "source_commit": "7165502d62cacf75df3a40b760809c10865ecacc"}
    return _finish(net, G, use_z, dev, cfg, t0, info)


# ----------------------------------------------------------------------------
# FairDRO (Jung et al. 2023 / Park et al. 2025), paper-based: classwise chi^2 group DRO
# ----------------------------------------------------------------------------
def train_fairdro_chi2(X, y, z, K, G, cfg: TrainConfig, *, rho: float = 1.0, ema: float = 0.9, **_):
    """
    For each class y, the worst-case group re-weighting over a chi^2 ball of radius rho around
    p(g|y), allowing negative (quasi-probability) weights, has the closed form
        q_{y,g} = p(g|y) * (1 + sqrt(rho) * (l_{y,g} - mean_y) / std_y),
    so the objective equals sum_y p(y) [mean_g l + sqrt(rho) std_g l] (DCA-type regularizer).
    Weights use groupwise 0-1 losses (EMA over batches); the outer loss is weighted cross-entropy.
    """
    set_seed(cfg.seed)
    dev, use_z, Xt, yt, zt, net = _prep(X, y, z, K, G, cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    cnt = torch.zeros(K, G, device=dev).index_put_((yt, zt), torch.ones(len(yt), device=dev), accumulate=True)
    p_g_y = cnt / cnt.sum(1, keepdim=True).clamp(min=1)
    p_y = cnt.sum(1) / cnt.sum()
    l01 = torch.zeros(K, G, device=dev)
    t0 = time.time()
    net.train()
    for _ in range(cfg.epochs):
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            logits, _ = net(xb)
            ce_i = F.cross_entropy(logits, yb, reduction="none")
            err_i = (logits.argmax(1) != yb).float()
            cell = yb * G + zb
            n_c = torch.bincount(cell, minlength=K * G).float().view(K, G)
            ce_c = torch.zeros(K * G, device=dev).index_add(0, cell, ce_i).view(K, G) / n_c.clamp(min=1)
            er_c = torch.zeros(K * G, device=dev).index_add(0, cell, err_i).view(K, G) / n_c.clamp(min=1)
            with torch.no_grad():
                seen = n_c > 0
                l01 = torch.where(seen, ema * l01 + (1 - ema) * er_c, l01)
                mean = (p_g_y * l01).sum(1, keepdim=True)
                std = ((p_g_y * (l01 - mean) ** 2).sum(1, keepdim=True)).sqrt()
                q = p_g_y * (1 + np.sqrt(rho) * (l01 - mean) / (std + 1e-8))
                q = torch.where(seen, q, torch.zeros_like(q))
                q = q / q.sum(1, keepdim=True).clamp(min=1e-8)          # renormalize over seen groups
            loss = (p_y[:, None] * q * ce_c).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return _finish(net, G, use_z, dev, cfg, t0, {"variant": "FairDRO chi2 classwise (paper-based)"})


# ----------------------------------------------------------------------------
# InfoFair (Kang et al. 2022), paper-based: variational MI with a sensitive-attribute predictor
# ----------------------------------------------------------------------------
def train_infofair_variational(X, y, z, K, G, cfg: TrainConfig, *, beta: float = 1.0,
                               conditional: bool = False, **_):
    """
    Variational representation I(P; Z [| Y]) >= E[log q(z | p [, y])] - E[log p(z [| y])] with a
    sensitive-feature predictor q (maximized), minimized by the target predictor:
        min_theta  CE + beta * (E log q(z|.) - E log p(z|.)),   max_q  E log q(z|.)
    conditional=False is InfoFair's own target (statistical parity); conditional=True is the
    equalized-odds adaptation.  InfoFair's density-ratio estimator is not reproduced.
    """
    set_seed(cfg.seed)
    dev, use_z, Xt, yt, zt, net = _prep(X, y, z, K, G, cfg)
    q_in = 2 * K if conditional else K
    qnet = nn.Sequential(nn.Linear(q_in, cfg.disc_hidden), nn.ReLU(), nn.Linear(cfg.disc_hidden, G)).to(dev)
    opt_p = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    opt_q = torch.optim.Adam(qnet.parameters(), lr=cfg.lr_adv)
    yn, zn = np.asarray(y).ravel(), np.asarray(z).ravel()
    C = np.ones((K, G)); np.add.at(C, (yn, zn), 1.0)
    log_pz_y = torch.tensor(np.log(C / C.sum(1, keepdims=True)), dtype=torch.float32, device=dev)
    log_pz = torch.tensor(np.log(C.sum(0) / C.sum()), dtype=torch.float32, device=dev)

    def q_inp(p, yb):
        return torch.cat([p, F.one_hot(yb, K).float()], 1) if conditional else p

    t0 = time.time()
    net.train()
    for _ in range(cfg.epochs):
        for idx in _batches(len(Xt), cfg.batch_size, dev):
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            for _k in range(cfg.kD):
                with torch.no_grad():
                    p_det = F.softmax(net(xb)[0], 1)
                lq = F.cross_entropy(qnet(q_inp(p_det, yb)), zb)
                opt_q.zero_grad(); lq.backward(); opt_q.step()
            logits, _ = net(xb); p = F.softmax(logits, 1)
            log_q = -F.cross_entropy(qnet(q_inp(p, yb)), zb, reduction="none")
            ref = log_pz_y[yb, zb] if conditional else log_pz[zb]
            mi_hat = (log_q - ref).mean()
            loss = F.cross_entropy(logits, yb) + float(beta) * mi_hat
            opt_p.zero_grad(); loss.backward(); opt_p.step()
    return _finish(net, G, use_z, dev, cfg, t0, {"variant": f"InfoFair variational ({'EO' if conditional else 'SP'})"})
