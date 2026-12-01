"""CMI-gradnorm training with a better minibatch estimate of the soft-count joint (ablation for sparse cells).

The CMI penalty of Algorithm 1 is the plug-in CMI of the soft-count joint of the training minibatch. With many
label-group cells (ACSOccupation-Large: 20 x 9) a 2,048-row minibatch leaves many cells empty or with one or two
rows (63 of 163 occupied cells expect fewer than one row), so the penalty is dominated by estimation noise in rare
cells. This module keeps everything in paperrepro._orig_acs.train_cmi_gradnorm (backbone, Adam, the same CE
minibatch stream and seeds, the gradient normalization of both terms, the penalty weight) and changes only how the
joint inside the penalty is estimated:

  est_mode = "batch"       the original estimator (reproduces train_cmi_gradnorm exactly)
  est_mode = "uniform"     the joint is estimated on an estimation batch of est_size rows: the training minibatch
                           plus est_size - batch_size extra rows drawn uniformly from the training set
                           with bias_correct=True the penalty is F(q_hat) - b_hat/M, where b_hat is the occupied-cell
                           plug-in of the Proposition 3.1 leading coefficient on the same M rows (with gradient)
  est_mode = "stratified"  the minibatch is topped up so that every label-group cell occupied in the training set
                           has at least min_per_cell rows; the joint weights each cell by its training-set frequency,
                             q(y, z, u) = P_train(y, z) * mean_{rows of cell (y, z)} P_u,
                           a stratified estimate of the population soft-count joint with no empty cells
  est_mode = "stratified_grad"
                           the same stratified joint, but the top-up rows also carry gradient (a stratified
                           minibatch for the penalty): every occupied cell contributes >= min_per_cell rows to the
                           gradient of its cell mean at every step; the penalty is normalized by the mean per-row
                           gradient norm over the minibatch and top-up representations
  est_mode = "wholebatch"  an ordinary larger minibatch (CE and penalty on est_size rows) with the epochs scaled so
                           that the number of optimizer steps equals the original run

In "uniform" and "stratified" the extra rows only refine the estimate of the cell distributions: they are passed
through the network without gradient (inside torch.random.fork_rng, so dropout on them does not change the original
random stream), and gradients flow through the training minibatch exactly as in the original method. Both
normalizations therefore act on the same rows as before, and the penalty weight keeps its meaning. In every mode the
cross-entropy term is the original one on the 2,048-row minibatch (except "wholebatch"). The backbone has no batch
normalization, so forward passes on extra rows do not change the model.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _cmi_of_joint(joint, eps=1e-10):
    """Same formula as paperrepro._orig_acs.compute_cmi_softmax, applied to a given (K, G, K) joint."""
    p_y = joint.sum(dim=(1, 2), keepdim=True)
    p_yz = joint.sum(dim=2, keepdim=True)
    p_yu = joint.sum(dim=1, keepdim=True)
    ratio = (joint * p_y + eps) / (p_yz * p_yu + eps)
    return (joint * torch.log(ratio + eps)).sum()


def _soft_bias(P, cell, K, G):
    """Occupied-cell plug-in of the Proposition 3.1 leading coefficient b (eq. soft-count-bias-moments) on the rows
    P (n x K_U) with label-group cell index `cell`; equals sepfair.metrics.soft_cmi_bias_estimate(...) * n."""
    KU = P.shape[1]
    n_c = torch.zeros(K * G, device=P.device, dtype=P.dtype).index_add(0, cell, torch.ones_like(cell, dtype=P.dtype))
    S1 = torch.zeros(K * G, KU, device=P.device, dtype=P.dtype).index_add(0, cell, P)
    S2 = torch.zeros(K * G, KU, device=P.device, dtype=P.dtype).index_add(0, cell, P * P)
    occ = n_c > 0
    s_yz = torch.where(occ, (S2 / S1.clamp_min(1e-30)).sum(1), torch.zeros_like(n_c)).reshape(K, G)
    S1y, S2y = S1.reshape(K, G, KU).sum(1), S2.reshape(K, G, KU).sum(1)
    G_y = occ.reshape(K, G).sum(1).to(P.dtype)
    has_y = G_y > 0
    s_y = torch.where(has_y, (S2y / S1y.clamp_min(1e-30)).sum(1), torch.zeros_like(G_y))
    return 0.5 * torch.where(has_y, s_yz.sum(1) - s_y - (G_y - 1), torch.zeros_like(G_y)).sum()


def _probs(logits, eps=1e-10):
    p = torch.softmax(logits, dim=1).clamp(eps, 1.0)
    return p / p.sum(dim=1, keepdim=True)


def _normalize_multi(loss, hs, eps: float = 1e-6):
    """A.normalize_by_h_grad over several representation tensors (mean per-row gradient norm over all rows)."""
    gs = [g for g in torch.autograd.grad(loss, hs, retain_graph=True, allow_unused=True) if g is not None]
    if not gs:
        return 0.0 * loss
    n = torch.cat(gs, dim=0).norm(dim=1).mean().detach()
    if (not torch.isfinite(n)) or n.item() < eps:
        return 0.0 * loss
    return loss / (n + eps)


def train_cmi_gradnorm_est(A, X, y, z, *, lam: float, use_sensitive: bool = True, epochs: int = 60,
                           lr: float = 1e-3, batch_size: int = 2048, seed: int = 42, est_mode: str = "batch",
                           est_size: int | None = None, min_per_cell: int = 32, bias_correct: bool = False,
                           rescale: bool = False, norm_rows: str = "all"):
    if (bias_correct or rescale) and est_mode != "uniform":
        raise ValueError("bias_correct and rescale are defined for the estimation batch (est_mode='uniform') only")
    if norm_rows not in ("all", "batch"):
        raise ValueError(norm_rows)
    if est_mode not in ("batch", "uniform", "stratified", "stratified_grad", "wholebatch"):
        raise ValueError(est_mode)
    K, G = A.N_CLASSES, A.N_GROUPS
    if est_mode == "wholebatch":
        steps = int(np.ceil(len(y) / batch_size)) * epochs
        epochs = max(1, int(np.ceil(steps / np.ceil(len(y) / est_size))))
        batch_size = int(est_size)
    A.set_seed(seed)
    X_in = A._append_sensitive(X, z) if use_sensitive else np.asarray(X)
    dev = A.device
    Xt = torch.tensor(X_in, dtype=torch.float32, device=dev)
    ynp, znp = np.asarray(y).ravel().astype(np.int64), np.asarray(z).ravel().astype(np.int64)
    yt, zt = torch.tensor(ynp, device=dev), torch.tensor(znp, device=dev)
    net = A.build_backbone(X_in.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ceF = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed + 7919)              # extra rows: separate stream, original stream untouched
    N = Xt.size(0)
    cell = ynp * G + znp
    cell_rows = [np.flatnonzero(cell == c) for c in range(K * G)]
    occupied = np.array([len(r) > 0 for r in cell_rows])
    p_cell = torch.tensor(np.bincount(cell, minlength=K * G) / N, dtype=torch.float32, device=dev)
    yo_all = F.one_hot(yt, K).float()
    zo_all = F.one_hot(zt, G).float()

    def extra_probs(rows):
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            return _probs(net(Xt[rows])[0])

    net.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            xb, yb, zb = Xt[idx], yt[idx], zt[idx]
            logits, h = net(xb)
            L_ce = ceF(logits, yb)
            h_top = None
            if est_mode in ("batch", "wholebatch"):
                L_cmi = A.compute_cmi_softmax(logits, zb, yb)
            elif est_mode == "uniform":
                n_extra = max(0, int(est_size) - len(idx))
                rows = torch.as_tensor(rng.choice(N, size=min(n_extra, N), replace=False), device=dev)
                p = _probs(logits)
                pe = extra_probs(rows)
                joint = torch.einsum("by,bz,bu->yzu", yo_all[idx], zo_all[idx], p) + \
                    torch.einsum("by,bz,bu->yzu", yo_all[rows], zo_all[rows], pe)
                M = float(len(idx) + len(rows))
                L_cmi = _cmi_of_joint(joint / M)
                if bias_correct:                           # Proposition 3.1(3): subtract the plug-in leading bias b/M
                    L_cmi = L_cmi - _soft_bias(torch.cat([p, pe]), torch.cat([yb * G + zb, yt[rows] * G + zt[rows]]),
                                               K, G) / M
                if rescale:
                    # Each gradient-carrying row enters the joint with weight 1/M, so the per-row gradient norm used by
                    # the normalization is B/M times that of the original 2,048-row penalty. Normalization is
                    # scale-free except for its stabilizer (A.normalize_by_h_grad returns 0 when the norm is below
                    # 1e-6 and divides by norm + 1e-6); rescaling by M/B keeps that stabilizer at the original per-row
                    # scale. Without it, the penalty is attenuated and then switched off once the CMI falls to about
                    # 2e-3 nats at M = 32,768 on ACS-large.
                    L_cmi = L_cmi * (M / float(len(idx)))
            else:                                          # stratified, stratified_grad
                bc = np.bincount(cell[idx.cpu().numpy()], minlength=K * G)
                need = np.where(occupied, np.maximum(min_per_cell - bc, 0), 0)
                top = [rng.choice(cell_rows[c], size=need[c], replace=True) for c in np.flatnonzero(need)]
                p = _probs(logits)
                bcell = (yb * G + zb)
                S = torch.zeros(K * G, K, device=dev).index_add(0, bcell, p)
                n = torch.as_tensor(bc, dtype=torch.float32, device=dev)
                if top:
                    rows = torch.as_tensor(np.concatenate(top), device=dev)
                    if est_mode == "stratified":
                        pt = extra_probs(rows)
                    else:
                        with torch.random.fork_rng(devices=[]):
                            lt, h_top = net(Xt[rows])
                        pt = _probs(lt)
                    S = S + torch.zeros(K * G, K, device=dev).index_add(0, (yt[rows] * G + zt[rows]), pt)
                    n = n + torch.as_tensor(need, dtype=torch.float32, device=dev)
                mean = S / n.clamp_min(1.0)[:, None]
                joint = (p_cell[:, None] * mean).reshape(K, G, K)
                L_cmi = _cmi_of_joint(joint)
            # norm_rows = "batch": the normalizer is the mean over the 2,048 minibatch rows, as in Algorithm 1 (the
            # top-up rows still carry gradient); "all" also averages over the top-up rows, whose small cell weights
            # pull the normalizer towards the 1e-6 stabilizer at low CMI.
            pen = _normalize_multi(L_cmi, [h, h_top]) if (h_top is not None and norm_rows == "all") else \
                A.normalize_by_h_grad(L_cmi, h, retain_graph=True)
            loss = (1.0 - float(lam)) * A.normalize_by_h_grad(L_ce, h, retain_graph=True) + float(lam) * pen
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    wrap = A.TorchWrap(net, concatZ=use_sensitive)
    wrap.est_info = {"est_mode": est_mode, "est_size": est_size, "min_per_cell": min_per_cell,
                     "batch_size": batch_size, "epochs": epochs, "bias_correct": bias_correct, "rescale": rescale,
                     "norm_rows": norm_rows}
    return wrap
