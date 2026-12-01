"""Ports of released baseline objectives, isolated from the frozen historical runs.

InfoFair source: jiank2/InfoFair @ 5a9e4b8bca1edef448079ac3af29bb0edcaa5d4d.
FairDRO source: sangwon-jung94/FairDRO @ de6e78fb29c229dde7474f371848095a137d318f.
Pinned files, source hashes, and comparison details live in
audits/reviewer_revision/baseline_fidelity. These are controlled-setting ports,
not reproductions of the authors' original dataset preprocessing or results.

The shared backbone, Adam learning rate, epochs, batch size, inputs, and folds
are supplied by our experiment. Neither objective uses hidden-gradient scaling.
InfoFair deliberately preserves the released code's joint minimization and
linear density term, including its limitations; it does not silently repair the
released estimator. The optional EO target is an explicit per-label extension.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


INFOFAIR_COMMIT = "5a9e4b8bca1edef448079ac3af29bb0edcaa5d4d"
FAIRDRO_COMMIT = "de6e78fb29c229dde7474f371848095a137d318f"
FAIRDUMMY_COMMIT = "471713e67489352e41b5d3dc2453ead433ed132f"


def _prepare(M, X, y, z, K, G, append, seed):
    M.set_seed(seed)
    Xi = np.asarray(append(X, z), dtype=np.float32)
    y, z = np.asarray(y).ravel().astype(int), np.asarray(z).ravel().astype(int)
    if len(Xi) == 0 or len(Xi) != len(y) or len(y) != len(z):
        raise ValueError("Training arrays must be nonempty and have equal lengths")
    if y.min() < 0 or y.max() >= K or z.min() < 0 or z.max() >= G:
        raise ValueError("Y/Z codes must lie in [0,K)/[0,G)")
    return (torch.as_tensor(Xi, device=M.device),
            torch.as_tensor(y, dtype=torch.long, device=M.device),
            torch.as_tensor(z, dtype=torch.long, device=M.device))


def _validate(lam, epochs, batch_size, lr):
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("The regularization parameter must be finite and nonnegative")
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs, batch_size and lr must be positive")


class AuthorDensityRatio(nn.Module):
    """Exact released density term (the declared upstream sigmoid is unused).

    This is not a separately trained logistic density-ratio estimator. Both
    linear heads are jointly minimized with all other parameters upstream.
    """
    def __init__(self, hidden_dim, G):
        super().__init__()
        self.linear_emb = nn.Linear(hidden_dim, 1, bias=False)
        self.linear_sensi = nn.Linear(G, 1, bias=False)

    def forward(self, h, z, sensitive_gumbel):
        emb = self.linear_emb(h)
        true_z = F.one_hot(z, self.linear_sensi.in_features).to(h.dtype)
        positive = emb + self.linear_sensi(true_z)
        negative = emb + self.linear_sensi(sensitive_gumbel)
        return (positive + negative).mean() / 2


class AuthorInfoFairNet(nn.Module):
    def __init__(self, backbone, K, G, conditional=False):
        super().__init__()
        self.backbone = backbone
        self.K, self.G, self.conditional = K, G, bool(conditional)
        hidden_dim = backbone.logits.in_features
        n_heads = K if conditional else 1
        self.sensitive_heads = nn.ModuleList(
            nn.Linear(hidden_dim, G, bias=False) for _ in range(n_heads))
        self.density_heads = nn.ModuleList(
            AuthorDensityRatio(hidden_dim, G) for _ in range(n_heads))

    def forward(self, x):
        # Deployment requires only the shared classifier inputs, never Y.
        return self.backbone(x)

    def training_terms(self, x, y, z, temperature):
        logits, h = self.backbone(x)
        sensitive_loss = h.sum() * 0.0
        density = h.sum() * 0.0
        strata = torch.unique(y).tolist() if self.conditional else [0]
        for c in strata:
            idx = y == c if self.conditional else torch.ones_like(y, dtype=torch.bool)
            log_pz = F.log_softmax(self.sensitive_heads[c](h[idx]), dim=1)
            gumbel = F.gumbel_softmax(log_pz, tau=temperature, hard=False)
            weight = idx.sum().to(h.dtype) / len(y)
            sensitive_loss = sensitive_loss + weight * F.nll_loss(log_pz, z[idx])
            density = density + weight * self.density_heads[c](h[idx], z[idx], gumbel)
        return logits, sensitive_loss, density


def infofair_author_loss(logits, y, sensitive_loss, density, beta):
    """Released Trainer._train_epoch: prediction - beta*NLL_z + beta*density."""
    return F.cross_entropy(logits, y) - beta * sensitive_loss + beta * density


def train_author_infofair(M, X, y, z, *, lam, K, G, append, epochs=60,
                         lr=1e-3, batch_size=256, seed=42, conditional=False,
                         weight_decay=0.01):
    """InfoFair SP released-code port; conditional=True is an EO adaptation.

    lam is the authors' direct beta multiplier, not a normalized mixture alpha.
    Weight decay .01 and the 1 -> .5 temperature schedule at epoch 50 follow
    the release. Fixed epochs replace its validation-loss early stopping to
    match the benchmark budget; outer validation chooses operating points.
    """
    _validate(lam, epochs, batch_size, lr)
    Xt, yt, zt = _prepare(M, X, y, z, K, G, append, seed)
    net = AuthorInfoFairNet(M.build_backbone(Xt.shape[1]), K, G, conditional).to(M.device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    net.train()
    for epoch in range(epochs):
        temperature = 1.0 / (2.0 ** (epoch // 50))
        perm = torch.randperm(len(Xt), device=M.device)
        sums = np.zeros(4)
        for start in range(0, len(Xt), batch_size):
            idx = perm[start:start + batch_size]
            logits, sens, density = net.training_terms(Xt[idx], yt[idx], zt[idx], temperature)
            ce = F.cross_entropy(logits, yt[idx])
            loss = infofair_author_loss(logits, yt[idx], sens, density, float(lam))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"InfoFair released objective became nonfinite at epoch {epoch}")
            opt.zero_grad(); loss.backward(); opt.step()
            sums += np.array([ce.item(), sens.item(), density.item(), loss.item()]) * len(idx)
        history.append(dict(zip(("ce", "sensitive_nll", "density_term", "loss"),
                                (sums / len(Xt)).tolist()), epoch=epoch, temperature=temperature))
    wrap = M.TorchWrap(net, concatZ=True)
    wrap.author_info = {
        "method": "InfoFair EO (author-code adaptation)" if conditional else "InfoFair SP (author-code port)",
        "source_commit": INFOFAIR_COMMIT, "target": "EO" if conditional else "SP",
        "beta": float(lam), "weight_decay": float(weight_decay), "epochs": epochs,
        "lr": lr, "batch_size": batch_size, "seed": seed,
        "conditional_extension": "separate heads per Y; empirical P(Y) weighted mean" if conditional else None,
        "density_estimator": "released linear mean(pos_logits+neg_logits)/2; no sigmoid/BCE fit",
        "update": "one joint Adam minimization over backbone and both nuisance heads",
        "training_history": history,
        "controlled_changes": ["shared backbone and input convention", "shared folds and validation selection",
                               "fixed shared epoch budget and main batch size", "shared learning rate"],
        "test_labels_required": False,
    }
    return wrap


def fairdro_author_best_response(losses, rho):
    """Author _update_mw_margin, applied row-wise; signed weights are retained."""
    centered = losses - losses.mean(dim=-1, keepdim=True)
    norm = torch.linalg.vector_norm(centered, dim=-1, keepdim=True)
    G = losses.shape[-1]
    safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    return 1.0 / G + np.sqrt(2.0 * rho / G) * centered / safe_norm


def fairdro_author_q_update(q, losses, rho, epoch, epochs, optim_q="smt_ibr", support=None):
    """Full-training IBR, with the released linear smt_ibr interpolation."""
    if optim_q not in {"ibr", "smt_ibr"}:
        raise ValueError("Supported author updates are ibr and smt_ibr")
    support = torch.ones_like(losses, dtype=torch.bool) if support is None else support
    out = torch.zeros_like(q)
    rate = 1.0 if optim_q == "ibr" else 1.0 - epoch / epochs
    for c in range(len(q)):
        if support[c].any():
            target = fairdro_author_best_response(losses[c, support[c]], rho)
            out[c, support[c]] = q[c, support[c]] + rate * (target - q[c, support[c]])
    return out


def fairdro_author_batch_loss(logits, y, z, q, K, G, active_classes=None):
    """Released class-balanced sum of cell CE means; absent minibatch cells = 0."""
    cell = y * G + z
    counts = torch.bincount(cell, minlength=K * G).to(logits.dtype)
    values = torch.zeros(K * G, device=logits.device, dtype=logits.dtype)
    values = values.index_add(0, cell, F.cross_entropy(logits, y, reduction="none"))
    cell_loss = (values / counts.clamp_min(1)).reshape(K, G)
    n_classes = K if active_classes is None else int(active_classes.sum())
    return (cell_loss * q).sum() / n_classes


@torch.no_grad()
def _full_training_cell_loss(net, Xt, yt, zt, K, G, counts, batch_size, use_01loss):
    # Author evaluate(..., train=True) deliberately leaves dropout active.
    net.train()
    values = torch.zeros(K * G, device=Xt.device)
    for start in range(0, len(Xt), batch_size):
        sl = slice(start, start + batch_size)
        logits = net(Xt[sl])[0]
        loss = ((logits.argmax(1) != yt[sl]).float() if use_01loss
                else F.cross_entropy(logits, yt[sl], reduction="none"))
        values.index_add_(0, yt[sl] * G + zt[sl], loss)
    return (values / counts.flatten().clamp_min(1)).reshape(K, G)


def train_author_fairdro(M, X, y, z, *, lam, K, G, append, epochs=60,
                        lr=1e-3, batch_size=256, seed=42, optim_q="smt_ibr",
                        use_01loss=True, q_batch_size=128, weight_decay=1e-4):
    """FairDRO classwise robust objective and epoch-wise author q updates.

    lam is rho. The uncertainty set is uniform within each class, not empirical
    group prevalence. Negative quasi-probabilities are permitted. With globally
    missing Y,Z cells, the support is restricted to observed groups in that
    class, a necessary extension of the upstream division-by-zero behavior.
    Adam with fixed lr replaces the authors' AdamW/scheduler for the controlled
    optimizer setting; weight decay retains the released experiment value.
    """
    _validate(lam, epochs, batch_size, lr)
    if q_batch_size < 1:
        raise ValueError("q_batch_size must be positive")
    Xt, yt, zt = _prepare(M, X, y, z, K, G, append, seed)
    net = M.build_backbone(Xt.shape[1]).to(M.device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    counts = torch.bincount(yt * G + zt, minlength=K * G).reshape(K, G).float()
    support = counts > 0
    active_classes = support.any(1)
    q = support.float() / support.sum(1, keepdim=True).clamp_min(1)
    history = []
    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=M.device)
        loss_sum = 0.0
        for start in range(0, len(Xt), batch_size):
            idx = perm[start:start + batch_size]
            logits = net(Xt[idx])[0]
            loss = fairdro_author_batch_loss(logits, yt[idx], zt[idx], q, K, G, active_classes)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"FairDRO objective became nonfinite at epoch {epoch}")
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(idx)
        cell_loss = _full_training_cell_loss(net, Xt, yt, zt, K, G, counts,
                                             q_batch_size, use_01loss)
        q = fairdro_author_q_update(q, cell_loss, float(lam), epoch, epochs, optim_q, support)
        history.append({"epoch": epoch, "loss": loss_sum / len(Xt),
                        "q_min": q.min().item(), "q_max": q.max().item()})
    wrap = M.TorchWrap(net, concatZ=True)
    wrap.author_info = {
        "method": "FairDRO (author-code port)", "source_commit": FAIRDRO_COMMIT,
        "target": "classwise group loss parity / DCA surrogate", "rho": float(lam),
        "optim_q": optim_q, "q_decay": "linear", "use_01loss": use_01loss,
        "q_batch_size": q_batch_size, "q_estimation_model_mode": "train",
        "weight_decay": weight_decay, "epochs": epochs, "lr": lr,
        "batch_size": batch_size, "seed": seed,
        "training_cell_counts": counts.cpu().tolist(), "final_q": q.cpu().tolist(),
        "missing_cell_extension": bool((~support).any()),
        "missing_cell_policy": "restrict per-class uniform uncertainty set to observed training groups",
        "training_history": history,
        "controlled_changes": ["shared backbone and input convention", "shared folds and validation selection",
                               "shared epoch budget and main batch size", "Adam with fixed shared lr instead of AdamW/scheduler"],
        "test_labels_required": False,
    }
    return wrap


def train_author_fairdummy(M, X, y, z, *, lam, K, G, append, epochs=60,
                          lr=1e-3, batch_size=256, seed=42, pretrain=2,
                          second_scale=1e-5):
    """Invoke the pinned authors' EquiClassLearner unchanged (binary Z only).

    lam is mu in the author's (1-mu)*CE + mu*(flipped-label adversarial BCE
    + second_scale*moment loss), constrained to [0,1]. The authors standardize
    X and exclude Z from the classifier; append is accepted for runner API
    compatibility but intentionally unused. The original author architecture
    and training loop are retained, including its first-minibatch predictor
    break. Thus epochs is an OUTER iteration budget, not full predictor passes.
    """
    _validate(lam, epochs, batch_size, lr)
    if lam > 1 or G != 2:
        raise ValueError("Fair Dummies author learner requires mu in [0,1] and binary Z")
    if pretrain < 0 or second_scale < 0:
        raise ValueError("pretrain and second_scale must be nonnegative")
    if len(X) < batch_size:
        raise ValueError("Author drop_last=True needs at least one full training minibatch")
    # Reuse the byte-verified released implementation, not a reimplementation
    # of its apparently unusual update schedule.
    from types import SimpleNamespace
    from sepfair.official import train_fair_dummies_official
    wrap, info = train_fair_dummies_official(
        X, y, z, K, G, SimpleNamespace(seed=seed), mu=float(lam),
        second_scale=second_scale, lr=lr, batch_size=batch_size,
        pretrain=pretrain, epochs=epochs, loss_steps=1, dis_steps=1,
        model_type="deep_model")
    # Upstream predict() omits eval() despite dropout=.5. Disable inference
    # dropout so the stored probabilities define one reproducible policy.
    # This changes deployment only; the released training loop is untouched.
    wrap.learner.model.eval()
    n_full = len(X) // batch_size
    joint = max(epochs - 1, 0)  # exact released range(1, self.epochs)
    p = wrap.predict_proba(np.asarray(X)[:min(1024, len(X))], np.asarray(z)[:min(1024, len(X))])
    if not np.isfinite(p).all():
        raise FloatingPointError("Fair Dummies author learner returned nonfinite predictions")
    wrap.author_info = {
        "method": "FairDummy (author-code port)", "source_commit": FAIRDUMMY_COMMIT,
        "source_file_sha256": "bd67bf1c040efdb546e087470760723c23e8f1283c8594be1ec1609bfde0d71e",
        "target": "EO", "mu": float(lam), "second_moment_scaling": second_scale,
        "pretrain_pred_epochs": pretrain, "pretrain_dis_epochs": pretrain,
        "epochs_argument": epochs, "joint_outer_iterations": joint,
        "predictor_optimizer_steps": pretrain * n_full + joint,
        "discriminator_optimizer_steps": (pretrain + joint) * n_full,
        "main_predictor_minibatches_per_outer_iteration": 1,
        "discriminator_full_loader_passes": pretrain + joint,
        "drop_last": True, "lr": lr, "batch_size": batch_size, "seed": seed,
        "classifier_uses_sensitive_attribute": False,
        "architecture": "unchanged authors deep_model; original standardization",
        "inference_adjustment": "disable dropout with learner.model.eval(); upstream predict omits eval",
        "controlled_changes": ["shared data folds and validation selection", "passed shared lr/batch size",
                               f"epochs argument {epochs} gives {joint} joint outer iterations; not full predictor passes"],
        "test_labels_required": False, "runtime_sec": info["runtime_sec"],
    }
    return wrap
