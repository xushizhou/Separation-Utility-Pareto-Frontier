"""
Post-processing and reductions baselines.

* ThresholdOptimizer (Hardt et al. 2016; Fairlearn) -- binary only.  Fairlearn does not
  support relaxed equalized-odds constraints, so the frontier is traced by mixing the
  exact-EO policy with ERM (weight t; t = 1 is the pure ThresholdOptimizer).
* ExpGrad (Agarwal et al. 2018; Fairlearn reductions) -- binary only.  Fixes the
  original notebook, where the "randomized" rows were the plain ERM posterior
  (identical to ERM-Deep (X) in Table 5); here the randomized policy is EG's own
  mixture `_pmf_predict`.
* FairProjection-KL (Alghamdi et al., NeurIPS 2022) -- any K, G. Reimplementation of
  its ratio-EO constraints and regularized KL dual, Eq. (8), with an L-BFGS-B solver
  instead of ADMM. The older additive proxy-EO instantiation is retained separately.
  Official code: github.com/HsiangHsu/Fair-Projection.
* Mixing with ERM (revealed randomization between a fair policy and ERM).
Callers supply a postprocessor fitting split, separate from operating-point selection
validation and test. Test data are never used during fitting.
"""
from __future__ import annotations

import time

import numpy as np

from .metrics import as_pmf


# ----------------------------------------------------------------------------
# sklearn-compatible wrappers around fitted torch predictors
# ----------------------------------------------------------------------------
class _PrefitScorer:
    """Exposes predict_proba(Xin) where Xin = [z | X] (z in column 0) for Fairlearn."""

    _estimator_type = "classifier"

    def __init__(self, predictor):
        self.predictor = predictor
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None, **kw):
        return self

    def predict_proba(self, Xin):
        Xin = np.asarray(Xin)
        z = Xin[:, 0].astype(np.int64)
        return self.predictor.predict_proba(Xin[:, 1:], z)

    def predict(self, Xin):
        return self.predict_proba(Xin).argmax(1)

    def get_params(self, deep=True):
        return {"predictor": self.predictor}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self


def _with_z(X, z):
    return np.c_[np.asarray(z).reshape(-1, 1), np.asarray(X)]


# ----------------------------------------------------------------------------
# ThresholdOptimizer
# ----------------------------------------------------------------------------
class ThresholdPolicy:
    def __init__(self, post):
        self.post = post

    def policy_pmf(self, X, z):
        return as_pmf(self.post._pmf_predict(_with_z(X, z), sensitive_features=np.asarray(z).ravel()), 2)


class DeterministicPolicy:
    """Derandomization diagnostic, not the fairness guarantee of the parent policy.

    For binary decisions, use probability > threshold (ties predict zero); for
    multiclass decisions use argmax. There is no sampling or random_state.
    """
    def __init__(self, policy, K=2, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must lie in [0, 1]")
        self.policy, self.K, self.threshold = policy, K, float(threshold)

    def policy_pmf(self, X, z):
        P = as_pmf(self.policy.policy_pmf(X, z), self.K)
        hard = (P[:, 1] > self.threshold).astype(int) if self.K == 2 else P.argmax(1)
        return np.eye(self.K)[hard]


def fit_threshold_optimizer(base_predictor, Xva, yva, zva, *, grid_size: int = 1000):
    """Exact (randomized) equalized-odds post-processing fitted on validation data."""
    from fairlearn.postprocessing import ThresholdOptimizer
    t0 = time.time()
    post = ThresholdOptimizer(estimator=_PrefitScorer(base_predictor), constraints="equalized_odds",
                              objective="accuracy_score", prefit=True,
                              predict_method="predict_proba", grid_size=grid_size)
    post.fit(_with_z(Xva, zva), np.asarray(yva).ravel(), sensitive_features=np.asarray(zva).ravel())
    return ThresholdPolicy(post), {"runtime_sec": time.time() - t0}


# ----------------------------------------------------------------------------
# Exponentiated gradient reduction
# ----------------------------------------------------------------------------
class _TorchSampleWeightLearner:
    """Backbone base learner for EG that honours sample_weight (hard predictions)."""

    _estimator_type = "classifier"

    def __init__(self, cfg=None, G=2, epochs=20):
        self.cfg, self.G, self.epochs = cfg, G, epochs

    def get_params(self, deep=True):
        return {"cfg": self.cfg, "G": self.G, "epochs": self.epochs}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self

    def fit(self, Xin, y, sample_weight=None):
        import torch
        import torch.nn.functional as F
        from .models import MLP, get_device, set_seed
        cfg = self.cfg
        set_seed(cfg.seed)
        dev = get_device(cfg.device)
        Xin = np.asarray(Xin, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64).ravel()
        n = len(y)
        sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        sw = sw * n / max(sw.sum(), 1e-12)
        Xt = torch.from_numpy(Xin).to(dev)
        yt = torch.from_numpy(y).to(dev)
        wt = torch.from_numpy(sw.astype(np.float32)).to(dev)
        net = MLP(Xin.shape[1], 2, cfg.hidden, cfg.dropout).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=dev)
            for s in range(0, n, cfg.batch_size):
                idx = perm[s:s + cfg.batch_size]
                logits, _ = net(Xt[idx])
                loss = (F.cross_entropy(logits, yt[idx], reduction="none") * wt[idx]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        self.net_ = net.eval()
        self.dev_ = dev
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, Xin):
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            Xt = torch.from_numpy(np.asarray(Xin, dtype=np.float32)).to(self.dev_)
            return F.softmax(self.net_(Xt)[0], 1).cpu().numpy()

    def predict(self, Xin):
        return self.predict_proba(Xin).argmax(1)


class ExpGradPolicy:
    def __init__(self, eg, G, use_z):
        self.eg, self.G, self.use_z = eg, G, use_z

    def _inp(self, X, z):
        from .models import make_input
        return make_input(X, z, self.G, self.use_z)

    def policy_pmf(self, X, z):
        return as_pmf(self.eg._pmf_predict(self._inp(X, z)), 2)


def fit_expgrad(Xtr, ytr, ztr, cfg, *, G: int = 2, difference_bound: float = 0.01,
                base: str = "mlp", base_epochs: int = 20, max_iter: int = 50, use_z: bool = True):
    from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds
    from sklearn.linear_model import LogisticRegression
    from .models import make_input
    t0 = time.time()
    Xin = make_input(Xtr, ztr, G, use_z)
    est = (_TorchSampleWeightLearner(cfg, G, base_epochs) if base == "mlp"
           else LogisticRegression(max_iter=2000))
    eg = ExponentiatedGradient(est, EqualizedOdds(difference_bound=difference_bound), max_iter=max_iter)
    eg.fit(Xin, np.asarray(ytr).ravel(), sensitive_features=np.asarray(ztr).ravel())
    return ExpGradPolicy(eg, G, use_z), {"runtime_sec": time.time() - t0,
                                         "n_predictors": int(len(eg.predictors_))}


# ----------------------------------------------------------------------------
# FairProjection (KL), reimplementation
# ----------------------------------------------------------------------------
class FairProjectionPolicy:
    """
    h'(x,z)_c  propto  h(x,z)_c * exp( - sum_{y,g} nu[y,g,c] r_{y,g}(x,z) ),
    r_{y,g}(x,z) = h(y|x,z) * (1{z=g} - P(g|y)) / P(y).
    If h(y|x,z) is the true conditional label posterior, mean equalized odds
    |E[h'_c | Y=y,Z=g] - E[h'_c | Y=y]| <= s is equivalent to
    |E[h'_c r_{y,g}]| <= s * P(g|y). With an estimated posterior these are proxy
    constraints; even temperature calibration does not certify true/test EO.
    The base classifier h stands in for the unknown label at deployment. P(y),
    P(g|y) are estimated from its probabilities on the fitting split. Cells with
    fewer than `min_cell` expected samples are explicitly left unconstrained.
    """

    def __init__(self, base_predictor, nu, Py, Pg_y, mask, K, G, T: float = 1.0):
        self.base, self.nu, self.Py, self.Pg_y, self.mask, self.K, self.G = \
            base_predictor, nu, Py, Pg_y, mask, K, G
        self.T = T

    @staticmethod
    def temper(H, T):
        L = np.log(np.clip(H, 1e-12, 1)) / T
        L -= L.max(1, keepdims=True)
        E = np.exp(L)
        return E / E.sum(1, keepdims=True)

    @staticmethod
    def _R(H, z, Py, Pg_y, mask, G):
        n, K = H.shape
        Zo = np.zeros((n, G)); Zo[np.arange(n), np.asarray(z).ravel()] = 1.0
        inv_py = np.where(Py > 0, 1.0 / np.maximum(Py, 1e-12), 0.0)
        R = H[:, :, None] * (Zo[:, None, :] - Pg_y[None]) * inv_py[None, :, None]
        return R * mask[None]

    @staticmethod
    def _project(H, R, nu):
        n = H.shape[0]
        logits = np.log(np.clip(H, 1e-12, 1)) - R.reshape(n, -1) @ nu.reshape(-1, nu.shape[-1])
        logits -= logits.max(1, keepdims=True)
        E = np.exp(logits)
        return E / E.sum(1, keepdims=True)

    def policy_pmf(self, X, z, chunk: int = 20000):
        out = []
        z = np.asarray(z).ravel()
        for s in range(0, len(z), chunk):
            H = self.temper(as_pmf(self.base.predict_proba(X[s:s + chunk], z[s:s + chunk]), self.K), self.T)
            R = self._R(H, z[s:s + chunk], self.Py, self.Pg_y, self.mask, self.G)
            out.append(self._project(H, R, self.nu))
        return np.concatenate(out, 0)


def fit_fairprojection_additive(base_predictor, Xva, yva, zva, K: int, G: int, *, slack: float = 0.01,
                       n_iter: int = 2000, lr: float = 0.05, tol: float = 1e-6,
                       max_fit: int | None = 20000, min_cell: float = 5.0, seed: int = 0):
    """
    min_{h'} E_fit KL(h' || h) subject to additive proxy mean-EO constraints.
    L-BFGS-B minimizes the convex dual over mu_plus, mu_minus >= 0. The historical
    `lr` parameter is accepted for API compatibility but unused by this solver.
    Both proxy feasibility and observed-label fitting EO are returned; neither
    is a guarantee about test-fold EO. `yva` is used only in fitting calibration.
    """
    t0 = time.time()
    if not np.isfinite(slack) or slack < 0:
        raise ValueError("slack must be finite and nonnegative")
    if n_iter < 1 or min_cell < 0:
        raise ValueError("n_iter must be positive and min_cell nonnegative")
    Xva = np.asarray(Xva); zva = np.asarray(zva).ravel(); yva = np.asarray(yva).ravel().astype(np.int64)
    if max_fit is not None and len(zva) > max_fit:
        sel = np.random.default_rng(seed).choice(len(zva), size=max_fit, replace=False)
        Xva, zva, yva = Xva[sel], zva[sel], yva[sel]
    H0 = as_pmf(base_predictor.predict_proba(Xva, zva), K)
    if len(zva) == 0 or len(yva) != len(zva) or len(Xva) != len(zva):
        raise ValueError("Expected nonempty X/y/z with matching lengths")
    if np.any((yva < 0) | (yva >= K)) or np.any((zva < 0) | (zva >= G)):
        raise ValueError("y and z must index the configured K classes and G groups")
    # Temperature calibration improves a proxy; it does not prove calibration.
    Ts = np.exp(np.linspace(np.log(0.25), np.log(4.0), 41))
    nll = [-np.log(np.clip(FairProjectionPolicy.temper(H0, T)[np.arange(len(yva)), yva], 1e-12, 1)).mean() for T in Ts]
    T_best = float(Ts[int(np.argmin(nll))])
    H = FairProjectionPolicy.temper(H0, T_best)
    z = zva.astype(np.int64)
    n = len(z)
    Zo = np.zeros((n, G)); Zo[np.arange(n), z] = 1.0
    Py = H.mean(0)                                        # P(y) via the base classifier
    Pyg = H.T @ Zo / n                                    # P(y, g)
    Pg_y = np.where(Py[:, None] > 0, Pyg / np.maximum(Py[:, None], 1e-12), 0.0)
    mask = (Pyg * n >= min_cell).astype(float)            # (K, G)
    R = FairProjectionPolicy._R(H, z, Py, Pg_y, mask, G)
    bound = slack * Pg_y[:, :, None] * np.ones((1, 1, K))  # (K, G, K)
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    shape = (2, K, G, K)
    Rflat, logH = R.reshape(n, -1), np.log(np.clip(H, 1e-12, 1))
    active = mask[:, :, None]

    def objective(flat):
        multipliers = flat.reshape(shape)
        nu = multipliers[0] - multipliers[1]
        L = logH - Rflat @ nu.reshape(-1, K)
        normalizer = logsumexp(L, axis=1, keepdims=True)
        P = np.exp(L - normalizer)
        moments = (Rflat.T @ P).reshape(K, G, K) / n
        value = float(normalizer.mean() + (multipliers * bound * active).sum())
        gradient = np.stack([bound-moments, bound+moments]) * active
        return value, gradient.ravel()

    result = minimize(objective, np.zeros(np.prod(shape)), method="L-BFGS-B", jac=True,
                      bounds=[(0, None)] * int(np.prod(shape)),
                      options={"maxiter": n_iter, "gtol": tol * 0.01, "ftol": 1e-12, "maxls": 40})
    multipliers = result.x.reshape(shape)
    nu = multipliers[0] - multipliers[1]
    Hp = FairProjectionPolicy._project(H, R, nu)
    gcon = (Rflat.T @ Hp).reshape(K, G, K) / n
    viol = np.abs(gcon) / np.maximum(Pg_y[:, :, None], 1e-12) * active
    gap = float(viol.max())
    observed_gap = 0.0
    for label in range(K):
        label_mask = yva == label
        if not label_mask.any():
            continue
        average = Hp[label_mask].mean(0)
        for group in range(G):
            cell = label_mask & (z == group)
            if cell.any():
                observed_gap = max(observed_gap, float(np.abs(Hp[cell].mean(0)-average).max()))
    projected_gradient = np.where(result.x > 0, result.jac, np.minimum(result.jac, 0))
    info = {"runtime_sec": time.time()-t0, "iters": int(result.nit),
            "implementation_version": "additive-proxy-kl-lbfgsb-v2", "solver": "L-BFGS-B",
            "solver_success": bool(result.success), "solver_message": str(result.message),
            "projected_gradient_max": float(np.abs(projected_gradient).max()),
            "max_proxy_meo_violation_fit": gap, "proxy_constraint_satisfied": bool(gap <= slack+tol),
            "max_observed_meo_violation_fit": observed_gap,
            "max_meo_violation_val": gap,  # legacy key; explicitly a FITTING PROXY quantity
            "cells_constrained": int(mask.sum()), "cells_omitted": int(K*G-mask.sum()),
            "n_postprocessor_fit": n, "temperature": T_best, "slack": float(slack),
            "constraint": "additive proxy mean EO; not authors' ratio constraint",
            "test_labels_required": False}
    return FairProjectionPolicy(base_predictor, nu, Py, Pg_y, mask, K, G, T_best), info


class FairProjectionRatioPolicy:
    """Published KL exponential tilt with plug-in ratio-EO constraint coefficients.

    The classifier is deployable from X and Z alone. The base posterior substitutes
    for P(Y|X,Z); training-temperature calibration does not establish its correctness.
    """
    def __init__(self, base, multipliers, Py, Pyg, mask, K, G, alpha, temperature):
        self.base, self.multipliers = base, multipliers
        self.Py, self.Pyg, self.mask = Py, Pyg, mask
        self.K, self.G, self.alpha, self.T = K, G, alpha, temperature

    @staticmethod
    def coefficients(H, z, Py, Pyg, mask, alpha):
        z = np.asarray(z).ravel().astype(int)
        zo = np.eye(Pyg.shape[1])[z]
        population = H[:, :, None] / np.maximum(Py[None, :, None], 1e-12)
        group = H[:, :, None] * zo[:, None, :] / np.maximum(Pyg[None], 1e-12)
        upper = (group-(1+alpha)*population) * mask[None]
        lower = ((1-alpha)*population-group) * mask[None]
        return upper.reshape(len(z), -1), lower.reshape(len(z), -1)

    def policy_pmf(self, X, z, chunk=20000):
        from scipy.special import softmax
        z = np.asarray(z).ravel().astype(int)
        out = []
        for start in range(0, len(z), chunk):
            H = FairProjectionPolicy.temper(as_pmf(self.base.predict_proba(
                X[start:start+chunk], z[start:start+chunk]), self.K), self.T)
            upper, lower = self.coefficients(H, z[start:start+chunk], self.Py, self.Pyg,
                                             self.mask, self.alpha)
            tilt = upper @ self.multipliers[0].reshape(-1, self.K) + \
                lower @ self.multipliers[1].reshape(-1, self.K)
            out.append(softmax(np.log(np.clip(H, 1e-12, 1))-tilt, axis=1))
        return np.concatenate(out, axis=0) if out else np.empty((0, self.K))


def _fairprojection_ratio_dual(flat, upper, lower, logH, shape, zeta):
    """Eq. (8), including the identity block of G_N (the ||lambda||² term)."""
    from scipy.special import logsumexp
    n, K = logH.shape
    mp, mm = flat.reshape(shape)
    tilt = upper @ mp.reshape(-1, K) + lower @ mm.reshape(-1, K)
    logits = logH-tilt
    normalizer = logsumexp(logits, axis=1, keepdims=True)
    P = np.exp(logits-normalizer)
    value = float(normalizer.mean() + zeta/2 * ((tilt**2).sum()/n + (flat**2).sum()))
    derivative = (-P+zeta*tilt)/n
    grad_p = (upper.T @ derivative).reshape(shape[1:]) + zeta*mp
    grad_m = (lower.T @ derivative).reshape(shape[1:]) + zeta*mm
    return value, np.stack([grad_p, grad_m]).ravel()


def fit_fairprojection(base_predictor, Xva, yva, zva, K: int, G: int, *, slack: float = 0.01,
                       n_iter: int = 2000, lr: float = 0.05, tol: float = 1e-6,
                       max_fit: int | None = 20000, min_cell: float = 1.0, seed: int = 0,
                       zeta: float | None = None):
    """FairProjection-KL Eq. (8), ratio EO, alternate numerical solver.

    For every y,g,c, the target is |P(U=c|Y=y,Z=g)/P(U=c|Y=y)-1| <= slack.
    Coefficients use h_y(X,Z) for the unavailable label at deployment, observed
    P(Y,Z) on the fitting split, and observed Z. All output classes c are constrained
    as in the paper's Table 2 (the authors' binary demo uses diagonal MEO entries).
    L-BFGS-B solves the SAME regularized dual as Eq. (8) for these G matrices;
    zeta defaults to n**(-1/2), the value in the authors' coreMP.py. Regularization
    relaxes exact constraint attainment; residuals are diagnostics, not guarantees.
    `lr` is accepted for compatibility; L-BFGS-B uses its own line search.
    """
    from scipy.optimize import minimize
    from scipy.special import softmax
    t0 = time.time()
    Xva, yva = np.asarray(Xva), np.asarray(yva).ravel().astype(int)
    zva = np.asarray(zva).ravel().astype(int)
    if not len(yva) or len(Xva) != len(yva) or len(zva) != len(yva):
        raise ValueError("Expected nonempty X/y/z with matching lengths")
    if np.any((yva < 0) | (yva >= K)) or np.any((zva < 0) | (zva >= G)):
        raise ValueError("y and z must index the configured K classes and G groups")
    if slack < 0 or not np.isfinite(slack) or n_iter < 1 or min_cell < 0:
        raise ValueError("Need nonnegative finite slack/min_cell and positive n_iter")
    if max_fit is not None and len(yva) > max_fit:
        idx = np.random.default_rng(seed).choice(len(yva), size=max_fit, replace=False)
        Xva, yva, zva = Xva[idx], yva[idx], zva[idx]
    n = len(yva)
    zeta = 1/np.sqrt(n) if zeta is None else float(zeta)
    if zeta < 0 or not np.isfinite(zeta):
        raise ValueError("zeta must be finite and nonnegative")
    H0 = as_pmf(base_predictor.predict_proba(Xva, zva), K)
    temperatures = np.exp(np.linspace(np.log(.25), np.log(4), 41))
    losses = [-np.log(np.clip(FairProjectionPolicy.temper(H0, T)[np.arange(n), yva], 1e-12, 1)).mean()
              for T in temperatures]
    T = float(temperatures[int(np.argmin(losses))])
    H = FairProjectionPolicy.temper(H0, T)
    counts = np.zeros((K, G)); np.add.at(counts, (yva, zva), 1)
    Pyg, Py = counts/n, counts.sum(1)/n
    mask = ((counts >= min_cell) & (counts > 0)).astype(float)
    upper, lower = FairProjectionRatioPolicy.coefficients(H, zva, Py, Pyg, mask, slack)
    shape, logH = (2, K, G, K), np.log(np.clip(H, 1e-12, 1))
    result = minimize(_fairprojection_ratio_dual, np.zeros(np.prod(shape)),
                      args=(upper, lower, logH, shape, zeta), method="L-BFGS-B", jac=True,
                      bounds=[(0, None)] * int(np.prod(shape)),
                      options={"maxiter": n_iter, "gtol": tol * .01, "ftol": 1e-12, "maxls": 40})
    multipliers = result.x.reshape(shape)
    tilt = upper @ multipliers[0].reshape(-1, K) + lower @ multipliers[1].reshape(-1, K)
    P = softmax(logH-tilt, axis=1)
    constraint_values = np.stack([(upper.T@P).reshape(K, G, K),
                                  (lower.T@P).reshape(K, G, K)])/n
    residual = float(np.maximum(constraint_values, 0).max())
    population_rates = (H/np.maximum(Py, 1e-12)).T @ P / n
    group_rates = np.zeros((K, G, K))
    for group in range(G):
        gm = zva == group
        group_rates[:, group] = H[gm].T @ P[gm] / n / np.maximum(Pyg[:, group, None], 1e-12)
    ratios = np.abs(group_rates/np.maximum(population_rates[:, None], 1e-12)-1)*mask[:, :, None]
    observed_gap, observed_ratio = 0.0, 0.0
    for label in range(K):
        lm = yva == label
        if not lm.any():
            continue
        average = P[lm].mean(0)
        for group in range(G):
            cm = lm & (zva == group)
            if cm.any():
                rates = P[cm].mean(0)
                observed_gap = max(observed_gap, float(np.abs(rates-average).max()))
                observed_ratio = max(observed_ratio, float(np.abs(rates/np.maximum(average, 1e-12)-1).max()))
    pg = np.where(result.x > 0, result.jac, np.minimum(result.jac, 0))
    info = {"runtime_sec": time.time()-t0, "iters": int(result.nit), "solver": "L-BFGS-B",
            "implementation_version": "ratio-eo-regularized-kl-v3", "solver_success": bool(result.success),
            "solver_message": str(result.message), "projected_gradient_max": float(np.abs(pg).max()),
            "dual_objective": float(result.fun), "zeta": zeta, "slack": float(slack),
            "constraint": "ratio EO; all y,g,output classes; posterior plug-in", "kl_direction": "KL(projected || base)",
            "max_proxy_constraint_residual_fit": residual, "max_proxy_ratio_violation_fit": float(ratios.max()),
            "proxy_constraint_satisfied": bool(ratios.max() <= slack+tol),
            "regularization_relaxes_constraints": bool(zeta > 0),
            "max_observed_meo_violation_fit": observed_gap, "max_observed_ratio_violation_fit": observed_ratio,
            "cells_constrained": int(mask.sum()), "cells_omitted": int(K*G-mask.sum()),
            "n_postprocessor_fit": n, "temperature": T, "test_labels_required": False,
            "source_commit": "5f478cafbc2e9f6d07d58636bc677ea269c1b905",
            "source_url": "https://papers.nips.cc/paper_files/paper/2022/file/fd5013ea0c3f96931dec77174eaf9d80-Paper-Conference.pdf"}
    return FairProjectionRatioPolicy(base_predictor, multipliers, Py, Pyg, mask, K, G, slack, T), info


# ----------------------------------------------------------------------------
# mixing a policy with ERM (hidden randomization at the decision level)
# ----------------------------------------------------------------------------
class MixturePolicy:
    def __init__(self, fair_policy, base_predictor, t: float, K: int):
        self.f, self.b, self.t, self.K = fair_policy, base_predictor, float(t), K

    def policy_pmf(self, X, z):
        return self.t * as_pmf(self.f.policy_pmf(X, z), self.K) + \
            (1 - self.t) * as_pmf(self.b.predict_proba(X, z), self.K)



class ConstantPolicy:
    def __init__(self, probs):
        self.p = np.asarray(probs, dtype=np.float64)

    def policy_pmf(self, X, z):
        return np.tile(self.p, (len(X), 1))
