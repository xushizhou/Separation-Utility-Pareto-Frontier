"""
Wrappers that run the AUTHORS' OWN code, unmodified, inside the shared protocol.

The code lives in original_snapshot/third_party/fair_dummies (the official repository of
Romano, Bates & Candes, NeurIPS 2020), which also ships the reference implementations it used:
  * fair_dummies.fair_dummies_learning.EquiClassLearner   -- Fair Dummies (official)
  * others.adv_debiasing.AdvDebiasingClassLearner         -- adversarial debiasing for equalized
    odds (Zhang et al. 2018 as implemented in equialgo/fairness-in-ml): adversary sees (logits, Y)
  * others.continuous_fairness.HGR_Class_Learner          -- HGR penalty (Mary et al. 2019), using
    the criteo `facl` package bundled under others/third_party/fairness_aware_learning
All three follow the authors' input convention: Z is column 0 of the input matrix and is NOT a
feature of the classifier (X[:, 1:] is standardized and fed to the model).  Hyperparameters
default to the values in the authors' real-data scripts (real_classification_experiment.ipynb,
all_classification_experiments.py); only the trade-off weight is swept.  Binary Z only.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_FD = Path(__file__).resolve().parents[1] / "original_snapshot" / "third_party" / "fair_dummies"
_FACL = _FD / "others" / "third_party" / "fairness_aware_learning"


def _paths():
    for p in (str(_FD), str(_FACL)):
        if p not in sys.path:
            sys.path.insert(0, p)


class _OfficialPredictor:
    """predict_proba(X, z) -> learner.predict(np.c_[z, X]) (authors' convention: Z in column 0)."""

    def __init__(self, learner):
        self.learner = learner

    def predict_proba(self, X, z):
        import torch
        with torch.no_grad():
            P = self.learner.predict(np.c_[np.asarray(z, dtype=np.float64).reshape(-1, 1), np.asarray(X, dtype=np.float64)])
        P = np.asarray(P, dtype=np.float64)
        if P.ndim == 1:
            P = np.c_[1 - P, P]
        return P / P.sum(1, keepdims=True)


def _seed(seed):
    import random
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def _check_binary_z(G):
    if G != 2:
        raise ValueError("the authors' code supports a binary sensitive attribute only")


def train_fair_dummies_official(X, y, z, K, G, cfg, *, mu: float = 0.9, second_scale: float = 1e-5,
                                lr: float = 0.5, batch_size: int = 32, pretrain: int = 2, epochs: int = 50,
                                loss_steps: int = 1, dis_steps: int = 1, model_type: str = "deep_model", **_):
    """Romano et al.'s EquiClassLearner with the settings of their real-data notebook; sweep mu."""
    _check_binary_z(G); _paths(); _seed(cfg.seed)
    import torch
    from fair_dummies.fair_dummies_learning import EquiClassLearner
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y).ravel().astype(int); z = np.asarray(z).ravel().astype(float)
    t0 = time.time()
    m = EquiClassLearner(lr=lr, pretrain_pred_epochs=pretrain, pretrain_dis_epochs=pretrain, epochs=epochs,
                         loss_steps=loss_steps, dis_steps=dis_steps, cost_pred=torch.nn.CrossEntropyLoss(),
                         in_shape=X.shape[1], batch_size=batch_size, model_type=model_type,
                         lambda_vec=float(mu), second_moment_scaling=float(second_scale), num_classes=K)
    m.fit(np.c_[z, X], y)
    return _OfficialPredictor(m), {"runtime_sec": time.time() - t0, "code": "fair_dummies.EquiClassLearner"}


def train_adv_debiasing_official(X, y, z, K, G, cfg, *, mu: float = 0.999999, lr: float = 0.5,
                                 batch_size: int = 32, steps: int = 2, epochs: int = 40,
                                 model_type: str = "deep_model", **_):
    """Equalized-odds adversarial debiasing exactly as in the authors' comparison code; sweep mu."""
    _check_binary_z(G); _paths(); _seed(cfg.seed)
    import torch
    from others.adv_debiasing import AdvDebiasingClassLearner
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y).ravel().astype(int); z = np.asarray(z).ravel().astype(float)
    t0 = time.time()
    m = AdvDebiasingClassLearner(lr, steps, steps, epochs, torch.nn.CrossEntropyLoss(), X.shape[1], batch_size,
                                 model_type, K, float(mu))
    m.fit(np.c_[z, X], y)
    return _OfficialPredictor(m), {"runtime_sec": time.time() - t0, "code": "others.adv_debiasing (equialgo/Zhang EO)"}


def train_hgr_official(X, y, z, K, G, cfg, *, mu: float = 0.98, lr: float = 0.001, batch_size: int = 128,
                       epochs: int = 50, model_type: str = "deep_model", **_):
    """HGR equalized-odds penalty (Mary et al. 2019) via the criteo facl code; sweep mu."""
    _check_binary_z(G); _paths(); _seed(cfg.seed)
    import io
    import contextlib
    import torch
    from others.continuous_fairness import HGR_Class_Learner
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y).ravel().astype(int); z = np.asarray(z).ravel().astype(float)
    t0 = time.time()
    m = HGR_Class_Learner(lr=lr, epochs=epochs, mu=float(mu), cost_pred=torch.nn.CrossEntropyLoss(),
                          in_shape=X.shape[1], out_shape=K, batch_size=batch_size, model_type=model_type)
    with contextlib.redirect_stdout(io.StringIO()):
        m.fit(np.c_[z, X], y)
    return _OfficialPredictor(m), {"runtime_sec": time.time() - t0, "code": "others.continuous_fairness + facl (criteo)"}
