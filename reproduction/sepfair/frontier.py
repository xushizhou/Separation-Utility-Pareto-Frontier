"""
Exact separation-utility frontiers on small discrete problems (meta-review items 1-2).

Problem: X in {0..m-1}, Z in {0,1}, Y in {0,1}, joint p[x, z, y] known exactly.
A predictor is a kernel q[x, z] in [0,1] = P(Yhat = 1 | x, z) (hidden randomization);
deterministic predictors are q in {0,1}.  Population quantities are computed exactly.

* deterministic_points : (v, u) of all 2^(2m) maps f(x, z) (and the X-only maps)
* upper_hull           : concave closure = randomized (revealed) frontier, Thm 2.2
* kernel_points        : maximizers of u - mu v over kernels (non-convex; restarts)
* model_point          : exact (v, u) of a trained network on this problem
"""
from __future__ import annotations

import itertools

import numpy as np

from .selection import upper_concave_envelope


def make_problem(m: int = 6, ci: bool = True, dep: float = 0.6, seed: int = 0,
                 py1: float = 0.4, pz1_given_y=(0.35, 0.7)) -> np.ndarray:
    """
    p[x, z, y].  ci=True: P(X|Y,Z) = P(X|Y)  (X independent of Z given Y, overlap holds).
    ci=False: P(X|Y,Z) = (1-dep) P(X|Y) + dep Q_z(X)  (X carries Z beyond Y).
    """
    rng = np.random.default_rng(seed)
    p = np.zeros((m, 2, 2))
    px_y = rng.dirichlet(np.ones(m) * 0.7, size=2)          # (y, x)
    qz = rng.dirichlet(np.ones(m) * 0.7, size=2)            # (z, x)
    for y in (0, 1):
        pyv = py1 if y == 1 else 1 - py1
        for z in (0, 1):
            pz = pz1_given_y[y] if z == 1 else 1 - pz1_given_y[y]
            px = px_y[y] if ci else (1 - dep) * px_y[y] + dep * qz[z]
            p[:, z, y] = pyv * pz * px
    return p / p.sum()


def _uv_from_q(p, Q):
    """Q: (..., m, 2) prob of Yhat=1 per (x,z). Returns u = I(Yhat;Y), v = I(Yhat;Z|Y)."""
    Q = np.asarray(Q, float)
    q1 = Q[..., :, :, None]                                   # (..., m, 2, 1)
    J1 = (p[None] * q1).sum(-3) if Q.ndim > 2 else (p * q1).sum(0)   # (..., z, y) mass Yhat=1
    Pzy = p.sum(0)                                            # (z, y)
    J = np.stack([Pzy - J1, J1], -1)                          # (..., z, y, u)
    J = np.clip(J, 0, None)
    def H(a, axis):
        a = np.clip(a, 1e-300, None)
        return -(a * np.log(a)).sum(axis)
    Pyu = J.sum(-3)                                           # (..., y, u)
    Py = Pyu.sum(-1)
    Pu = Pyu.sum(-2)
    u = H(Py, -1) + H(Pu, -1) - H(Pyu, (-2, -1))
    Pzy_ = J.sum(-1)                                          # (..., z, y)
    # v = H(U,Y) + H(Z,Y) - H(U,Z,Y) - H(Y)
    v = H(Pyu, (-2, -1)) + H(Pzy_, (-2, -1)) - H(J, (-3, -2, -1)) - H(Py, -1)
    return np.maximum(v, 0.0), np.maximum(u, 0.0)


def deterministic_points(p):
    m = p.shape[0]
    bits = np.array(list(itertools.product([0, 1], repeat=2 * m)), dtype=float).reshape(-1, m, 2)
    v, u = _uv_from_q(p, bits)
    xo = np.all(bits[:, :, 0] == bits[:, :, 1], axis=1)       # maps that ignore z
    return v, u, xo


def upper_hull(v, u):
    return upper_concave_envelope(v, u)


def frontier_at(hx, hy, v):
    """Piecewise-linear concave frontier value at violation v (flat beyond last point)."""
    v = np.atleast_1d(np.asarray(v, float))
    out = np.interp(v, hx, hy, right=hy[-1])
    out[v < hx[0] - 1e-15] = np.nan
    return out


def kernel_points(p, mus=None, restarts: int = 20, seed: int = 0):
    """Local maximizers of u - mu*v over kernels q in [0,1]^{m x 2} (L-BFGS-B on logits)."""
    from scipy.optimize import minimize
    m = p.shape[0]
    mus = np.r_[0.0, np.logspace(-2, 3, 30)] if mus is None else mus
    rng = np.random.default_rng(seed)
    V, U = [], []
    for mu in mus:
        for r in range(restarts):
            th0 = rng.normal(0, 3, size=2 * m)
            f = lambda th: -(lambda vu: vu[1] - mu * vu[0])(_uv_from_q(p, 1 / (1 + np.exp(-th.reshape(m, 2)))))
            res = minimize(f, th0, method="L-BFGS-B")
            v, u = _uv_from_q(p, 1 / (1 + np.exp(-res.x.reshape(m, 2))))
            V.append(float(v)); U.append(float(u))
    return np.array(V), np.array(U)


def sample_problem(p, n: int, seed: int = 0):
    """Draw n samples (x one-hot features, y, z) from p."""
    rng = np.random.default_rng(seed)
    m = p.shape[0]
    flat = p.ravel()
    idx = rng.choice(flat.size, size=n, p=flat / flat.sum())
    x, z, y = np.unravel_index(idx, p.shape)
    X = np.eye(m, dtype=np.float32)[x]
    return X, y.astype(np.int64), z.astype(np.int64)


def model_point(predictor, p, hard: bool = False):
    """Exact population (v, u) of a trained predictor on all (x, z) inputs."""
    m = p.shape[0]
    X = np.eye(m, dtype=np.float32)
    Q = np.zeros((m, 2))
    for z in (0, 1):
        P = predictor.predict_proba(X, np.full(m, z))
        Q[:, z] = P[:, 1] if not hard else (P[:, 1] >= 0.5).astype(float)
    v, u = _uv_from_q(p, Q)
    return float(v), float(u)


def secant_extrapolation(v1, u1, v2, u2, v):
    """Line through (v1,u1),(v2,u2) evaluated at v (Sec. 2.3 diagnostic)."""
    return u1 - (v1 - v) * (u2 - u1) / (v2 - v1)


def exact_v0_frontier(p):
    """
    Exact F(0) = sup { I(Yhat;Y) : I(Yhat;Z|Y) = 0 } over all kernels q in [0,1]^{m x 2}.
    v = 0  <=>  E[q | Y=y, Z=0] = E[q | Y=y, Z=1] for y in {0,1}: two linear equalities.
    u is convex in q, so the sup is attained at a vertex of {box} n {equalities}; every vertex
    has at most two fractional coordinates.  Enumerate free pairs x all 0/1 assignments.
    Returns (F0, q_best).
    """
    m = p.shape[0]
    n = 2 * m
    Pzy = p.sum(0)                                       # (z, y)
    A = np.zeros((2, n))                                 # rows: y; cols: flattened (x, z)
    for y in (0, 1):
        for x in range(m):
            A[y, x * 2 + 0] = p[x, 0, y] / Pzy[0, y]
            A[y, x * 2 + 1] = -p[x, 1, y] / Pzy[1, y]
    best_u, best_q = 0.0, np.full(n, 0.5)
    rest_bits = np.array(list(itertools.product([0, 1], repeat=n - 2)), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            Af = A[:, [i, j]]
            if abs(np.linalg.det(Af)) < 1e-12:
                continue
            others = [k for k in range(n) if k not in (i, j)]
            rhs = -(rest_bits @ A[:, others].T)          # (B, 2)
            sol = np.linalg.solve(Af, rhs.T).T           # (B, 2)
            ok = np.all((sol >= -1e-12) & (sol <= 1 + 1e-12), axis=1)
            if not ok.any():
                continue
            Q = np.zeros((ok.sum(), n))
            Q[:, others] = rest_bits[ok]
            Q[:, [i, j]] = np.clip(sol[ok], 0, 1)
            v, u = _uv_from_q(p, Q.reshape(-1, m, 2))
            k = int(np.argmax(u))
            if u[k] > best_u and v[k] < 1e-10:
                best_u, best_q = float(u[k]), Q[k]
    # deterministic maps with v = 0 are vertices too (covered when the pair is integral)
    return best_u, best_q.reshape(m, 2)


def plugin_point(predictor, p, n_eval: int, seed: int = 0, hard: bool = False):
    """Finite-sample plug-in (v, u) of a predictor on a fresh sample of size n_eval (as reported in practice)."""
    from . import metrics as M
    X, y, z = sample_problem(p, n_eval, seed=seed)
    P = predictor.predict_proba(X, z)
    if hard:
        P = M.harden_threshold(P[:, 1], 0.5)
    return M.cmi_yhat_z_given_y(P, y, z, 2, 2), M.mi_yhat_y(P, y, 2)
