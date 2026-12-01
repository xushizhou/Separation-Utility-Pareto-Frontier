"""
FairProjection v2 from the saved base networks (no retraining of the base model).

Changes relative to the core run (results/rr9t_revision), both found in the audit:
  1. No temperature scaling. The core fit tempered the base probabilities (T chosen by NLL on the fitting
     split; e.g. T = 1.33 on COMPAS, 1.25 on CelebA). The released FairProjection code projects the base
     classifier's probabilities directly, and tempering softens the randomized policy, which lowers its
     soft-count MI relative to every other method (all use their raw softmax).
  2. A tolerance grid that reaches the unconstrained end. The core grid stopped at 0.2, where the ratio-EO
     constraints still bind; the projection reaches the base model only at tolerance >= 0.5.
     v2 grid: 0, .001, .002, .005, .01, .02, .03, .05, .1, .2, .3, .5, 1.
  3. A larger iteration budget (20000) with warm starts from the next looser tolerance, for the multiclass
     ACS fits that hit the 2000-iteration cap.
Everything else is unchanged: the same base network (rebuilt from the checkpoint's parameter export, SHA-256
checked), the same 75/25 base/projection split of the inner training part, ratio EO on every (y, g, output)
cell, the paper's regularized dual (Eq. 8) with zeta = n^(-1/2) as in the released coreMP.py, L-BFGS-B, and
the shared evaluator. Before refitting, the script reproduces one stored core fit per fold with the original
settings (parity check). The deterministic rule stays the argmax of the projected probabilities.

    python tools/refit_fairprojection.py                                   # all six datasets
    python tools/refit_fairprojection.py --datasets ACS-large --folds 0    # resumable per fold
"""
from __future__ import annotations

import os
os.environ.setdefault("PAPERREPRO_DEVICE", "cpu")   # same device as the core run

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperrepro import _orig_binary as B, _orig_acs as A                        # noqa: E402
from paperrepro.revised import binary as BV, acs as ACS, config as C, evaluate as E   # noqa: E402
from paperrepro.revised.methods_added import WithSensitive                      # noqa: E402
from sepfair import postproc as PP                                              # noqa: E402
from sepfair.metrics import as_pmf                                              # noqa: E402

CORE = ROOT / "results" / "rr9t_revision"
SCHEMA = "revised-rr9t-v2"
OUT = ROOT / "results" / "rr9t_fairproj_v2"
SLACK_V2 = [1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0]   # loose -> tight (warm start)
CELEBA_CACHE = ROOT / "data" / "celeba_raw" / "celeba_original_resnet18.npz"
DATASETS = ("COMPAS", "Adult", "Bank", "CelebA", "ACS", "ACS-large")
SEED = C.SEED


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contexts(dataset, n_perm):
    """Yield (fold, ctx, K, G, module) with exactly the core run's splits."""
    if dataset.startswith("ACS"):
        *lists, meta = ACS.load_acs(dataset, large_definition="paper")
        K, G = int(meta["n_classes"]), int(meta["n_groups"])
        A.N_CLASSES, A.N_GROUPS = K, G
        for fold in range(len(lists[0])):
            Xtr0, Ytr0, Ztr0 = (np.asarray(lists[j][fold]) for j in range(3))
            Ytr0, Ztr0 = Ytr0.ravel(), Ztr0.ravel()
            tr, va = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(Xtr0, Ytr0))
            ctx = E.FoldCtx(dataset, fold, K, G, Xtr0[tr], Ytr0[tr], Ztr0[tr],
                            np.asarray(lists[3][fold]), np.asarray(lists[4][fold]).ravel(), np.asarray(lists[5][fold]).ravel(),
                            Xtr0[va], Ytr0[va], Ztr0[va], n_perm=n_perm, probe=False)
            yield fold, ctx, K, G, A
    else:
        lists = BV.load_lists(dataset, celeba_cache=str(CELEBA_CACHE) if dataset == "CelebA" else None)
        for fold in range(len(lists[0])):
            ctx = BV.make_ctx(dataset, lists, fold, C.ALL_CORRECTIONS, C.ALL_ADDITIONS,
                              n_perm=n_perm, probe_max_n=20000, probe=False)
            yield fold, ctx, 2, 2, B


def load_base(dataset, fold, module):
    """Base network of the core FairProjection fit (shared by all its slacks)."""
    folder = CORE / dataset / "runs" / SCHEMA / f"fold{fold}" / "checkpoints" / "fairproj__FairProjection__0.1"
    meta = json.loads((folder / "00_fit_fairprojection.json").read_text())
    csv = folder / meta["parameter_csv"]
    if sha256(csv) != meta["csv_sha256"]:
        raise ValueError(f"parameter export does not match its metadata: {csv}")
    state = {}
    for name, dtype, shape, values in pd.read_csv(csv).itertuples(index=False):
        if name.startswith("model.base.w.mdl."):
            arr = np.array(str(values).split(";"), dtype=np.float64).astype(dtype).reshape(json.loads(shape))
            state[name[len("model.base.w.mdl."):]] = torch.from_numpy(np.ascontiguousarray(arr))
    net = module.build_backbone(state["feature.0.weight"].shape[1])
    net.load_state_dict(state, strict=True)
    return WithSensitive(module.TorchWrap(net, concatZ=True)), rel(folder / "manifest.json")


def fit_ratio(base, X, y, z, K, G, slack, *, seed, temperature, n_iter, x0=None, max_fit=20000, tol=1e-6):
    """sepfair.postproc.fit_fairprojection with an optional temperature step and a warm start."""
    if max_fit is not None and len(y) > max_fit:
        idx = np.random.default_rng(seed).choice(len(y), size=max_fit, replace=False)
        X, y, z = X[idx], y[idx], z[idx]
    n = len(y)
    zeta = 1 / np.sqrt(n)
    H = as_pmf(base.predict_proba(X, z), K)
    T = 1.0
    if temperature:
        Ts = np.exp(np.linspace(np.log(.25), np.log(4), 41))
        T = float(Ts[int(np.argmin([-np.log(np.clip(PP.FairProjectionPolicy.temper(H, t)[np.arange(n), y],
                                                       1e-12, 1)).mean() for t in Ts]))])
        H = PP.FairProjectionPolicy.temper(H, T)
    counts = np.zeros((K, G)); np.add.at(counts, (y, z), 1)
    Pyg, Py = counts / n, counts.sum(1) / n
    mask = ((counts >= 1.0) & (counts > 0)).astype(float)
    upper, lower = PP.FairProjectionRatioPolicy.coefficients(H, z, Py, Pyg, mask, slack)
    shape, logH = (2, K, G, K), np.log(np.clip(H, 1e-12, 1))
    start = np.zeros(np.prod(shape)) if x0 is None else x0
    t0 = time.time()
    r = minimize(PP._fairprojection_ratio_dual, start, args=(upper, lower, logH, shape, zeta), method="L-BFGS-B",
                 jac=True, bounds=[(0, None)] * int(np.prod(shape)),
                 options={"maxiter": n_iter, "gtol": tol * .01, "ftol": 1e-12, "maxls": 40})
    mult = r.x.reshape(shape)
    from scipy.special import softmax
    P = softmax(logH - (upper @ mult[0].reshape(-1, K) + lower @ mult[1].reshape(-1, K)), axis=1)
    resid = float(np.maximum(np.stack([(upper.T @ P), (lower.T @ P)]) / n, 0).max())
    pg = np.where(r.x > 0, r.jac, np.minimum(r.jac, 0))
    info = {"runtime_sec": time.time() - t0, "iters": int(r.nit), "solver": "L-BFGS-B",
            "solver_success": bool(r.success), "solver_message": str(r.message),
            "projected_gradient_max": float(np.abs(pg).max()), "dual_objective": float(r.fun), "zeta": zeta,
            "slack": float(slack), "temperature": T, "max_proxy_constraint_residual_fit": resid,
            "cells_constrained": int(mask.sum()), "cells_omitted": int(K * G - mask.sum()),
            "n_postprocessor_fit": n, "warm_start": x0 is not None, "max_iter": n_iter,
            "constraint": "ratio EO; all y,g,output classes; posterior plug-in",
            "implementation_version": "ratio-eo-regularized-kl-v3 (refit v2: no temperature, slack grid to 1, warm start)"}
    return PP.FairProjectionRatioPolicy(base, mult, Py, Pyg, mask, K, G, slack, T), info, r.x


def evaluate_rows(dataset, ctx, module, pol, slack, info, manifest):
    te, va = as_pmf(pol.policy_pmf(ctx.Xte, ctx.Zte), ctx.K), as_pmf(pol.policy_pmf(ctx.Xva, ctx.Zva), ctx.K)
    note = "FairProjection v2: base probabilities without temperature; KL ratio-EO projection"
    if dataset.startswith("ACS"):
        rows = E.acs_rows(module, ctx, "FairProjection", float(slack), float(slack), te, va, runtime=info["runtime_sec"],
                          block="fairproj_v2", anchor_note="post-processing", note=note)
    else:
        rows = E.binary_policy_rows(module, ctx, "FairProjection", float(slack),
                                    {"rand": te, "det": module._collapse_argmax(te), "auc": module._safe_auc(ctx.Yte, te[:, 1])},
                                    {"rand": va, "det": module._collapse_argmax(va), "auc": module._safe_auc(ctx.Yva, va[:, 1])},
                                    runtime=info["runtime_sec"], block="fairproj_v2", note=note)
    for r in rows:
        r.update({"projection_" + k: v for k, v in info.items() if np.isscalar(v) or isinstance(v, str)})
        r.update({"checkpoint_manifest": manifest, "prediction_archive": rel(r.get("prediction_archive", "")),
                  "projection_base_uses_sensitive": True, "source": "FairProjection v2 refit from saved base network"})
    return rows


def parity(dataset, ctx, base, fold):
    """Reproduce the stored core fit at slack 0.1 with the original settings."""
    Xf, yf, zf = split_fit(ctx)
    pol, _ = PP.fit_fairprojection(base, Xf, yf, zf, ctx.K, ctx.G, slack=0.1, seed=fold)
    te = as_pmf(pol.policy_pmf(ctx.Xte, ctx.Zte), ctx.K)
    core = pd.read_csv(CORE / dataset / "runs" / SCHEMA / f"fold{fold}" / "fairproj__FairProjection__0.1.csv")
    row = core[(core.policy == "randomized") & (core.split == "test")].iloc[0]
    acc = float(te[np.arange(len(ctx.Yte)), ctx.Yte.astype(int)].mean())
    return abs(acc - row.acc)


def split_fit(ctx):
    _, bf = next(StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(ctx.Xtr, ctx.Ytr))
    return ctx.Xtr[bf], ctx.Ytr[bf].astype(int), ctx.Ztr[bf].astype(int)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--folds", nargs="+", type=int, default=None)
    p.add_argument("--n-perm", type=int, default=30)
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    for dataset in a.datasets:
        for fold, ctx, K, G, module in contexts(dataset, a.n_perm):
            if a.folds is not None and fold not in a.folds:
                continue
            out = OUT / dataset / f"fold{fold}"
            if (out / "fairproj_v2.csv").exists():
                print(f"[{dataset} fold {fold}] exists; skipped", flush=True)
                continue
            t0 = time.perf_counter()
            ctx.extra["predictions_dir"] = out / "predictions"
            base, manifest = load_base(dataset, fold, module)
            par = parity(dataset, ctx, base, fold)
            Xf, yf, zf = split_fit(ctx)
            rows, x0, diag = [], None, []
            for s in SLACK_V2:
                pol, info, x0 = fit_ratio(base, Xf, yf, zf, K, G, s, seed=fold, temperature=False,
                                          n_iter=a.max_iter, x0=x0)
                rows += evaluate_rows(dataset, ctx, module, pol, s, info, manifest)
                diag.append({k: info[k] for k in ("slack", "iters", "solver_success", "projected_gradient_max",
                                                  "max_proxy_constraint_residual_fit", "runtime_sec")})
            out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(out / "fairproj_v2.csv", index=False)
            (out / "diagnostics.json").write_text(json.dumps({"parity_abs_acc_diff_slack0.1": par,
                                                              "fits": diag}, indent=2) + "\n")
            ok = sum(d["solver_success"] for d in diag)
            print(f"[{dataset} fold {fold}] {time.perf_counter() - t0:.0f}s; parity |dacc| = {par:.1e}; "
                  f"solver converged {ok}/{len(diag)}", flush=True)
    parts = [pd.read_csv(f, low_memory=False) for f in sorted(OUT.glob("*/fold*/fairproj_v2.csv"))]
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(OUT / "fairproj_v2.csv", index=False)
        print("wrote", rel(OUT / "fairproj_v2.csv"), "with", sum(len(x) for x in parts), "rows")


if __name__ == "__main__":
    main()
