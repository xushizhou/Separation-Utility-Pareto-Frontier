"""
Revised binary pipeline (Adult, COMPAS, Bank, CelebA): the ORIGINAL runners' fold loop, split,
models and metrics, with the corrections C1-C5 and additions A6-A9 as switches.

With corrections=() and additions=() the rows equal the original pipeline for that dataset:
  Adult / Bank : run_pareto_frontiers + run_adv_fr_only (geometric grid through alpha/(1-alpha)) +
                 run_fairdummy_only           (run_cmi_only / refresh_erm give identical models)
  COMPAS / CelebA : run_pareto_frontiers (Adversarial/FR-Train on alpha in [0,1], infinity at 1) +
                 run_fairdummy_only
Each model is cached as one CSV under <out>/runs/fold<k>/, so runs can be stopped and resumed.
"""
from __future__ import annotations

import json
import re
import time
import warnings
import os
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from . import config as C
from . import evaluate as E
from . import methods_added as MA

warnings.filterwarnings("ignore")

PAPER_ADV_FR_MODE = {"Adult": "geometric_alpha_map", "Bank": "geometric_alpha_map",
                     "COMPAS": "alpha_grid", "CelebA": "alpha_grid"}


def _slug(s) -> str:
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", str(s)).strip("_")


def _lamtag(v) -> str:
    return "none" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.6g}"


def _atomic_csv(frame, path, **kwargs):
    path = Path(path)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    frame.to_csv(temp, **kwargs)
    temp.replace(path)


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def load_lists(dataset: str, *, smoke: bool = False, celeba_root=None, celeba_cache=None, seed: int = 0):
    from .. import data as D
    if dataset == "CelebA":
        lists = D.load_celeba(celeba_root or "", cache_npz=celeba_cache)
    elif dataset.endswith("-CI"):
        lists = resample_z_given_y(D.load(dataset[:-3]), seed=seed)
    else:
        lists = D.load(dataset)
    lists = tuple([np.asarray(a) for a in L] for L in lists)
    if smoke:
        rng = np.random.default_rng(0)
        out = [[] for _ in range(6)]
        for k in range(len(lists[0])):
            itr = rng.permutation(len(lists[1][k]))[:1200]
            ite = rng.permutation(len(lists[4][k]))[:1000]
            for j, idx in ((0, itr), (1, itr), (2, itr), (3, ite), (4, ite), (5, ite)):
                out[j].append(lists[j][k][idx])
        lists = tuple(out)
    return lists


def resample_z_given_y(lists, seed: int = 0):
    """Semi-synthetic data (A10): Z redrawn from the empirical P(Z | Y) independently of X, so that
    X is independent of Z given Y holds exactly (the assumption of Theorem 2.8)."""
    rng = np.random.default_rng(seed)
    Ytr_all = np.concatenate([np.asarray(a).ravel() for a in lists[1]])
    Ztr_all = np.concatenate([np.asarray(a).ravel() for a in lists[2]])
    pz1 = {yv: float((Ztr_all[Ytr_all == yv] == 1).mean()) for yv in np.unique(Ytr_all)}
    new = [list(L) for L in lists]
    for j_y, j_z in ((1, 2), (4, 5)):
        for k in range(len(lists[0])):
            yv = np.asarray(lists[j_y][k]).ravel()
            zz = (rng.random(len(yv)) < np.vectorize(pz1.get)(yv)).astype(np.asarray(lists[j_z][k]).dtype)
            new[j_z][k] = zz.reshape(np.asarray(lists[j_z][k]).shape)
    return tuple(new)


def make_ctx(dataset, lists, fold, corrections, additions, *, n_perm, probe_max_n, seed=C.SEED, probe=True):
    Xtr0, Ytr0, Ztr0 = lists[0][fold], lists[1][fold].ravel(), lists[2][fold].ravel()
    Xte, Yte, Zte = lists[3][fold], lists[4][fold].ravel(), lists[5][fold].ravel()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)   # the original split
    tr, va = next(sss.split(Xtr0, Ytr0))
    return E.FoldCtx(dataset, fold, 2, 2, Xtr0[tr], Ytr0[tr], Ztr0[tr], Xte, Yte, Zte,
                     Xtr0[va], Ytr0[va], Ztr0[va], tuple(corrections), tuple(additions),
                     n_perm=n_perm, probe_max_n=probe_max_n, probe=probe)


# ----------------------------------------------------------------------------------------------
# jobs: (block, method, lambda, callable(ctx) -> rows)
# ----------------------------------------------------------------------------------------------
def jobs_for(dataset, ctx: E.FoldCtx, B, *, smoke=False, fidelity=True, cache_dir: Path | None = None,
             blocks=None, seed=C.SEED):
    corr, add = ctx.corrections, ctx.additions
    ep = {"epochs": 2} if smoke else {}
    g = (lambda a: [a[0], a[len(a) // 2], a[-1]]) if smoke else (lambda a: list(a))
    J = []

    def job(block, method, lam, fn):
        if blocks is None or block in blocks:
            J.append((block, method, lam, fn))

    # ---- shared ERM (X) scores (needed by the Threshold Optimizer mixture) ----
    def erm_x_scores():
        f = cache_dir / "_erm_x_scores.npz" if cache_dir else None
        if f is not None and f.exists() and not ctx.extra.get("force_fit"):
            d = np.load(f)
            return d["te"], d["va"]
        m = B.train_base_erm(ctx.Xtr, ctx.Ytr, z=None, use_sensitive=False, seed=seed, normalize_ce=True, **ep)
        te, va = m.predict_proba(ctx.Xte)[:, 1], m.predict_proba(ctx.Xva)[:, 1]
        if f is not None:
            np.savez(f, te=te, va=va)
        return te, va

    # ---- ERM baselines ----
    def j_erm_x(c):
        with E.Timer() as t:
            te, va = erm_x_scores()
        return E.binary_score_rows(B, c, "ERM-Deep (X)", np.nan, te, va, lam_det=0.0, runtime=t.sec, block="erm")

    def j_erm_zx(c):
        with E.Timer() as t:
            m = B.train_base_erm(c.Xtr, c.Ytr, z=c.Ztr, use_sensitive=True, seed=seed, normalize_ce=True, **ep)
        return E.binary_score_rows(B, c, "ERM-Deep ([Z|X])", np.nan, m.predict_proba(c.Xte, Z0=c.Zte)[:, 1],
                                   m.predict_proba(c.Xva, Z0=c.Zva)[:, 1], lam_det=0.0, runtime=t.sec, block="erm")
    job("erm", "ERM-Deep (X)", None, j_erm_x)
    job("erm", "ERM-Deep ([Z|X])", None, j_erm_zx)

    # ---- ExpGrad (C3) ----
    def j_eg(c):
        with E.Timer() as t:
            eg = B.train_expgrad(c.Xtr, c.Ytr, c.Ztr, seed=seed, **({"epochs_base": 2} if smoke else {}))
        out = {}
        for split, X, y in (("test", c.Xte, c.Yte), ("val", c.Xva, c.Yva)):
            pol = B._ensure_two_col_probs(eg.policy_pmf(X))
            base = eg.posterior_score(X)
            if "C3" in corr:
                out[split] = {"rand": pol, "det": B._collapse_argmax(pol), "auc": B._safe_auc(y, pol[:, 1])}
            else:   # original: randomized rows = separate ERM posterior; AUROC from it
                out[split] = {"rand": B._ensure_two_col_probs(base), "det": B._collapse_argmax(pol),
                              "auc": B._safe_auc(y, base)}
        return E.binary_policy_rows(B, c, "ExpGrad", np.nan, out["test"], out["val"], runtime=t.sec, block="expgrad")
    job("expgrad", "ExpGrad", None, j_eg)

    # ---- Threshold Optimizer (C4) ----
    if "C4" in corr:
        def j_to(c):
            with E.Timer() as t:
                to = B.train_threshold(c.Xtr, c.Ytr, c.Ztr, seed=seed)
            erm_te, erm_va = erm_x_scores()
            rows = []
            pols = {}
            for split, X, Z, y in (("test", c.Xte, c.Zte, c.Yte), ("val", c.Xva, c.Zva, c.Yva)):
                pols[split] = (B._ensure_two_col_probs(to.policy_pmf(X, Z)), y)
            d = {s: {"rand": p, "det": B._collapse_argmax(p), "auc": B._safe_auc(y, p[:, 1])} for s, (p, y) in pols.items()}
            to_rows = E.binary_policy_rows(B, c, "ThresholdOptimizer", np.nan, d["test"], d["val"], runtime=t.sec,
                                            block="threshold")
            for row in to_rows:
                if row["policy"] == "deterministic":
                    name = "ThresholdOptimizer (deterministic)"
                    row.update(method=name, label=C.label(name), family="ThresholdOptimizer",
                               variant="deterministic adaptation", threshold=0.5,
                               note="Argmax of randomized EO policy; EO guarantee does not transfer. Ties predict 0.")
            rows += to_rows
            for w in g(C.TO_MIX_GRID):
                dm = {}
                for s, erm in (("test", erm_te), ("val", erm_va)):
                    p = w * pols[s][0] + (1 - w) * B._ensure_two_col_probs(erm)
                    dm[s] = {"rand": p, "det": None, "auc": B._safe_auc(pols[s][1], p[:, 1])}
                rows += E.binary_policy_rows(B, c, "ThresholdOptimizer (mix)", float(w), dm["test"], dm["val"],
                                             runtime=t.sec, block="threshold", deterministic=False)
            return rows
        job("threshold", "ThresholdOptimizer", None, j_to)

    # ---- the paper's alpha-scale methods ----
    def score_job(method, block, train, lam, lam_det, lam_train=None, use_z=True):
        def f(c):
            with E.Timer() as t:
                m = train(c)
            s_te = m.predict_proba(c.Xte, Z0=c.Zte)[:, 1] if use_z else m.predict_proba(c.Xte)[:, 1]
            s_va = m.predict_proba(c.Xva, Z0=c.Zva)[:, 1] if use_z else m.predict_proba(c.Xva)[:, 1]
            return E.binary_score_rows(B, c, method, float(lam), s_te, s_va, lam_det=lam_det,
                                       lam_train=lam_train, runtime=t.sec, block=block)
        job(block, method, lam, f)

    for a in g(C.LAMDAS_BINARY):
        a = float(a)
        score_job("CMI", "cmi", lambda c, a=a: B.train_cmi(c.Xtr, c.Ytr, c.Ztr, lam=a, use_sensitive=True, seed=seed, **ep), a, a)
        score_job("FairDRO", "fairdro", lambda c, a=a: B.train_fairdro(c.Xtr, c.Ytr, c.Ztr, lam=a, use_sensitive_input=True, seed=seed, **ep), a, a)
        score_job("InfoFair", "infofair", lambda c, a=a: B.train_infofair(c.Xtr, c.Ytr, c.Ztr, lam=a, use_sensitive=True, seed=seed, **ep), a, a)
        if "A8" in add:
            score_job("CMI (X)", "cmi_x", lambda c, a=a: B.train_cmi(c.Xtr, c.Ytr, c.Ztr, lam=a, use_sensitive=False, seed=seed, **ep),
                      a, a, use_z=False)

    # ---- Adversarial / FR-Train (C2) ----
    mode = "multiplier" if "C2" in corr else PAPER_ADV_FR_MODE.get(dataset.replace("-CI", ""), "alpha_grid")
    grid = C.ADV_FR_GRID if mode in ("multiplier", "geometric_alpha_map") else C.LAMDAS_BINARY
    for v in g(grid):
        v = float(v)
        if mode == "multiplier":
            lam_eff = v
        elif mode == "geometric_alpha_map":       # run_adv_fr_only: alpha/(max(1-alpha, 1e-8))
            lam_eff = v / max(1 - v, 1e-8)
        else:                                      # run_pareto_frontiers: infinity at alpha = 1
            lam_eff = np.inf if v >= 1.0 - 1e-8 else v / max(1.0 - v, 1e-8)
        score_job("Adversarial", "adv_fr", lambda c, l=lam_eff: B.train_adversarial_alt(
            c.Xtr, c.Ytr, c.Ztr, lam=float(l), use_sensitive_input=True, seed=seed, **ep), v, v, lam_eff)
        score_job("FR-Train", "adv_fr", lambda c, l=lam_eff: B.train_fr(
            c.Xtr, c.Ytr, c.Ztr, lam=float(l), use_sensitive_input=True, seed=seed, **ep), v, v, lam_eff)

    # ---- FairDummy (run_fairdummy_only, original settings) ----
    for v in g(C.LAMDAS_FAIRDUMMY):
        v = float(v)
        score_job("FairDummy", "fairdummy", lambda c, v=v: B.train_fairdummy(
            c.Xtr, c.Ytr, c.Ztr, lam=v, use_sensitive_input=True, epochs=2 if smoke else 60, batch_size=256,
            lr_pred=1e-3, lr_adv=1e-3, kD=3, normalize_ce=True, seed=seed), v, v)

    # ---- added baselines (A6) ----
    if "A6" in add:
        for v in g(C.FERMI_GRID):
            v = float(v)
            score_job("FERMI", "fermi", lambda c, v=v: MA.train_fermi_orig(
                B, c.Xtr, c.Ytr, c.Ztr, lam=v, K=2, G=2, append=MA._append_binary, seed=seed,
                epochs=2 if smoke else 60), v, v)
        for v in g(C.HGR_GRID):
            v = float(v)
            score_job("HGR", "hgr", lambda c, v=v: MA.train_hgr_orig(
                B, c.Xtr, c.Ytr, c.Ztr, mu=v, seed=seed, epochs=2 if smoke else 60), v, v)

        # The base and projection fit use only the inner training partition.
        # The outer validation partition selects slack; the outer test is never fitted.
        fp_state = {}
        for slack in (C.FAIRPROJ_SLACK if not smoke else [C.FAIRPROJ_SLACK[0], C.FAIRPROJ_SLACK[5]]):
            def j_fp(c, slack=float(slack)):
                t0 = time.time()
                if "base" not in fp_state:
                    bt, bf = next(StratifiedShuffleSplit(n_splits=1, test_size=0.25,
                                                        random_state=seed).split(c.Xtr, c.Ytr))
                    base = B.train_base_erm(c.Xtr[bt], c.Ytr[bt], z=c.Ztr[bt], use_sensitive=True,
                                            seed=seed, normalize_ce=True, **ep)
                    fp_state["base"] = (base, bf)
                base, bf = fp_state["base"]
                pol, info = MA.fit_fairprojection(base, c.Xtr[bf], c.Ytr[bf], c.Ztr[bf],
                                                  2, 2, slack, seed=c.fold, use_sensitive=True)
                te, va = pol.policy_pmf(c.Xte, c.Zte), pol.policy_pmf(c.Xva, c.Zva)
                rows = E.binary_policy_rows(B, c, "FairProjection", slack,
                    {"rand": te, "det": B._collapse_argmax(te), "auc": B._safe_auc(c.Yte, te[:, 1])},
                    {"rand": va, "det": B._collapse_argmax(va), "auc": B._safe_auc(c.Yva, va[:, 1])},
                    runtime=time.time() - t0, block="fairproj",
                    note="KL projection with estimated conditional moments; hard argmax has no EO guarantee.")
                for row in rows:
                    row.update({"projection_" + k: v for k, v in info.items()
                                if np.isscalar(v) or isinstance(v, str)})
                return rows
            job("fairproj", "FairProjection", float(slack), j_fp)

    # ---- fidelity block (A7) ----
    if "A7" in add and fidelity:
        for method, knob, fgrid, fn, kw in MA.fidelity_specs(smoke):
            for v in fgrid:
                def f(c, fn=fn, knob=knob, v=float(v), kw=kw, method=method):
                    with E.Timer() as t:
                        pred, info = MA.run_fidelity_model(fn, knob, v, kw, c.Xtr, c.Ytr, c.Ztr,
                                                           epochs=2 if smoke else 60, device=B.device, seed=seed)
                    s_te = pred.predict_proba(c.Xte, c.Zte)[:, 1]
                    s_va = pred.predict_proba(c.Xva, c.Zva)[:, 1]
                    rows = E.binary_score_rows(B, c, method, v, s_te, s_va, lam_det=v, runtime=t.sec,
                                               block="frtrain_full" if method.startswith("FR-Train") else "fidelity",
                                               note=f"knob={knob}")
                    for row in rows:
                        row.update({"training_" + k: value for k, value in info.items()
                                    if np.isscalar(value) or isinstance(value, str)})
                    return rows
                job("frtrain_full" if method.startswith("FR-Train") else "fidelity", method, float(v), f)
    return J


# ----------------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------------
def run_binary(dataset: str, out_dir=None, *, folds=None, corrections=C.ALL_CORRECTIONS, additions=C.ALL_ADDITIONS,
               smoke=False, fidelity=True, n_perm=None, probe_max_n=None, blocks=None, celeba_root=None,
               celeba_cache=None, time_budget_sec=None, verbose=True, score_probe=True,
               save_checkpoints=False) -> pd.DataFrame:
    from .. import _orig_binary as B
    out = Path(out_dir) if out_dir is not None else C.out_dir(dataset, smoke)
    out.mkdir(parents=True, exist_ok=True)
    lists = load_lists(dataset, smoke=smoke, celeba_root=celeba_root, celeba_cache=celeba_cache)
    F = len(lists[0])
    folds = list(range(F)) if folds is None else list(folds)
    if smoke and folds == list(range(F)):
        folds = [0]
    n_perm = (10 if smoke else C.N_PERM) if n_perm is None else n_perm
    probe_max_n = (800 if smoke else 20000) if probe_max_n is None else probe_max_n
    _write_run_info(out, dataset, corrections, additions, smoke, B.device,
                    settings={"requested_folds": folds, "n_perm": n_perm,
                              "epochs": 2 if smoke else 60, "batch_size": 256,
                              "score_probe_requested": score_probe,
                              "save_checkpoints": save_checkpoints})
    t_start = time.time()
    done_all = True
    for fold in folds:
        ctx = make_ctx(dataset, lists, fold, corrections, additions, n_perm=n_perm,
                       probe_max_n=probe_max_n, probe=score_probe)
        cache = out / "runs" / _cfg_tag(corrections, additions) / f"fold{fold}"
        cache.mkdir(parents=True, exist_ok=True)
        if corrections:
            ctx.extra["predictions_dir"] = cache / "predictions"
        for block, method, lam, fn in jobs_for(dataset, ctx, B, smoke=smoke, fidelity=fidelity, cache_dir=cache, blocks=blocks):
            f = cache / f"{block}__{_slug(method)}__{_lamtag(lam)}.csv"
            checkpoint_dir = cache / "checkpoints" / f.stem if save_checkpoints else None
            if f.exists() and (checkpoint_dir is None or (checkpoint_dir / "manifest.json").exists()):
                continue
            if time_budget_sec is not None and time.time() - t_start > time_budget_sec:
                done_all = False
                break
            t0 = time.time()
            try:
                from .checkpoints import capture_models
                ctx.extra["force_fit"] = save_checkpoints
                identity = {"dataset": dataset, "fold": fold, "method": method, "lambda": lam,
                            "K": ctx.K, "G": ctx.G, "block": block}
                with capture_models(checkpoint_dir, identity, B, MA):
                    rows = fn(ctx)
                if checkpoint_dir is not None:
                    for row in rows:
                        row["checkpoint_manifest"] = str(checkpoint_dir / "manifest.json")
                _atomic_csv(pd.DataFrame(rows), f, index=False)
                if verbose:
                    print(f"[{dataset} f{fold}] {method} lam={_lamtag(lam)}: ok ({time.time() - t0:.1f}s)", flush=True)
            except Exception as e:
                done_all = False
                print(f"[{dataset} f{fold}] {method} lam={_lamtag(lam)}: FAILED {type(e).__name__}: {e}", flush=True)
    df = collect(out, corrections, additions)
    if len(df):
        tag = _cfg_tag(corrections, additions)
        _atomic_csv(df, out / ("results.csv" if tag.startswith("revised") else f"results_{tag}.csv"), index=False)
    if verbose:
        print(f"{dataset}: {len(df)} rows -> {out} ({'complete' if done_all else 'INCOMPLETE, re-run to resume'})")
    return df


def _cfg_tag(corrections, additions) -> str:
    c = "".join(sorted(corrections)) or "none"
    a = "".join(sorted(additions)) or "none"
    # Earlier caches predate corrected bias diagnostics and baseline implementations.
    # Original-pipeline regression runs keep their original key.
    version = "-rr9t-v2" if corrections or additions else ""
    return "revised" + version if (tuple(sorted(corrections)) == tuple(sorted(C.ALL_CORRECTIONS))) and \
        (tuple(sorted(additions)) == tuple(sorted(C.ALL_ADDITIONS))) else f"C-{c}_A-{a}{version}"


def collect(out: Path, corrections, additions, folds=None) -> pd.DataFrame:
    base = Path(out) / "runs" / _cfg_tag(corrections, additions)
    files = sorted(base.glob("fold*/*.csv"))
    if folds is not None:
        files = [f for f in files if int(f.parent.name[4:]) in set(folds)]
    dfs = [pd.read_csv(f) for f in files if f.stat().st_size > 0]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def _write_run_info(out: Path, dataset, corrections, additions, smoke, device, settings=None):
    import platform
    import sklearn, torch, fairlearn
    info = {"dataset": dataset, "corrections": list(corrections), "additions": list(additions), "smoke": smoke,
            "cache_schema": _cfg_tag(corrections, additions),
            "device": str(device), "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
            "fairlearn": fairlearn.__version__, "torch_threads": torch.get_num_threads(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), **(settings or {})}
    previous = out / "run_info.json"
    with (out / ".run_info.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if previous.exists():
            old = json.loads(previous.read_text())
            if old.get("cache_schema") == info["cache_schema"]:
                for key in ("dataset", "dataset_definition", "smoke", "epochs", "batch_size", "n_perm"):
                    if key in old and key in info and old[key] != info[key]:
                        raise ValueError(f"Output directory contains incompatible {key}: {old[key]} vs {info[key]}; use a separate output root")
                info["last_invocation_folds"] = list(info.get("requested_folds", []))
                info["requested_folds"] = sorted(set(old.get("requested_folds", [])) | set(info.get("requested_folds", [])))
        temp = previous.with_name(f"run_info.{os.getpid()}.tmp")
        temp.write_text(json.dumps(info, indent=1))
        temp.replace(previous)
