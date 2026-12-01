"""
Ablation: the CMI sampling changes applied to Adversarial, FR-Train and FERMI on ACS-large.

The CMI arms of tools/run_cmi_batch_ablation.py change only the sample on which the dependence estimate is formed
(32,768 rows, or a stratified sample with >= 32 rows per occupied cell); this runner applies the same two changes to
each baseline's dependence estimate (paperrepro/revised/baseline_estimation.py):

    est<M>     Adversarial / FR-Train: discriminator trained on M rows per step (minibatch + M - 2,048 extra rows)
               FERMI: batch averages and W's update on M rows; predictor gradient of the 2,048-row term
    strat<m>   minibatch topped up to >= m rows per occupied cell, rows weighted by P_train(y, z) / n_cell, in the
               discriminator, the adversarial term and FERMI's averages (top-up rows carry gradient)
    batch      the original code path (reproduces the core / released-recipe fits; a check)

Cross-entropy on the 2,048-row minibatch, 60 epochs, Adam 1e-3, kD = 3, the multiplier grids (Adversarial / FR-Train:
alpha in 0.05..1 with multiplier alpha / (1 - alpha), infinite at 1; FERMI: the released-recipe grid), seeds
(Adversarial C.SEED + 1000 fold + 20 + int(1000 alpha), FR-Train + 30, FERMI C.SEED + 1000 fold + 1), the inner
80/20 split and the evaluator are those of the runs in the paper. The zero-multiplier anchors are not refit (every
arm equals the original there).

    python tools/run_baseline_batch_ablation.py --arms batch --methods fr --alphas 0.5 --folds 0 --workers 1   # check
    python tools/run_baseline_batch_ablation.py --workers 5                                                 # all
    python tools/plot_baseline_batch_ablation.py

Outputs: results/rr9t_baseline_batch_ablation/<dataset>/fold<k>/<method>__<arm>__<value>.csv (+ predictions/),
combined in results/rr9t_baseline_batch_ablation/baseline_ablation.csv.
Rough cost per fit on the Mac: batch ~1 min, strat32 ~2-3 min, est32768 ~7-8 min (the extra forward pass dominates).
"""
from __future__ import annotations

import os
os.environ.setdefault("PAPERREPRO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse                       # noqa: E402
import hashlib                        # noqa: E402
import json                           # noqa: E402
import re                             # noqa: E402
import sys                            # noqa: E402
import time                           # noqa: E402
import traceback                      # noqa: E402
from multiprocessing import get_context   # noqa: E402
from pathlib import Path              # noqa: E402

import numpy as np                    # noqa: E402
import pandas as pd                   # noqa: E402
import torch                          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "rr9t_baseline_batch_ablation"
NAME = {"adv": "Adversarial", "fr": "FR-Train", "fermi": "FERMI", "advsep": "Adversarial"}   # advsep: D(h, Y) -> Z
DEFAULT_ARMS = ["strat32", "est32768"]


def parse_arm(arm, method):
    if arm == "batch":
        return dict(est_mode="batch"), f"{NAME[method]} [batch 2048, check]"
    m = re.fullmatch(r"(est|strat)(\d+)", arm)
    if not m:
        raise ValueError(arm)
    k = int(m.group(2))
    if m.group(1) == "est":
        what = "averages" if method == "fermi" else "discriminator"
        return dict(est_mode="est", est_size=k), f"{NAME[method]} [{what} on {k:,} rows]"
    return dict(est_mode="strat", min_per_cell=k), f"{NAME[method]} [stratified, >={k} per cell]"


def grid(method, alphas):
    from paperrepro.revised import config as C
    if method == "fermi":
        vals = [float(v) for v in C.FERMI_GRID if v > 0]
    else:
        vals = [float(a) for a in C.LAMDAS_ACS if a > 0]
    if alphas:
        vals = [v for v in vals if any(np.isclose(v, a) for a in alphas)]
    return vals


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


CACHE = ROOT / "results" / "cache"


def _cache_path(dataset):
    return CACHE / f"{dataset}_paper_folds.npz"


def build_cache(dataset):
    """Load the folds once in the parent process and store them, so each worker reads arrays (about 1 GB) instead of
    re-running the ACS loader on the raw survey files (several GB per process). The stored arrays are checked for
    exact equality with the loader output before any worker starts."""
    from paperrepro.revised import acs as ACSR
    path = _cache_path(dataset)
    *lists, meta = ACSR.load_acs(dataset, large_definition="paper")
    arrays = {f"a{j}_f{k}": np.asarray(lists[j][k]) for j in range(6) for k in range(len(lists[0]))}
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, meta=json.dumps({k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in meta.items()},
                                  default=str), n_folds=len(lists[0]), **arrays)
    with np.load(tmp, allow_pickle=False) as z:
        bad = [k for k, v in arrays.items() if not (z[k].dtype == v.dtype and
                                                    np.array_equal(z[k], v, equal_nan=v.dtype.kind == "f"))]
    if bad:
        raise RuntimeError(f"fold cache mismatch: {bad[:5]}")
    tmp.replace(path)
    print("fold cache written and verified:", rel(path), flush=True)


def load_folds(dataset, use_cache, fold=None):
    """Loader output; from the cache only the requested fold is read (the other entries are None)."""
    if not use_cache:
        from paperrepro.revised import acs as ACSR
        return ACSR.load_acs(dataset, large_definition="paper")
    with np.load(_cache_path(dataset), allow_pickle=False) as z:
        nf = int(z["n_folds"])
        keep = range(nf) if fold is None else [fold]
        lists = [[z[f"a{j}_f{k}"] if k in keep else None for k in range(nf)] for j in range(6)]
        meta = json.loads(str(z["meta"]))
    return (*lists, meta)


def run_task(task):
    dataset, fold, method, arms, alphas, n_perm, epochs, out_root, use_cache = task
    torch.set_num_threads(1)
    from sklearn.model_selection import StratifiedShuffleSplit
    from paperrepro import _orig_acs as A
    from paperrepro.revised import config as C, evaluate as E
    from paperrepro.revised.baseline_estimation import train_adversarial_est, train_fermi_est
    *lists, meta = load_folds(dataset, use_cache, fold)
    K, G = int(meta["n_classes"]), int(meta["n_groups"])
    A.N_CLASSES, A.N_GROUPS = K, G
    X0, Y0, Z0 = (np.asarray(lists[j][fold]) for j in range(3))
    Y0, Z0 = Y0.ravel(), Z0.ravel()
    tr, va = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=C.SEED).split(X0, Y0))
    ctx = E.FoldCtx(dataset, fold, K, G, X0[tr], Y0[tr], Z0[tr], np.asarray(lists[3][fold]),
                    np.asarray(lists[4][fold]).ravel(), np.asarray(lists[5][fold]).ravel(),
                    X0[va], Y0[va], Z0[va], n_perm=n_perm, probe=False)
    out = Path(out_root) / dataset / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    ctx.extra["predictions_dir"] = out / "predictions"
    fold_seed = C.SEED + 1000 * fold
    done = 0
    for arm in arms:
        kw, label = parse_arm(arm, method)
        for v in grid(method, alphas):
            csv = out / f"{method}__{arm}__{v:g}.csv"
            if csv.exists():
                continue
            t0 = time.perf_counter()
            try:
                if method == "fermi":
                    m = train_fermi_est(A, ctx.Xtr, ctx.Ytr, ctx.Ztr, lam=v, K=K, G=G, append=A._append_sensitive,
                                        epochs=epochs, lr=1e-3, batch_size=2048, seed=C.SEED + 1000 * fold + 1, **kw)
                    te, va_ = m.predict_proba(ctx.Xte, ctx.Zte), m.predict_proba(ctx.Xva, ctx.Zva)
                    lam, lam_train = v, v
                else:
                    lam_eff = np.inf if v >= 1.0 - 1e-8 else v / max(1.0 - v, 1e-8)
                    m = train_adversarial_est(A, ctx.Xtr, ctx.Ytr, ctx.Ztr, kind=method, lam=lam_eff, epochs=epochs,
                                              batch_size=2048, lr_pred=1e-3, lr_adv=1e-3, kD=3,
                                              seed=fold_seed + (30 if method == "fr" else 20) + int(1000 * v),
                                              use_sensitive_input=True, **kw)
                    te, va_ = m.predict_proba(ctx.Xte, Z0=ctx.Zte), m.predict_proba(ctx.Xva, Z0=ctx.Zva)
                    lam, lam_train = v, lam_eff
                rt = time.perf_counter() - t0
                rows = E.acs_rows(A, ctx, label, lam, lam_train, te, va_, runtime=rt, block="baseline_batch_ablation",
                                  note=f"{NAME[method]}, dependence-estimate arm {arm}")
                for r in rows:
                    r.update({"arm": arm, "base_method": NAME[method],
                              "prediction_archive": rel(r.get("prediction_archive", "")),
                              **{"est_" + k: val for k, val in m.est_info.items()}})
                tmp = csv.with_suffix(".tmp")
                pd.DataFrame(rows).to_csv(tmp, index=False)
                tmp.replace(csv)
                done += 1
                print(f"[{dataset} f{fold}] {NAME[method]} {arm} {v:g}: {rt:.0f}s", flush=True)
            except Exception:
                print(f"[{dataset} f{fold}] {NAME[method]} {arm} {v:g}: FAILED\n{traceback.format_exc()}", flush=True)
    return dataset, fold, method, done


def combine(root):
    parts = [pd.read_csv(f, low_memory=False) for f in sorted(root.glob("*/fold*/*.csv"))]
    if parts:
        d = pd.concat(parts, ignore_index=True)
        d.to_csv(root / "baseline_ablation.csv", index=False)
        return len(d)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["ACS-large"], choices=["ACS-large"])
    p.add_argument("--methods", nargs="+", default=["fr", "fermi", "adv"], choices=["fr", "fermi", "adv", "advsep"])
    p.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    p.add_argument("--alphas", nargs="+", type=float, default=None, help="subset of the method's grid (default: all)")
    p.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--n-perm", type=int, default=30)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--no-cache", action="store_true", help="every worker runs the ACS loader itself (as before)")
    p.add_argument("--chunk", type=int, default=5, help="grid values per task (smaller = finer load balancing)")
    a = p.parse_args()
    for arm in a.arms:
        for m in a.methods:
            parse_arm(arm, m)
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    use_cache = not a.no_cache
    if use_cache:
        for d in a.datasets:
            if not _cache_path(d).exists():          # built in a child process so its memory is released
                with get_context("spawn").Pool(1) as pool:
                    pool.apply(build_cache, (d,))
    # one task per (method, fold, chunk of grid values), so the work balances across workers (each task reads only
    # its fold from the cache); FR-Train and Adversarial first
    order = {"fr": 0, "adv": 1, "advsep": 1, "fermi": 2}
    tasks = []
    for d in a.datasets:
        for m in sorted(a.methods, key=order.get):
            vals = grid(m, a.alphas)
            for i in range(0, len(vals), max(1, a.chunk)):
                for f in a.folds:
                    tasks.append((d, f, m, a.arms, vals[i:i + a.chunk], a.n_perm, a.epochs, str(root), use_cache))
    src = [ROOT / "paperrepro/revised/baseline_estimation.py", Path(__file__)]
    (root / "run_info.json").write_text(json.dumps({
        "datasets": a.datasets, "methods": a.methods, "arms": a.arms, "alphas": a.alphas, "folds": a.folds,
        "epochs": a.epochs, "device": os.environ.get("PAPERREPRO_DEVICE"), "torch": torch.__version__,
        "workers": a.workers, "fold_cache": use_cache,
        "code_sha256": {s.name: hashlib.sha256(s.read_bytes()).hexdigest() for s in src}}, indent=2) + "\n")
    if a.workers <= 1:
        for t in tasks:
            run_task(t)
    else:
        with get_context("spawn").Pool(min(a.workers, len(tasks)), maxtasksperchild=1) as pool:
            for dataset, fold, method, done in pool.imap_unordered(run_task, tasks):
                print(f"== {dataset} fold {fold} {NAME[method]}: {done} new fits", flush=True)
    print("combined", combine(root), "rows ->", rel(root / "baseline_ablation.csv"))


if __name__ == "__main__":
    main()
