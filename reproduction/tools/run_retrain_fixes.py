"""
Resumable retraining of the three baselines corrected in the reviewer-revision audit.

    fix        method name in the results          datasets      grid
    frtrain    FR-Train EO+robust [adaptation]     binary        lambda_f in LAMF_GRID with lambda_f <= 0.85 (released maximum)
    fairdro    FairDRO (author-code port)          all six       rho in FAIRDRO_AUTHOR_RHO_GRID, X-only input
    fermi      FERMI                               all six       lambda in FERMI_GRID, ERM-Deep recipe (lambda=0 == ERM)

Trainers: paperrepro/revised/fixed_baselines.py. Data, folds, inner splits, epochs (60), learning rate (1e-3),
batch sizes (256 binary / 2048 ACS) and seeds follow the core and author-code runs; FERMI uses the ERM-Deep
([Z|X]) seed of each fold so that its lambda = 0 fit is that ERM model. Rows are written by the shared evaluator.
Binary deterministic rows use the corrected operating-point scale
(lambda_det = v for lambda_f, v/(1+v) for rho and the FERMI multiplier); ACS deterministic rows use the argmax.

Outputs: results/rr9t_retrain_fixes/<dataset>/fold<k>/<fix>__<value>.csv (+ predictions/, models/), combined
results/rr9t_retrain_fixes/retrain_fixes.csv. Finished jobs are skipped, so the command can be re-run after an
interruption. One process per (dataset, fold) loads the data once; every process uses one CPU thread.

    python tools/run_retrain_fixes.py --workers 10                     # everything (CPU)
    python tools/run_retrain_fixes.py --fixes frtrain --datasets COMPAS Adult --workers 4
    python tools/run_retrain_fixes.py --smoke                          # 2 epochs, 3 grid values, COMPAS fold 0
"""
from __future__ import annotations

import os
os.environ.setdefault("PAPERREPRO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse                       # noqa: E402
import hashlib                        # noqa: E402
import json                           # noqa: E402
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
OUT = ROOT / "results" / "rr9t_retrain_fixes"
CELEBA_CACHE = ROOT / "data" / "celeba_raw" / "celeba_original_resnet18.npz"
BINARY = ("COMPAS", "Adult", "Bank", "CelebA")
ALL = BINARY + ("ACS", "ACS-large")
METHOD = {"frtrain": "FR-Train EO+robust [adaptation]", "fairdro": "FairDRO (author-code port)", "fermi": "FERMI"}


def grids(C):
    return {"frtrain": [float(v) for v in C.LAMF_GRID if v <= 0.85 + 1e-12],
            "fairdro": [float(v) for v in C.FAIRDRO_AUTHOR_RHO_GRID],
            "fermi": [float(v) for v in C.FERMI_GRID]}


def lam_tag(v):
    return f"{v:g}"


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def load_fold_contexts(dataset, n_perm, smoke):
    from paperrepro.revised import binary as BV, acs as ACS, config as C, evaluate as E
    from sklearn.model_selection import StratifiedShuffleSplit
    if dataset.startswith("ACS"):
        from paperrepro import _orig_acs as A
        *lists, meta = ACS.load_acs(dataset, large_definition="paper")
        if smoke:
            lists = ACS._smoke_subsample([[np.asarray(a) for a in L] for L in lists])
        K, G = int(meta["n_classes"]), int(meta["n_groups"])
        A.N_CLASSES, A.N_GROUPS = K, G

        def ctx_for(fold):
            Xtr0, Ytr0, Ztr0 = (np.asarray(lists[j][fold]) for j in range(3))
            Ytr0, Ztr0 = Ytr0.ravel(), Ztr0.ravel()
            tr, va = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=C.SEED).split(Xtr0, Ytr0))
            return E.FoldCtx(dataset, fold, K, G, Xtr0[tr], Ytr0[tr], Ztr0[tr], np.asarray(lists[3][fold]),
                             np.asarray(lists[4][fold]).ravel(), np.asarray(lists[5][fold]).ravel(),
                             Xtr0[va], Ytr0[va], Ztr0[va], n_perm=n_perm, probe=False)
        return ctx_for, A
    from paperrepro import _orig_binary as B
    lists = BV.load_lists(dataset, smoke=smoke, celeba_cache=str(CELEBA_CACHE) if dataset == "CelebA" else None)

    def ctx_for(fold):
        return BV.make_ctx(dataset, lists, fold, C.ALL_CORRECTIONS, C.ALL_ADDITIONS,
                           n_perm=n_perm, probe_max_n=20000, probe=False)
    return ctx_for, B


def fit_and_score(fix, v, gi, ctx, M, epochs, acs):
    """Returns (score_te, score_va or pmf_te, pmf_va, info, state_dict or None)."""
    from paperrepro.revised import config as C, fixed_baselines as FB, methods_added as MA
    from sepfair.models import TrainConfig
    fold = ctx.fold
    if fix == "frtrain":
        cfg = TrainConfig(epochs=epochs, batch_size=256, lr=1e-3, seed=C.SEED, device=str(M.device),
                          use_sensitive_input=True)
        pred, info = FB.train_frtrain_reweighted_detached(
            np.asarray(ctx.Xtr, np.float32), ctx.Ytr.astype(int), ctx.Ztr.astype(int), 2, 2, cfg,
            lam_f=v, conditional=True)
        te, va = pred.predict_proba(ctx.Xte, ctx.Zte), pred.predict_proba(ctx.Xva, ctx.Zva)
        net = getattr(pred, "net", None)
        return te, va, info, (net.state_dict() if net is not None else None)
    if fix == "fairdro":
        seed = C.SEED if not acs else C.SEED + 1000 * fold + 300 + gi
        wrap = FB.train_fairdro_author_xonly(M, ctx.Xtr, ctx.Ytr, ctx.Ztr, lam=v, K=ctx.K, G=ctx.G, epochs=epochs,
                                             lr=1e-3, batch_size=2048 if acs else 256, seed=seed)
        info = {k: x for k, x in wrap.author_info.items() if np.isscalar(x) or isinstance(x, str)}
        info["seed"] = seed
    else:
        seed = C.SEED if not acs else C.SEED + 1000 * fold + 1          # ERM-Deep ([Z|X]) seed of the fold
        append = M._append_sensitive if acs else MA._append_binary
        wrap = FB.train_fermi_erm_recipe(M, ctx.Xtr, ctx.Ytr, ctx.Ztr, lam=v, K=ctx.K, G=ctx.G, append=append,
                                         epochs=epochs, lr=1e-3, batch_size=2048 if acs else 256, seed=seed)
        info = dict(wrap.fix_info, seed=seed)
    te, va = wrap.predict_proba(ctx.Xte, ctx.Zte), wrap.predict_proba(ctx.Xva, ctx.Zva)
    return te, va, info, wrap.mdl.state_dict()


def lambda_det(fix, v):
    return v if fix == "frtrain" else v / (1.0 + v)


def run_task(task):
    dataset, fold, fixes, n_perm, smoke, epochs, out_root = task
    torch.set_num_threads(1)
    from paperrepro.revised import config as C, evaluate as E
    G_ = grids(C)
    ctx_for, M = load_fold_contexts(dataset, n_perm, smoke)
    ctx = ctx_for(fold)
    acs = dataset.startswith("ACS")
    out = Path(out_root) / dataset / f"fold{fold}"
    ctx.extra["predictions_dir"] = out / "predictions"
    done = 0
    for fix in fixes:
        if fix == "frtrain" and acs:
            continue
        grid = G_[fix]
        if smoke:
            grid = [grid[0], grid[len(grid) // 2], grid[-1]]
        for gi, v in enumerate(grid):
            csv = out / f"{fix}__{lam_tag(v)}.csv"
            if csv.exists():
                continue
            t0 = time.perf_counter()
            try:
                te, va, info, state = fit_and_score(fix, v, gi, ctx, M, epochs, acs)
                runtime = time.perf_counter() - t0
                note = f"reviewer-revision fix: {fix}"
                if acs:
                    rows = E.acs_rows(M, ctx, METHOD[fix], v, v, te, va, runtime=runtime, block="retrain_fix", note=note)
                else:
                    rows = E.binary_score_rows(M, ctx, METHOD[fix], v, np.asarray(te)[:, 1], np.asarray(va)[:, 1],
                                               lam_det=lambda_det(fix, v), lam_train=v, runtime=runtime,
                                               block="retrain_fix", note=note)
                for r in rows:
                    r.update({"training_" + k: x for k, x in info.items() if np.isscalar(x) or isinstance(x, str)})
                    r.update({"fix": fix, "prediction_archive": rel(r.get("prediction_archive", "")),
                              "lambda_det": (lambda_det(fix, v) if not acs else np.nan),
                              "source": "retrained with the audit fix (paperrepro/revised/fixed_baselines.py)"})
                if state is not None:
                    (out / "models").mkdir(parents=True, exist_ok=True)
                    torch.save({k: t.cpu() for k, t in state.items()}, out / "models" / f"{fix}__{lam_tag(v)}.pt")
                out.mkdir(parents=True, exist_ok=True)
                tmp = csv.with_suffix(".tmp")
                pd.DataFrame(rows).to_csv(tmp, index=False)
                tmp.replace(csv)
                done += 1
                print(f"[{dataset} f{fold}] {fix} {v:g}: {runtime:.0f}s", flush=True)
            except Exception:
                print(f"[{dataset} f{fold}] {fix} {v:g}: FAILED\n{traceback.format_exc()}", flush=True)
    return dataset, fold, done


def combine(root):
    parts = [pd.read_csv(f, low_memory=False) for f in sorted(root.glob("*/fold*/*__*.csv"))]
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(root / "retrain_fixes.csv", index=False)
    return sum(len(p) for p in parts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fixes", nargs="+", default=["frtrain", "fairdro", "fermi"], choices=list(METHOD))
    p.add_argument("--datasets", nargs="+", default=list(ALL))
    p.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-perm", type=int, default=30)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", default=str(OUT), help="output root (default results/rr9t_retrain_fixes)")
    a = p.parse_args()
    if a.smoke:
        a.datasets, a.folds, a.workers = ["COMPAS"], [0], 1
    epochs = 2 if a.smoke else 60
    root = Path(a.out) / ("smoke" if a.smoke else "")
    tasks = [(d, f, a.fixes, a.n_perm, a.smoke, epochs, str(root)) for d in a.datasets for f in a.folds]
    # ACS-large first: it is the slowest per fold
    tasks.sort(key=lambda t: {"ACS-large": 0, "CelebA": 1}.get(t[0], 2))
    root.mkdir(parents=True, exist_ok=True)
    src = [ROOT / "paperrepro/revised/fixed_baselines.py", Path(__file__)]
    (root / "run_info.json").write_text(json.dumps({
        "fixes": a.fixes, "datasets": a.datasets, "folds": a.folds, "epochs": epochs, "n_perm": a.n_perm,
        "device": os.environ.get("PAPERREPRO_DEVICE"), "torch": torch.__version__, "pandas": pd.__version__,
        "code_sha256": {s.name: hashlib.sha256(s.read_bytes()).hexdigest() for s in src}}, indent=2) + "\n")
    if a.workers <= 1:
        for t in tasks:
            run_task(t)
    else:
        with get_context("spawn").Pool(min(a.workers, len(tasks)), maxtasksperchild=1) as pool:
            for dataset, fold, done in pool.imap_unordered(run_task, tasks):
                print(f"== {dataset} fold {fold}: {done} new fits", flush=True)
    n = combine(root)
    print("combined", n, "rows ->", rel(root / "retrain_fixes.csv"))


if __name__ == "__main__":
    main()
