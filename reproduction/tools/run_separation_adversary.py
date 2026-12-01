"""
Refit Adversarial-style with the separation adversary D(h, Y) -> Z (paperrepro/revised/conditional_adversary.py).

Grids, seeds, splits, epochs, batch sizes, thresholds and evaluator are those of the Adversarial-style rows in the
paper; only the adversary changes. The zero-multiplier fit is not refit: its predictor is identical to the original
one (checked in conditional_adversary.py), so the existing lambda = 0 rows stay.

    dataset          grid (lambda column)                         multiplier          deterministic threshold
    binary tasks     {10^(-2+0.5j)}, j = 0..10 (revised grid)     the grid value v    lambda_det = v / (1 + v)
    ACS, ACS-large   alpha in {0.05, ..., 1}                      alpha / (1 - alpha), infinite at 1 (argmax rule)

    python tools/run_separation_adversary.py --workers 12                  # all six tasks
    python tools/run_separation_adversary.py --datasets COMPAS --workers 5

Outputs: results/rr9t_sep_adversary/<dataset>/fold<k>/adv_sep__<value>.csv (+ predictions/), combined in
results/rr9t_sep_adversary/sep_adversary.csv; paperrepro/revised/final_results.py swaps them in per dataset once
complete (SEPARATION_ADVERSARY).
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
sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "results" / "rr9t_sep_adversary"
ALL = ("COMPAS", "Adult", "Bank", "CelebA", "ACS", "ACS-large")
ALPHA_BINARY = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
NOTE = "Adversarial-style, separation adversary D(h, Y) -> Z (one linear map per label class)"


def grid(dataset):
    from paperrepro.revised import config as C
    if not dataset.startswith("ACS"):                       # the revised multiplier grid on every binary task
        return [float(v) for v in C.ADV_FR_GRID if v > 0]
    return [float(a) for a in C.LAMDAS_ACS if a > 0]


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def acs_ctx(dataset, fold, n_perm):
    from sklearn.model_selection import StratifiedShuffleSplit
    from paperrepro import _orig_acs as A
    from paperrepro.revised import config as C, evaluate as E
    import run_baseline_batch_ablation as RB
    if dataset == "ACS-large":
        use_cache = True
        if not RB._cache_path(dataset).exists():
            RB.build_cache(dataset)
        *lists, meta = RB.load_folds(dataset, use_cache, fold)
    else:
        from paperrepro.revised import acs as ACSR
        *lists, meta = ACSR.load_acs(dataset, large_definition="paper")
    K, G = int(meta["n_classes"]), int(meta["n_groups"])
    A.N_CLASSES, A.N_GROUPS = K, G
    X0, Y0, Z0 = (np.asarray(lists[j][fold]) for j in range(3))
    Y0, Z0 = Y0.ravel(), Z0.ravel()
    tr, va = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=C.SEED).split(X0, Y0))
    return A, E.FoldCtx(dataset, fold, K, G, X0[tr], Y0[tr], Z0[tr], np.asarray(lists[3][fold]),
                        np.asarray(lists[4][fold]).ravel(), np.asarray(lists[5][fold]).ravel(),
                        X0[va], Y0[va], Z0[va], n_perm=n_perm, probe=False)


def run_task(task):
    dataset, fold, values, n_perm, epochs, out_root = task
    torch.set_num_threads(1)
    from paperrepro.revised import config as C, evaluate as E
    from paperrepro.revised.conditional_adversary import train_adversarial_sep_binary, train_adversarial_sep_acs
    acs = dataset.startswith("ACS")
    if acs:
        M, c = acs_ctx(dataset, fold, n_perm)
    else:
        import run_retrain_fixes as RT
        ctx_for, M = RT.load_fold_contexts(dataset, n_perm, smoke=False)
        c = ctx_for(fold)
    out = Path(out_root) / dataset / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    c.extra["predictions_dir"] = out / "predictions"
    done = 0
    for v in values:
        csv = out / f"adv_sep__{v:g}.csv"
        if csv.exists():
            continue
        t0 = time.perf_counter()
        try:
            if not acs:
                lam_eff, lam_det = v, v / (1.0 + v)
            elif v >= 1.0 - 1e-8:
                lam_eff, lam_det = np.inf, 1.0
            else:
                lam_eff, lam_det = v / (1.0 - v), v
            if acs:
                m = train_adversarial_sep_acs(M, c.Xtr, c.Ytr, c.Ztr, lam=lam_eff, epochs=epochs, batch_size=2048,
                                              lr_pred=1e-3, lr_adv=1e-3, kD=3,
                                              seed=C.SEED + 1000 * fold + 20 + int(1000 * v), use_sensitive_input=True)
                te, va = m.predict_proba(c.Xte, Z0=c.Zte), m.predict_proba(c.Xva, Z0=c.Zva)
                rows = E.acs_rows(M, c, "Adversarial", v, lam_eff, te, va, runtime=time.perf_counter() - t0,
                                  block="sep_adversary", note=NOTE)
            else:
                m = train_adversarial_sep_binary(M, c.Xtr, c.Ytr, c.Ztr, lam=float(lam_eff), epochs=epochs,
                                                 batch_size=256, seed=C.SEED, use_sensitive_input=True)
                s_te, s_va = m.predict_proba(c.Xte, Z0=c.Zte)[:, 1], m.predict_proba(c.Xva, Z0=c.Zva)[:, 1]
                rows = E.binary_score_rows(M, c, "Adversarial", v, s_te, s_va, lam_det=lam_det, lam_train=lam_eff,
                                           runtime=time.perf_counter() - t0, block="sep_adversary", note=NOTE)
            for r in rows:
                r.update({"prediction_archive": rel(r.get("prediction_archive", "")), "lambda_det": lam_det,
                          "multiplier": lam_eff, "adversary": "separation D(h, Y) -> Z"})
            tmp = csv.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(csv)
            done += 1
            print(f"[{dataset} f{fold}] Adversarial (separation) {v:g}: {time.perf_counter() - t0:.0f}s", flush=True)
        except Exception:
            print(f"[{dataset} f{fold}] Adversarial (separation) {v:g}: FAILED\n{traceback.format_exc()}", flush=True)
    return dataset, fold, done


def combine(root):
    parts = [pd.read_csv(f, low_memory=False) for f in sorted(root.glob("*/fold*/adv_sep__*.csv"))]
    if parts:
        d = pd.concat(parts, ignore_index=True)
        d.to_csv(root / "sep_adversary.csv", index=False)
        return len(d)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=list(ALL), choices=list(ALL))
    p.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--chunk", type=int, default=5, help="grid values per task")
    p.add_argument("--n-perm", type=int, default=30)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    if "ACS-large" in a.datasets:
        import run_baseline_batch_ablation as RB
        if not RB._cache_path("ACS-large").exists():          # build once, before the workers start
            with get_context("spawn").Pool(1) as pool:
                pool.apply(RB.build_cache, ("ACS-large",))
    order = {"CelebA": 0, "ACS-large": 1}                     # longest first
    tasks = []
    for d in sorted(a.datasets, key=lambda x: order.get(x, 2)):
        vals = grid(d)
        for i in range(0, len(vals), max(1, a.chunk)):
            for f in a.folds:
                tasks.append((d, f, vals[i:i + a.chunk], a.n_perm, a.epochs, str(root)))
    src = [ROOT / "paperrepro/revised/conditional_adversary.py", ROOT / "paperrepro/revised/baseline_estimation.py",
           Path(__file__)]
    (root / "run_info.json").write_text(json.dumps({
        "datasets": a.datasets, "folds": a.folds, "epochs": a.epochs, "workers": a.workers,
        "device": os.environ.get("PAPERREPRO_DEVICE"), "torch": torch.__version__,
        "code_sha256": {s.name: hashlib.sha256(s.read_bytes()).hexdigest() for s in src}}, indent=2) + "\n")
    if a.workers <= 1:
        for t in tasks:
            run_task(t)
    else:
        with get_context("spawn").Pool(min(a.workers, len(tasks)), maxtasksperchild=1) as pool:
            for dataset, fold, done in pool.imap_unordered(run_task, tasks):
                print(f"== {dataset} fold {fold}: {done} new fits", flush=True)
    print("combined", combine(root), "rows ->", rel(root / "sep_adversary.csv"))


if __name__ == "__main__":
    main()
