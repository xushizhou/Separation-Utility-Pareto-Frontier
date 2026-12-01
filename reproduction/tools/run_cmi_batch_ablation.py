"""
Ablation: does CMI's ACSOccupation-Large gap come from empty label-group cells in the minibatch?

On ACSOccupation-Large (20 classes x 9 groups) a 2,048-row minibatch leaves 63 of the 163 occupied cells with
fewer than one expected row and 107 with fewer than five, so the minibatch plug-in penalty is dominated by
estimation noise in rare cells. Uniformly larger batches help slowly because the cells are very unequal (at 32,768
rows, 51 cells still expect fewer than five rows). Arms (paperrepro/revised/cmi_estimation.py):

    uniform<B>     penalty joint estimated on B rows (minibatch + uniform extra rows, no gradient through the extra
                   rows); CE minibatch, optimizer steps, seeds and normalization as in the paper's CMI
    strat<m>       minibatch topped up to >= m rows in every occupied cell; the joint weights each cell by its
                   training frequency (stratified estimate, no empty cells); top-up rows carry no gradient
    uniformbc<B>   as uniform<B>, with the Proposition 3.1 leading bias b_hat/B (occupied-cell plug-in on the same
                   B rows) subtracted from the penalty
    est<B>         as uniform<B>, with the penalty rescaled by B/2048 before gradient normalization so the 1e-6
                   stabilizer of the normalization acts at the original per-row scale (uniform<B> runs without it:
                   at B = 32,768 its penalty is attenuated and then switched off once CMI reaches about 2e-3)
    estbc<B>       est<B> with the bias correction of uniformbc<B>
    stratgb<m>     stratg<m> with the normalizer taken over the 2,048 minibatch rows as in Algorithm 1 (stratg<m>
                   averages it over the top-up rows too); the stored "CMI (stratified)" method on ACS-large
    stratg<m>      as strat<m>, but the top-up rows also carry gradient (stratified minibatch for the penalty)
    whole<B>       ordinary larger minibatch of B rows, epochs scaled so the number of optimizer steps is unchanged
    batch          the original estimator (reproduces the core CMI fits; a check)

Rough cost per fit relative to the paper's CMI fit (~1 min on the Mac): strat32 / stratg32 ~2.5-3x (about 4,000
top-up rows per step at m = 32), uniform8192 ~2.5x, uniform32768 ~6x, whole8192 ~4x. One task per (fold, arm), longest first; data loads are serialized across workers
and each worker then keeps only its fold. Runs on the CPU with one thread per worker, as the core run did, so the
"batch" arm and the shared alpha = 0 anchor match the core fits exactly.

Same data definition, folds, inner 80/20 split, seeds (C.SEED + 1000*fold + 10 + int(1000*alpha)) and evaluator as
the core run, so the arms can be compared with FR-Train, Adversarial and FERMI on the same candidates and with the same
validation-based selection.

    python tools/run_cmi_batch_ablation.py --workers 5                               # default arms, ACS-large
    python tools/run_cmi_batch_ablation.py --arms strat32 uniform32768 --folds 0 1 --workers 2
    python tools/summarize_cmi_batch_ablation.py                                     # figure and tables

Outputs: results/rr9t_cmi_batch_ablation/<dataset>/fold<k>/<arm>__<alpha>.csv (+ predictions/), combined in
results/rr9t_cmi_batch_ablation/ablation.csv.
"""
from __future__ import annotations

import os
os.environ.setdefault("PAPERREPRO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse                       # noqa: E402
import contextlib                     # noqa: E402
import gc                             # noqa: E402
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
OUT = ROOT / "results" / "rr9t_cmi_batch_ablation"
DEFAULT_ARMS = ["strat32", "stratg32", "uniform8192", "uniform32768"]
DEFAULT_ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]


def parse_arm(arm):
    if arm == "batch":
        return dict(est_mode="batch"), "CMI [batch 2048, check]"
    m = re.fullmatch(r"(estbc|est|uniformbc|uniform|stratgb|stratg|strat|whole)(\d+)", arm)
    if not m:
        raise ValueError(arm)
    kind, k = m.group(1), int(m.group(2))
    if kind == "stratgb":
        return (dict(est_mode="stratified_grad", min_per_cell=k, norm_rows="batch"),
                f"CMI [stratified minibatch, >={k} per cell, batch-row normalizer]")
    if kind == "est":
        return dict(est_mode="uniform", est_size=k, rescale=True), f"CMI [penalty on {k:,} rows, rescaled]"
    if kind == "estbc":
        return (dict(est_mode="uniform", est_size=k, rescale=True, bias_correct=True),
                f"CMI [penalty on {k:,} rows, rescaled, bias-corrected]")
    if kind == "uniformbc":
        return dict(est_mode="uniform", est_size=k, bias_correct=True), f"CMI [penalty on {k:,} rows, bias-corrected]"
    if kind == "uniform":
        return dict(est_mode="uniform", est_size=k), f"CMI [penalty on {k:,} rows]"
    if kind == "strat":
        return dict(est_mode="stratified", min_per_cell=k), f"CMI [stratified, >={k} per cell]"
    if kind == "stratg":
        return dict(est_mode="stratified_grad", min_per_cell=k), f"CMI [stratified minibatch, >={k} per cell]"
    return dict(est_mode="wholebatch", est_size=k), f"CMI [batch {k:,}, same steps]"


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


_LOAD_LOCK = None


def _init_worker(lock):
    global _LOAD_LOCK
    _LOAD_LOCK = lock


def arm_cost(arm):
    """Rough relative cost per fit (used only to start the longest tasks first)."""
    kw, _ = parse_arm(arm)
    if kw["est_mode"] == "uniform":
        return 1.0 + kw["est_size"] / 6000
    return {"batch": 1.0, "stratified": 2.5, "stratified_grad": 3.0, "wholebatch": 4.0}[kw["est_mode"]]


def run_task(task):
    dataset, fold, arms, alphas, n_perm, epochs, out_root, large_definition = task
    out = Path(out_root) / dataset / f"fold{fold}"
    if all((out / f"{arm}__{a:g}.csv").exists() for arm in arms for a in alphas):
        return dataset, fold, arms, 0                       # resume: nothing left, skip the data load
    torch.set_num_threads(1)
    from sklearn.model_selection import StratifiedShuffleSplit
    from paperrepro import _orig_acs as A
    from paperrepro.revised import acs as ACSR, config as C, evaluate as E
    from paperrepro.revised.cmi_estimation import train_cmi_gradnorm_est
    # One worker loads ACS at a time (the 10-state load has a high transient memory peak); afterwards each worker
    # keeps only its own fold.
    with (_LOAD_LOCK if _LOAD_LOCK is not None else contextlib.nullcontext()):
        *lists, meta = ACSR.load_acs(dataset, large_definition=large_definition)
        X0, Y0, Z0, Xte, Yte, Zte = (np.asarray(lists[j][fold]) for j in range(6))
        del lists
        gc.collect()
    K, G = int(meta["n_classes"]), int(meta["n_groups"])
    A.N_CLASSES, A.N_GROUPS = K, G
    Y0, Z0 = Y0.ravel(), Z0.ravel()
    tr, va = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=C.SEED).split(X0, Y0))
    ctx = E.FoldCtx(dataset, fold, K, G, X0[tr], Y0[tr], Z0[tr], Xte, Yte.ravel(), Zte.ravel(),
                    X0[va], Y0[va], Z0[va], n_perm=n_perm, probe=False)
    del X0
    out.mkdir(parents=True, exist_ok=True)
    ctx.extra["predictions_dir"] = out / "predictions"
    fold_seed = C.SEED + 1000 * fold
    done = 0
    for arm in arms:
        kw, method = parse_arm(arm)
        for a in alphas:
            csv = out / f"{arm}__{a:g}.csv"
            if csv.exists():
                continue
            t0 = time.perf_counter()
            try:
                m = train_cmi_gradnorm_est(A, ctx.Xtr, ctx.Ytr, ctx.Ztr, lam=a, use_sensitive=True, epochs=epochs,
                                           lr=1e-3, batch_size=2048, seed=fold_seed + 10 + int(1000 * a), **kw)
                te, va_ = m.predict_proba(ctx.Xte, Z0=ctx.Zte), m.predict_proba(ctx.Xva, Z0=ctx.Zva)
                rt = time.perf_counter() - t0
                rows = E.acs_rows(A, ctx, method, a, a, te, va_, runtime=rt, block="cmi_batch_ablation",
                                  note=f"CMI-gradnorm, penalty estimator arm {arm}")
                for r in rows:
                    r.update({"arm": arm, "prediction_archive": rel(r.get("prediction_archive", "")),
                              **{"est_" + k: v for k, v in m.est_info.items()}})
                tmp = csv.with_suffix(".tmp")
                pd.DataFrame(rows).to_csv(tmp, index=False)
                tmp.replace(csv)
                done += 1
                print(f"[{dataset} f{fold}] {arm} alpha={a:g}: {rt:.0f}s", flush=True)
            except Exception:
                print(f"[{dataset} f{fold}] {arm} alpha={a:g}: FAILED\n{traceback.format_exc()}", flush=True)
    return dataset, fold, arms, done


def combine(root):
    parts = [pd.read_csv(f, low_memory=False) for f in sorted(root.glob("*/fold*/*.csv"))]
    if parts:
        d = pd.concat(parts, ignore_index=True)
        d.to_csv(root / "ablation.csv", index=False)
        return len(d)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["ACS-large"], choices=["ACS-large", "ACS"])
    p.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    p.add_argument("--alphas", nargs="+", type=float, default=DEFAULT_ALPHAS)
    p.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--n-perm", type=int, default=30)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--acs-large-definition", default="paper", choices=["paper", "notebook"])
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    for arm in a.arms:
        parse_arm(arm)
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    # one task per (dataset, fold, arm), longest arms first, so more than five workers can be used
    tasks = [(d, f, [arm], a.alphas, a.n_perm, a.epochs, str(root), a.acs_large_definition)
             for arm in sorted(a.arms, key=arm_cost, reverse=True) for d in a.datasets for f in a.folds]
    src = [ROOT / "paperrepro/revised/cmi_estimation.py", Path(__file__)]
    (root / "run_info.json").write_text(json.dumps({
        "datasets": a.datasets, "arms": a.arms, "alphas": a.alphas, "folds": a.folds, "epochs": a.epochs,
        "acs_large_definition": a.acs_large_definition, "device": os.environ.get("PAPERREPRO_DEVICE"),
        "torch": torch.__version__,
        "code_sha256": {s.name: hashlib.sha256(s.read_bytes()).hexdigest() for s in src}}, indent=2) + "\n")
    if a.workers <= 1:
        for t in tasks:
            run_task(t)
    else:
        mp = get_context("spawn")
        with mp.Pool(min(a.workers, len(tasks)), maxtasksperchild=1, initializer=_init_worker,
                     initargs=(mp.Lock(),)) as pool:
            for dataset, fold, arms, done in pool.imap_unordered(run_task, tasks):
                print(f"== {dataset} fold {fold} {arms[0]}: {done} new fits", flush=True)
    print("combined", combine(root), "rows ->", rel(root / "ablation.csv"))


if __name__ == "__main__":
    main()
