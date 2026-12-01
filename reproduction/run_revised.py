#!/usr/bin/env python
"""
Revised experiment = the paper's original pipeline + corrections C1-C5 + additions A6-A12
(paperrepro/revised). Resumable: every trained model is cached; re-run the same command to continue.

  python run_revised.py binary --dataset COMPAS            # Adult | COMPAS | Bank | CelebA | all
  python run_revised.py acs --which ACS                    # ACS (paper "ACS") | ACS-large | all
  python run_revised.py theory                             # CI probe, semi-synthetic Adult, exact frontier
  python run_revised.py analyze --dataset all              # tables, budget attainment, fidelity -> CSV
  python run_revised.py meta                               # corrections/additions + hyperparameter tables
  python run_revised.py regression --dataset COMPAS --fold 0   # all switches off == original code
  python run_revised.py smoke                              # every stage at toy scale (results/revised/smoke)

Options: --folds 0 1   --smoke   --no-fidelity   --n-perm 100   --minutes 30 (stop after a time budget)
         --celeba-root DIR --celeba-cache FILE.npz   (CelebA: images -> cached ResNet18 embeddings)
Device: PAPERREPRO_DEVICE=mps|cuda|cpu (default: the original order mps > cuda > cpu).
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")

BINARY = ["COMPAS", "Adult", "Bank", "CelebA"]
ACS = ["ACS", "ACS-large"]


def _budget(a):
    return None if a.minutes is None else 60.0 * a.minutes


def _out_dir(a, name, smoke):
    return (Path(a.out_root) / ("smoke" if smoke else "") / name) if a.out_root else None


def cmd_binary(a, smoke=False):
    from paperrepro.revised import binary as RB
    from paperrepro.revised.threshold_compat import install_threshold_float64_compat
    install_threshold_float64_compat()
    names = BINARY if a.dataset in (None, "all") else [a.dataset]
    for n in names:
        if n == "CelebA" and not (a.celeba_cache and Path(a.celeba_cache).exists()) and not a.celeba_root:
            print("skip CelebA: pass --celeba-root (image folder) and/or --celeba-cache (fold lists .npz)")
            continue
        RB.run_binary(n, folds=a.folds, smoke=smoke, fidelity=not a.no_fidelity, n_perm=a.n_perm,
                      celeba_root=a.celeba_root, celeba_cache=a.celeba_cache, time_budget_sec=_budget(a),
                      blocks=a.blocks, out_dir=_out_dir(a, n, smoke), score_probe=not a.skip_score_probe,
                      save_checkpoints=a.save_checkpoints)


def cmd_acs(a, smoke=False):
    from paperrepro.revised import acs as RA
    names = ACS if a.which in (None, "all") else [a.which]
    for n in names:
        RA.run_acs(n, folds=a.folds, smoke=smoke, n_perm=a.n_perm, time_budget_sec=_budget(a),
                   blocks=a.blocks, out_dir=_out_dir(a, n, smoke), score_probe=not a.skip_score_probe,
                   save_checkpoints=a.save_checkpoints, large_definition=a.acs_large_definition)


def cmd_theory(a, smoke=False):
    from paperrepro.revised import theory as T
    T.exact_frontier(smoke=smoke)
    T.ci_probe(smoke=smoke)
    T.semisynthetic(smoke=smoke, folds=a.folds, time_budget_sec=_budget(a))


def cmd_analyze(a, smoke=False):
    from paperrepro.revised import analysis as AN, config as C
    names = (BINARY + ACS + ["Adult-CI"]) if a.dataset in (None, "all") else [a.dataset]
    for n in names:
        if not AN.results_path(n, smoke, root=a.out_root).exists():
            print(f"analyze: no results for {n} yet")
            continue
        res = AN.analyze(n, smoke, root=a.out_root)
        print(f"analyze {n}: " + ", ".join(f"{k}={len(v)}" for k, v in res.items() if v is not None))
    AN.meta_tables(smoke=smoke, root=a.out_root)


def cmd_meta(a, smoke=False):
    from paperrepro.revised import analysis as AN
    print("meta tables ->", AN.meta_tables(smoke=smoke, root=a.out_root))


def cmd_regression(a, smoke=False):
    from paperrepro.revised import regression as RG
    RG.run(a.dataset or "COMPAS", fold=(a.folds or [0])[0])


def cmd_smoke(a, smoke=True):
    a.dataset, a.which = None, None
    a.folds = None
    for f in (cmd_meta, cmd_binary, cmd_acs, cmd_theory, cmd_analyze):
        print(f"==== smoke {f.__name__} ====", flush=True)
        f(a, smoke=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["binary", "acs", "theory", "analyze", "meta", "regression", "smoke"])
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--which", default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-fidelity", action="store_true")
    ap.add_argument("--n-perm", type=int, default=None)
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("--celeba-root", default=None)
    ap.add_argument("--celeba-cache", default=None)
    ap.add_argument("--blocks", nargs="+", help="Optional experiment blocks: erm cmi expgrad threshold fermi fairproj frtrain_full ...")
    ap.add_argument("--out-root", help="Separate output root for fresh reviewer experiments")
    ap.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads (default: 4)")
    ap.add_argument("--skip-score-probe", action="store_true", help="Skip optional A9 auxiliary score classifiers; retain all CMI/bias/EO metrics")
    ap.add_argument("--save-checkpoints", action="store_true", help="Save reloadable fitted models and numeric parameter CSVs; refit old caches lacking checkpoints")
    ap.add_argument("--acs-large-definition", choices=["paper", "notebook"], default="paper",
                    help="ACS-large: manuscript20class/9group task (default) or historical notebook10class/8group task")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    t0 = time.time()
    {"binary": cmd_binary, "acs": cmd_acs, "theory": cmd_theory, "analyze": cmd_analyze, "meta": cmd_meta,
     "regression": cmd_regression, "smoke": cmd_smoke}[a.what](a, smoke=a.smoke or a.what == "smoke")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
