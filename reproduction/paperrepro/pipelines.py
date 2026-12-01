"""
The exact call sequences that produced the paper's result files, reconstructed from the saved
execution counts of the original notebooks (see original_snapshot/ and METHOD_AUDIT.md).

Binary benchmarks (Binary_results/results_<D>_sensitive.csv -> paper Figs 1-4, Tables 5-8):
  Adult : run_pareto_frontiers -> run_adv_fr_only (replaces Adversarial, FR-Train)
          -> run_cmi_only (replaces CMI) -> run_fairdummy_only(8**linspace(0,10,11))
  COMPAS: run_pareto_frontiers -> run_fairdummy_only            (run_adv_fr_only never executed)
  Bank  : run_pareto_frontiers -> refresh_erm_baselines_in_df -> run_adv_fr_only -> run_fairdummy_only
  CelebA: run_pareto_frontiers -> run_fairdummy_only            (run_adv_fr_only never executed)
ACS (paper Fig 5 / Table 9 = Binary_results/results_Folk_sensitive.csv):
  'EO_Comparison_Mutivariate copy' cell 13: complete-case loader (CA, NY, TX), 21 lambdas,
  60 epochs, batch 2048, lr 1e-3, seed 42.
ACS-large (paper Fig 6 = Binary_results/results_ACS_sensitive.csv
           = acs_occ_results_paper_ready/main_comparison_soft_and_hard_metrics.csv):
  'EO_Comparison_Mutivariate copy 2' cell 15: 10 states, OCCP//1000, collapse_rare_z=False,
  min_z_count=50 -> 1,015,122 rows, 10 classes, 8 groups (NOT the 576K / 20 / 9 of Table 1).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

LAMDAS_BINARY = np.linspace(0.0, 1.0, 11)
LAMDAS_FAIRDUMMY = 8 ** np.linspace(0.0, 10.0, 11)
DET = dict(policy_mode="both", deterministic_mode="global", det_fairness="eo_gap", det_power=1, det_grid=256)


def _subset(lists, folds):
    if folds is None:
        return lists
    return tuple([L[i] for i in folds] for L in lists)


def reproduce_binary(dataset: str, out_dir, folds=None, **load_kw) -> pd.DataFrame:
    """Re-run the original binary pipeline for one dataset; writes results_<dataset>_sensitive.csv."""
    from . import _orig_binary as B
    from . import data as D
    if dataset == "COMPAS":                      # the original pipeline used the swapped COMPAS split
        load_kw.setdefault("split", "original")
    lists = _subset(D.load(dataset, **load_kw), folds)
    t0 = time.time()
    if dataset == "Adult":
        df = B.run_pareto_frontiers(*lists, LAMDAS=LAMDAS_BINARY)
        new = B.run_adv_fr_only(*lists, seed=42, use_normalized_tradeoff=False, **DET)
        df = B.replace_methods(df, new, methods=("Adversarial", "FR-Train"))
        new = B.run_cmi_only(*lists, LAMDAS=LAMDAS_BINARY, seed=42, **DET)
        df = B.replace_methods(df, new, methods=("CMI",))
        new = B.run_fairdummy_only(*lists, LAMDAS=LAMDAS_FAIRDUMMY, seed=42, **DET)
        df = B.replace_methods(df, new, methods=("FairDummy",))
    elif dataset == "COMPAS":
        df = B.run_pareto_frontiers(*lists, LAMDAS=LAMDAS_BINARY, seed=42)
        new = B.run_fairdummy_only(*lists, LAMDAS=LAMDAS_FAIRDUMMY, seed=42, **DET)
        df = B.replace_methods(df, new, methods=("FairDummy",))
    elif dataset == "Bank":
        df = B.run_pareto_frontiers(*lists, LAMDAS=LAMDAS_BINARY, seed=42)
        df = B.refresh_erm_baselines_in_df(df, *lists, seed=42, det_fairness="eo_gap", det_power=1, det_grid=256)
        new = B.run_adv_fr_only(*lists, seed=42, use_normalized_tradeoff=False, **DET)
        df = B.replace_methods(df, new, methods=("Adversarial", "FR-Train"))
        new = B.run_fairdummy_only(*lists, LAMDAS=LAMDAS_FAIRDUMMY, seed=42, **DET)
        df = B.replace_methods(df, new, methods=("FairDummy",))
    elif dataset == "CelebA":
        df = B.run_pareto_frontiers(*lists, LAMDAS=LAMDAS_BINARY)
        new = B.run_fairdummy_only(*lists, LAMDAS=LAMDAS_FAIRDUMMY, seed=42, **DET)
        df = B.replace_methods(df, new, methods=("FairDummy",))
    else:
        raise ValueError(dataset)
    if folds is not None:  # the runners number folds 0..len-1 within the subset
        df["fold"] = df["fold"].map(dict(enumerate(folds)))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"results_{dataset}_sensitive.csv", index=False)
    print(f"{dataset}: {len(df)} rows in {(time.time() - t0) / 60:.1f} min -> {out}")
    return df


def reproduce_acs(which: str, out_dir, folds=None) -> pd.DataFrame:
    """which = 'ACS' (paper Fig 5 / Table 9) or 'ACS-large' (paper Fig 6)."""
    from . import _orig_acs as A
    if which == "ACS":
        from ._orig_acs_loader_small import build_acs_occ_folds
        data = build_acs_occ_folds(states=("CA", "NY", "TX"), year="2018", sensitive_col="RAC1P",
                                   max_n=120_000, top_k_occ=20, n_folds=5, seed=42)
    elif which == "ACS-large":
        from ._orig_acs_loader_large import build_acs_occ_folds
        data = build_acs_occ_folds(states=("CA", "NY", "TX", "FL", "IL", "PA", "OH", "GA", "NC", "MI"),
                                   year="2018", sensitive_col="RAC1P", top_k_occ=20, occ_group_divisor=1000,
                                   min_y_count=50, min_z_count=50, collapse_rare_z=False,
                                   require_complete_yz=False, max_n=None, n_folds=5, seed=42)
    else:
        raise ValueError(which)
    *lists, meta = data
    A.N_CLASSES = meta["n_classes"]; A.N_GROUPS = meta["n_groups"]      # notebook globals
    lists = _subset(tuple(lists), folds)
    t0 = time.time()
    df = A.run_pareto_frontiers_acs_occ(*lists, LAMDAS=np.linspace(0.0, 1.0, 21), seed=42,
                                        epochs=60, batch_size=2048, lr=1e-3)
    if folds is not None:
        df["fold"] = df["fold"].map(dict(enumerate(folds)))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    name = "results_Folk_sensitive.csv" if which == "ACS" else "results_ACS_sensitive.csv"
    df.to_csv(out / name, index=False)
    print(f"{which}: n_classes={meta['n_classes']} n_groups={meta['n_groups']} X={meta.get('final_shape')} "
          f"{len(df)} rows in {(time.time() - t0) / 60:.1f} min -> {out / name}")
    return df
