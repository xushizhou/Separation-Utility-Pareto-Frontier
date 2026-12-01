"""
Regression test: the revised runners with ALL corrections and additions switched off must reproduce
the original pipeline (paperrepro.pipelines, i.e. the paper's code) row for row.

  python run_revised.py regression --dataset COMPAS --fold 0
  python run_revised.py regression --dataset ACS --fold 0
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

METRICS = ["acc", "auroc", "eo_gap", "eo_l2", "eopp_gap", "mi_yhat_y", "cmi_yhat_z_given_y"]


def _key(df):
    d = df.copy()
    d["lambda"] = pd.to_numeric(d["lambda"], errors="coerce").fillna(-1.0).round(8)
    return d.sort_values(["method", "lambda", "fold", "policy"]).reset_index(drop=True)


def compare(orig: pd.DataFrame, rev: pd.DataFrame) -> dict:
    o = _key(orig)
    r = _key(rev[rev["split"] == "test"]) if "split" in rev else _key(rev)
    m = o.merge(r, on=["method", "lambda", "fold", "policy"], how="outer", suffixes=("_orig", "_rev"), indicator=True)
    both = m[m["_merge"] == "both"]
    diffs = {c: float(np.nanmax(np.abs(both[f"{c}_orig"].astype(float) - both[f"{c}_rev"].astype(float))))
             if len(both) else np.nan for c in METRICS}
    nan_mismatch = int(sum(((both[f"{c}_orig"].isna()) != (both[f"{c}_rev"].isna())).sum() for c in METRICS))
    return {"rows_original": len(o), "rows_revised": len(r), "rows_matched": len(both),
            "only_in_original": int((m["_merge"] == "left_only").sum()),
            "only_in_revised": int((m["_merge"] == "right_only").sum()),
            "nan_pattern_mismatches": nan_mismatch, "max_abs_diff": max(v for v in diffs.values() if np.isfinite(v)) if len(both) else np.nan,
            **{f"maxdiff_{k}": v for k, v in diffs.items()}}


def run(dataset: str, fold: int = 0, *, orig_csv=None, out_root=None) -> pd.DataFrame:
    from .. import pipelines as P
    out_root = Path(out_root) if out_root else C.RESULTS / "regression"
    out_root.mkdir(parents=True, exist_ok=True)
    is_acs = dataset.startswith("ACS")
    # original pipeline (paperrepro): the cached CPU run is reused only on CPU (MPS/CUDA are not bit-reproducible
    # across devices), otherwise it is recomputed once on this device and cached
    from .. import _orig_binary as B
    dev = B.device.type
    name = ("results_Folk_sensitive.csv" if dataset == "ACS" else "results_ACS_sensitive.csv") if is_acs \
        else f"results_{dataset}_sensitive.csv"
    if orig_csv is None and dev == "cpu":
        cand = C.ROOT / "results" / "paperrepro" / f"{dataset}_fold{fold}_cpu" / name
        orig_csv = cand if cand.exists() else None
    if orig_csv is None:
        odir = out_root / f"{dataset}_original_fold{fold}_{dev}"
        if (odir / name).exists():
            orig_csv = odir / name
    if orig_csv is None:
        odir = out_root / f"{dataset}_original_fold{fold}_{dev}"
        orig = (P.reproduce_acs(dataset, odir, folds=[fold]) if is_acs else P.reproduce_binary(dataset, odir, folds=[fold]))
        orig_csv = odir / name
    else:
        orig = pd.read_csv(orig_csv)
    if is_acs:
        from .. import _orig_tables as T
        orig = T.make_folk_binary_style_table(orig, include_original_hard_cols=False)
    # revised runner, everything off
    if is_acs:
        from .acs import run_acs
        rev = run_acs(dataset, out_root / f"{dataset}_revised_off_{dev}", folds=[fold], corrections=(), additions=())
    else:
        from .binary import run_binary
        rev = run_binary(dataset, out_root / f"{dataset}_revised_off_{dev}", folds=[fold], corrections=(), additions=())
    src = "recomputed" if orig_csv is None else str(Path(orig_csv).resolve().relative_to(C.ROOT)) \
        if str(Path(orig_csv).resolve()).startswith(str(C.ROOT)) else Path(orig_csv).name
    res = pd.DataFrame([{"dataset": dataset, "fold": fold, "device": dev, "original_csv": src, **compare(orig, rev)}])
    res.to_csv(out_root / f"regression_{dataset}_fold{fold}_{dev}.csv", index=False)
    print(res.T.to_string(header=False))
    return res
