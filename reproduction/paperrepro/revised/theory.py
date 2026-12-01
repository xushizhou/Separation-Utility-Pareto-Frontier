"""
A10 theory checks, written as CSV under results/revised/theory/.

  ci_probe      : cross-fitted probe lower bound on I(X; Z | Y) (nats) for every dataset and fold, with a
                  within-Y permutation null and H(Z|Y) for scale -- the assumption of Theorem 2.8
  semisynthetic : Adult with Z redrawn from P(Z | Y) independently of X ("Adult-CI"), so the assumption
                  holds exactly; ERM (X), ERM ([Z|X]), CMI and CMI (X) with the original code (binary runner)
  exact_frontier: exact separation-utility frontier of a discrete problem and the secant-line check
                  (sepfair.experiments.run_exact_frontier; reused from results/E3 when present)
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def theory_dir(smoke=False, root=None) -> Path:
    d = (Path(root) if root else C.RESULTS) / ("smoke" if smoke else "") / "theory"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ci_probe(datasets=("Adult", "COMPAS", "Bank", "ACS", "ACS-large", "Adult-CI"), *, smoke=False, root=None,
             folds=None, max_n=30000):
    from sepfair.diagnostics import conditional_dependence_probe
    from .binary import load_lists
    from .acs import load_acs, _smoke_subsample
    out = theory_dir(smoke, root)
    rows = []
    for ds in datasets:
        try:
            if ds.startswith("ACS"):
                *lists, meta = load_acs(ds, smoke=smoke)
                lists = tuple([np.asarray(a) for a in L] for L in lists)
                if smoke:
                    lists = _smoke_subsample(lists)
                K, G = int(meta["n_classes"]), int(meta["n_groups"])
            else:
                lists = load_lists(ds, smoke=smoke)
                K, G = 2, 2
        except Exception as e:
            print(f"ci_probe: skip {ds} ({type(e).__name__}: {e})")
            continue
        fl = folds if folds is not None else ([0] if smoke else range(len(lists[0])))
        for k in fl:
            X = np.asarray(lists[0][k], np.float32)
            y = np.asarray(lists[1][k]).ravel().astype(int)
            z = np.asarray(lists[2][k]).ravel().astype(int)
            r = conditional_dependence_probe(X, y, z, K, G, max_n=2000 if smoke else max_n, n_null=1 if smoke else 3,
                                             seed=k)
            rows.append({"dataset": ds, "fold": k, "K": K, "G": G, **r,
                         "share_of_H_Z_given_Y": r["I_XZ_given_Y_lower"] / r["H_Z_given_Y"] if r["H_Z_given_Y"] > 0 else np.nan})
            print(f"ci_probe {ds} fold {k}: I_lower={r['I_XZ_given_Y_lower']:.4f} nats "
                  f"({rows[-1]['share_of_H_Z_given_Y']:.1%} of H(Z|Y))", flush=True)
    df = pd.DataFrame(rows)
    if len(df):
        f = out / "ci_probe.csv"
        if f.exists():   # keep the other datasets' rows
            old = pd.read_csv(f)
            df = pd.concat([old[~old["dataset"].isin(df["dataset"].unique())], df], ignore_index=True)
        df.to_csv(f, index=False)
    return df


def semisynthetic(*, smoke=False, root=None, folds=None, time_budget_sec=None):
    from .binary import run_binary
    base = (Path(root) if root else C.RESULTS)
    return run_binary("Adult-CI", base / ("smoke" if smoke else "") / "Adult-CI", folds=folds, smoke=smoke,
                      blocks={"erm", "cmi", "cmi_x"}, fidelity=False, time_budget_sec=time_budget_sec)


def exact_frontier(*, smoke=False, root=None, reuse=True):
    out = theory_dir(smoke, root) / "exact_frontier"
    src = C.ROOT / "results" / "E3" / "exact_frontier"
    if reuse and not smoke and src.exists() and any(src.glob("secant_check_ci*.csv")):
        out.mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.csv"):
            shutil.copy2(f, out / f.name)
        (out / "SOURCE.txt").write_text(f"copied from {src} (sepfair.experiments.run_exact_frontier, full scale)\n")
        return out
    from sepfair import experiments as EX
    EX.run_exact_frontier(out, smoke=smoke)
    return out
