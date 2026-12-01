"""
Proposition 3.1 at the training batch size: how biased is the soft-count CMI penalty on m rows?

For a frozen candidate, its validation fold is taken as the population (draws of m rows with replacement are then
i.i.d. from a known law and the predictor is fixed, as in Proposition 3.1). For m in M_GRID we record the mean
plug-in bias E[I_m] - I, its Monte Carlo standard error, the 95% quantile of |I_m - I|, and the leading-bias
prediction b/m (closed form over the law's support), together with the expected number of empty label-group cells.
This is the error of the penalty Algorithm 1 evaluates at a fixed iterate on m freshly drawn rows (here from the
validation law rather than the training law); it says nothing about adaptivity across steps.

    python tools/check_penalty_bias.py
Writes results/rr9t_cmi_batch_ablation/summary/penalty_bias.csv.
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import check_estimator_rates as RC                                        # noqa: E402
import summarize_cmi_batch_ablation as SM                                 # noqa: E402
from paperrepro.revised.final_results import archive_path                 # noqa: E402
from paperrepro.revised.prediction_archives import load_prediction_archive   # noqa: E402
from sepfair.metrics import soft_cmi_bias_estimate                        # noqa: E402

M_GRID = (2048, 8192, 32768)
R = 200
K, G = 20, 9
PICK = {"ERM-Deep ([Z|X])": [None],
        "CMI [minibatch 2,048, paper]": [0.3],
        "CMI [penalty on 32,768 rows, rescaled]": [0.45],      # the candidate selected at validation CMI <= 1e-3
        "FR-Train": [0.9]}


def main():
    allm, erm = SM.assemble("ACS-large", verbose=False)
    d = pd.concat([allm, erm], ignore_index=True)
    d = d[(d.policy == "randomized") & (d.split == "val")]
    rows = []
    for m_name, lams in PICK.items():
        for lam in lams:
            sel = d[(d.method == m_name) & (d["lambda"].isna() if lam is None else np.isclose(d["lambda"], lam))]
            for r in sel.itertuples():
                with load_prediction_archive(archive_path(r.prediction_archive)) as a:
                    q, y, z = a["pmf"].astype(float), a["y"].astype(int).ravel(), a["z"].astype(int).ravel()
                q = q / q.sum(1, keepdims=True)
                cell = y * G + z
                n = len(y)
                I = RC.full_cmi(q, cell, K, G)
                b = float(soft_cmi_bias_estimate(q, y, z, K, G) * n)
                p = np.bincount(cell, minlength=K * G) / n
                rng = np.random.default_rng(zlib.crc32(f"{m_name}|{lam}|{r.fold}".encode()))
                for m in M_GRID:
                    s = RC.draw_cmi(q, cell, K, G, m, R, rng)
                    rows.append({"method": m_name, "lambda": lam, "fold": r.fold, "n": n, "m": m, "I_pop": I, "b": b,
                                 "b_over_m": b / m, "bias": s.mean() - I, "bias_se": s.std(ddof=1) / np.sqrt(R),
                                 "q95_dev": np.quantile(np.abs(s - I), 0.95),
                                 "exp_empty_cells": float(np.exp(-m * p[p > 0]).sum())})
            print(m_name, lam, "done", flush=True)
    out = pd.DataFrame(rows)
    path = SM.SRC / "summary" / "penalty_bias.csv"
    out.to_csv(path, index=False)
    t = out.groupby(["method", "lambda", "m"], dropna=False)[["I_pop", "b", "b_over_m", "bias", "q95_dev",
                                                              "exp_empty_cells"]].mean()
    t["bias/I"] = t.bias / t.I_pop
    t["bias/(b/m)"] = t.bias / t.b_over_m
    print(t.to_string(float_format=lambda v: f"{v:.3g}"))
    print("wrote", path)


if __name__ == "__main__":
    main()
