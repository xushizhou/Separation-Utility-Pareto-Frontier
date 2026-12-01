"""
Deterministic operating points on one scale for every binary score model (no retraining).

Each binary score model's deterministic rule is a global threshold chosen on the same-fold validation split by
    accuracy - lambda_det * EO gap   (paperrepro/revised/thresholds.py, the original criterion).
The original code set lambda_det to the method's user-facing knob, which was a value in [0, 1] for every
method of the submitted paper (alpha for CMI/FairDRO/InfoFair and alpha for Adversarial/FR-Train, trained with
multiplier alpha/(1-alpha)). After correction C2 and the added baselines, several knobs are multipliers or radii
(up to 1e3, 1e9 for the original FairDummy grid), so lambda_det left [0, 1] and pushed thresholds to constant
predictions. This script restores one scale:

    lambda_det = v           for knobs already in [0, 1] (alpha, mixture weights)   -> rows unchanged
    lambda_det = v / (1 + v) for multipliers / radii                                -> rows recomputed here

which is exactly the original mapping for Adversarial and FR-Train (alpha = v/(1+v) <=> v = alpha/(1-alpha)).
Only the threshold changes: the saved validation and test scores of the randomized rows are reused, so the
trained models are untouched. Every recomputed row goes through the shared evaluator (_bin_metrics + _extras:
soft-count MI/CMI, bias diagnostics, permutation null with the original seeds). As a parity check, the script
first recomputes each stored deterministic test row with the OLD lambda_det and records the difference.

    python tools/recompute_operating_points.py            # COMPAS Adult Bank CelebA
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperrepro import _orig_binary as B                                   # noqa: E402
from paperrepro.revised import config as C, evaluate as E                  # noqa: E402
from paperrepro.revised.prediction_archives import load_prediction_archive  # noqa: E402
from paperrepro.revised.thresholds import best_threshold_fair             # noqa: E402

OUT = ROOT / "results" / "rr9t_operating_points"
DATASETS = ("COMPAS", "Adult", "Bank", "CelebA")
SOURCES = {"core": ROOT / "results" / "rr9t_revision"}
# knob -> lambda_det
UNIT_SCALE = {"CMI", "FairDRO", "InfoFair", "CMI (X)", "FR-Train EO+robust [adaptation]",
              "FR-Train SP+robust [adaptation]", "FairDummy (author-code port)", "HGR"}
MULTIPLIER = {"Adversarial", "FR-Train", "FERMI", "FairDummy", "FairDRO (author-code port)",
              "InfoFair EO (author-code adaptation)", "InfoFair SP (author-code port)"}
RULE = "same-fold validation threshold maximizing accuracy - lambda_det * EO gap; lambda_det = v/(1+v) for multiplier knobs"


def lambda_det(method, v):
    if not np.isfinite(v):
        return 0.0
    return float(v) / (1.0 + float(v)) if method in MULTIPLIER else float(v)


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def local(path):
    p = Path(str(path))
    return p if p.exists() else ROOT / str(path).split("rebuttal_experiments/", 1)[-1]


def scores(path):
    with load_prediction_archive(local(path)) as a:
        return a["pmf"][:, 1].astype(float), a["y"].astype(int).ravel(), a["z"].astype(int).ravel()


def det_rows(dataset, df, method, n_perm, parity):
    rows, checks = [], []
    out_dir = OUT / dataset
    g = df[df.method == method]
    for (lam, fold), h in g.groupby(["lambda", "fold"]):
        get = lambda pol, split: h[(h.policy == pol) & (h.split == split)].iloc[0]
        rv, rt = get("randomized", "val"), get("randomized", "test")
        sv, yv, zv = scores(rv.prediction_archive)
        st, yt, zt = scores(rt.prediction_archive)
        if parity:   # old rule must reproduce the stored row
            old = get("deterministic", "test")
            t_old = best_threshold_fair(yv, zv, sv, float(lam))
            m = E._bin_metrics(B, B._one_hot_from_scores(st, t_old), yt, zt, old.auroc, True)
            checks.append({"dataset": dataset, "method": method, "lambda": lam, "fold": fold,
                           "threshold_diff": abs(t_old - old.threshold),
                           "metric_diff": max(abs(m["acc"] - old.acc), abs(m["mi_yhat_y"] - old.mi_yhat_y),
                                              abs(m["eo_gap"] - old.eo_gap))})
        ld = lambda_det(method, float(lam))
        thr = best_threshold_fair(yv, zv, sv, ld)
        ctx = E.FoldCtx(dataset, int(fold), 2, 2, None, None, None, None, None, None, None, None, None,
                        n_perm=n_perm, probe=False)
        ctx.extra["predictions_dir"] = out_dir / "predictions"
        for split, s, y, z in (("test", st, yt, zt), ("val", sv, yv, zv)):
            old = get("deterministic", split)
            r = old.to_dict()
            pdet = B._one_hot_from_scores(s, thr)
            r.update(E._bin_metrics(B, pdet, y, z, old.auroc, True))
            r = E._extras(ctx, r, pdet, y, z)
            r.update({"threshold": thr, "lambda_det": ld, "lambda_det_previous": float(lam),
                      "operating_point_rule": RULE, "prediction_archive": rel(r["prediction_archive"]),
                      "source": "recomputed deterministic operating point (saved scores; no retraining)"})
            rows.append(r)
    return rows, checks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--n-perm", type=int, default=30)
    p.add_argument("--no-parity", action="store_true")
    a = p.parse_args()
    for dataset in a.datasets:
        t0 = time.perf_counter()
        df = pd.read_csv(SOURCES["core"] / dataset / "results.csv", low_memory=False)
        rows, checks = [], []
        for method in sorted(MULTIPLIER & set(df.method)):
            r, c = det_rows(dataset, df, method, a.n_perm, not a.no_parity)
            rows += r; checks += c
        (OUT / dataset).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(OUT / dataset / "deterministic_rows.csv", index=False)
        pd.DataFrame(checks).to_csv(OUT / dataset / "parity_check.csv", index=False)
        worst = max((c["metric_diff"] for c in checks), default=float("nan"))
        print(f"[{dataset}] {len(rows)} rows in {time.perf_counter() - t0:.0f}s; "
              f"old-rule parity max |diff| = {worst:.1e}", flush=True)
    parts = [pd.read_csv(f, low_memory=False) for f in sorted(OUT.glob("*/deterministic_rows.csv"))]
    pd.concat(parts, ignore_index=True).to_csv(OUT / "deterministic_rows.csv", index=False)
    checks = [pd.read_csv(f) for f in sorted(OUT.glob("*/parity_check.csv")) if f.stat().st_size > 1]
    if checks:
        pd.concat(checks, ignore_index=True).to_csv(OUT / "parity_check.csv", index=False)
    (OUT / "README.json").write_text(json.dumps({
        "rule": RULE, "multiplier_methods": sorted(MULTIPLIER), "unit_scale_methods": sorted(UNIT_SCALE),
        "source": "randomized validation/test score archives of results/rr9t_revision", "n_perm": a.n_perm,
        "replaces": "deterministic rows (test and val) of the multiplier methods"}, indent=2) + "\n")
    print("wrote", rel(OUT / "deterministic_rows.csv"))


if __name__ == "__main__":
    main()
