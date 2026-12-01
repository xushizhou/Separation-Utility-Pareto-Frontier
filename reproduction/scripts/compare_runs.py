#!/usr/bin/env python3
"""Compare freshly trained candidates with the shipped per-candidate results.

    python scripts/compare_runs.py NEW.csv [NEW2.csv ...] --against results/rr9t_revision/COMPAS/results.csv

Rows are matched on (dataset, method, lambda, fold, policy, split). For each method and policy the script reports
the number of matched test rows and the largest absolute difference of the main test metrics. On the reference
software stack the differences are zero; on other stacks small floating-point drift appears and can grow through
training (see README, "Reproducibility"), so differences are reported, not asserted.
"""
import argparse

import pandas as pd

KEY = ["method", "_lk", "fold", "policy", "split"]
METRICS = ["acc", "auroc", "eo_gap", "mi_yhat_y", "cmi_yhat_z_given_y"]


def load(paths):
    d = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    d["_lk"] = pd.to_numeric(d["lambda"], errors="coerce").fillna(-1.0).round(8)
    d["fold"] = pd.to_numeric(d["fold"], errors="coerce").astype(int)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new", nargs="+")
    ap.add_argument("--against", nargs="+", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    a = ap.parse_args()
    new, ref = load(a.new), load(a.against)
    key = KEY + (["dataset"] if "dataset" in new and "dataset" in ref else [])
    ref = ref.drop_duplicates(key)
    m = new.merge(ref, on=key, suffixes=("", "_ref"), how="left", indicator=True, validate="many_to_one")
    unmatched = int((m._merge == "left_only").sum())
    m = m[(m._merge == "both") & (m.split == a.split)]
    rows = []
    for (meth, pol), g in m.groupby(["method", "policy"], sort=True):
        r = {"method": meth, "policy": "decision rule" if pol == "deterministic" else pol, "rows": len(g)}
        for c in METRICS:
            if c in g and c + "_ref" in g:
                r["max|d " + c + "|"] = (pd.to_numeric(g[c], errors="coerce")
                                          - pd.to_numeric(g[c + "_ref"], errors="coerce")).abs().max()
        rows.append(r)
    with pd.option_context("display.width", 220, "display.float_format", "{:.1e}".format):
        print(pd.DataFrame(rows).to_string(index=False))
    print(f"matched {a.split} rows: {len(m)}; new rows without a shipped counterpart: {unmatched}")
    if unmatched or m.empty:
        raise SystemExit("The new results could not all be matched to reference candidates.")


if __name__ == "__main__":
    main()
