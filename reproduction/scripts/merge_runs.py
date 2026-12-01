#!/usr/bin/env python3
"""Merge the per-candidate CSVs written by the core and author-code passes into the two tables the analysis reads.

    python scripts/merge_runs.py                 # after step 2 of scripts/run_all_experiments.sh
    python scripts/merge_runs.py --from-merged   # rebuild only the comparison table from results/rr9t_revision/*/results.csv

Writes
  results/rr9t_revision/<dataset>/results.csv          core + author-code candidates (read by final_results.final_rows)
  results/comparison/new_comparison_all_datasets.csv   the same candidates with a source column (read by the figure
                                                       notebook); the orig_* columns, which compared with the results of
                                                       the first submission, are left empty
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paperrepro.revised import config as C  # noqa: E402

DATASETS = ["COMPAS", "ACS", "Adult", "Bank", "CelebA", "ACS-large"]
CORE, AUTHOR = ROOT / "results" / "rr9t_revision", ROOT / "results" / "rr9t_author_comparison"
CORE_SCHEMA, AUTHOR_SCHEMA = "revised-rr9t-v2", "author-rr9t-v1"
AUTHOR_METHODS = {"FairDRO (author-code port)", "FairDummy (author-code port)",
                  "InfoFair EO (author-code adaptation)", "InfoFair SP (author-code port)"}
METRICS = ["acc", "auroc", "eo_gap", "eo_l2", "eopp_gap", "mi_yhat_y", "cmi_yhat_z_given_y"]
KEY = ["method", "lambda", "fold", "policy", "split"]


def normalise(d):
    d["label"] = d.method.map(C.label)
    d["family"] = d.method.map(C.family)
    d["variant"] = d.method.map(lambda m: C.VARIANT.get(m, "baseline"))
    return d


def run_csvs(root, ds, schema):
    return sorted(p for p in (root / ds / "runs" / schema).glob("fold*/*.csv") if p.stat().st_size > 0)


def comparison(frames):
    new = pd.concat(frames, ignore_index=True, sort=False)
    new["lambda"] = pd.to_numeric(new["lambda"], errors="coerce")
    new["fold"] = pd.to_numeric(new["fold"], errors="coerce").fillna(-1).astype(int)
    lk = new["lambda"].fillna(-1.0).round(8)
    if new.assign(_lk=lk).duplicated(["dataset", "method", "_lk", "fold", "policy", "split"]).any():
        raise SystemExit("duplicate candidates")
    vkeys = set(new.loc[new.split == "val", ["dataset", "method", "lambda", "fold", "policy"]]
                .itertuples(index=False, name=None))
    new["validation_available"] = [k in vkeys for k in new[["dataset", "method", "lambda", "fold", "policy"]]
                                   .itertuples(index=False, name=None)]
    new["role"] = np.where(new.validation_available, "validation-selectable", "test only (descriptive)")
    new["original_reused"] = False
    for m in METRICS:
        new["orig_" + m] = np.nan
    for m in METRICS:
        new["new_minus_orig_" + m] = np.nan
    front = ["dataset", "source", "role", "method", "label", "family", "variant", "lambda", "fold", "policy", "split"]
    front += METRICS + ["original_reused"] + ["orig_" + m for m in METRICS] + ["new_minus_orig_" + m for m in METRICS]
    front = [c for c in front if c in new.columns]
    new = new[front + [c for c in new.columns if c not in front]]
    order = {d: i for i, d in enumerate(DATASETS)}
    return new.sort_values(["dataset", "method", "lambda", "fold", "policy", "split"],
                           key=lambda s: s.map(order) if s.name == "dataset" else s, kind="stable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-merged", action="store_true")
    a = ap.parse_args()
    frames = []
    for ds in DATASETS:
        if a.from_merged:
            d = pd.read_csv(CORE / ds / "results.csv", low_memory=False)
            d["dataset"] = ds
            d["source"] = np.where(d.method.isin(AUTHOR_METHODS), "new run: author-code port", "new run: core")
            frames.append(d)
            continue
        parts = []
        for root, schema, src in ((CORE, CORE_SCHEMA, "new run: core"), (AUTHOR, AUTHOR_SCHEMA, "new run: author-code port")):
            for p in run_csvs(root, ds, schema):
                parts.append(normalise(pd.read_csv(p, low_memory=False)).assign(
                    source=src, source_file=str(p.relative_to(ROOT))))
        if not parts:
            print(f"{ds}: no run CSVs found, skipped")
            continue
        d = pd.concat(parts, ignore_index=True, sort=False)
        if d.duplicated(KEY).any():
            raise SystemExit(f"{ds}: duplicate candidates")
        d.drop(columns=["source", "source_file"]).to_csv(CORE / ds / "results.csv", index=False)
        print(f"{ds}: {len(d)} rows -> {(CORE / ds / 'results.csv').relative_to(ROOT)}")
        frames.append(d.assign(dataset=ds))
    out = ROOT / "results" / "comparison" / "new_comparison_all_datasets.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    comparison(frames).to_csv(out, index=False)
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
