"""
Distribution-level separation at the selected operating points (binary tasks).

The soft-count statistic depends on a policy only through the cell means E[P | Y=y, Z=z]. A policy can make those
means equal across groups while the distribution of P still differs across groups. For every selected test policy
(compact_tables_selected_by_fold.csv of a table build) this computes, on the same test fold,
  * the soft-count CMI (as reported),
  * the binned-score CMI I(B(P_1); Z | Y), B = 10 equal-width bins of the positive-class probability, with its
    hard-count leading bias (occupied cells) subtracted,
and summarizes them per method and policy.

    python tools/score_distribution_check.py --src rr9t3_paper_cmi                       # from the prediction archives
    python tools/score_distribution_check.py --export-counts results/shipped/score_bin_counts.npz
    python tools/score_distribution_check.py --counts results/shipped/score_bin_counts.npz

For each policy and fold the public archive stores a 2 x 2 x 10 contingency table
(true label, sensitive group, score bin). These counts suffice for both the empirical
CMI and its occupied-cell bias correction. The CSV summary is in thousandths of a nat.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paperrepro.revised.final_results import archive_path                    # noqa: E402
from paperrepro.revised.prediction_archives import load_prediction_archive   # noqa: E402

BINS = 10


def score_bin_counts(b, y, z, B, G):
    counts = np.zeros((2, G, B), dtype=np.int64)
    np.add.at(counts, (y, z, b), 1)
    return counts


def cmi_from_counts(counts):
    n = counts.sum()
    J = counts / n
    H = lambda a: -(a[a > 0] * np.log(a[a > 0])).sum()
    raw = H(J.sum(1)) + H(J.sum(2)) - H(J.sum((1, 2))) - H(J)
    occ = 0.0
    for yy in range(2):
        cells = J[yy]
        occ += max((cells > 0).sum() - (cells.sum(0) > 0).sum() - (cells.sum(1) > 0).sum() + 1, 0)
    return raw, raw - occ / (2 * n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="rr9t3_paper_cmi")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--counts", help="read the public archive of label/group/bin counts")
    source.add_argument("--bins", help="read a row-level bin archive from the original supplement")
    ap.add_argument("--export-bins", default=None, help="also write the score bins to this .npz")
    ap.add_argument("--export-counts", help="write the aggregate counts to this .npz")
    a = ap.parse_args()
    if a.counts and a.export_bins:
        ap.error("Exporting row-level bins requires row-level input.")
    src = ROOT / "results" / "manuscript_figures" / a.src
    ev = pd.read_csv(src / "compact_tables_selected_by_fold.csv", low_memory=False)
    ev = ev[~ev.dataset.str.startswith("ACS")]
    saved = np.load(a.counts or a.bins) if a.counts or a.bins else None
    export = {}
    counts_by_policy = {}
    rows = []
    for r in ev.itertuples():
        key = f"{r.dataset}|{r.method}|{r.policy}|{int(r.fold)}"
        fkey = f"{r.dataset}|{int(r.fold)}"
        if a.counts:
            counts = saved[key]
        else:
            if a.bins:
                b, y, z = saved["bins/" + key], saved["y/" + fkey], saved["z/" + fkey]
            else:
                with load_prediction_archive(archive_path(r.prediction_archive)) as arc:
                    q = arc["pmf"].astype(float)
                    y, z = arc["y"].astype(int).ravel(), arc["z"].astype(int).ravel()
                q = q / q.sum(1, keepdims=True)
                b = np.minimum((q[:, 1] * BINS).astype(int), BINS - 1)
            counts = score_bin_counts(b, y, z, BINS, 2)
            if a.export_bins:
                export["bins/" + key] = b.astype(np.uint8)
                if "y/" + fkey in export and not (np.array_equal(export["y/" + fkey], y)
                                                  and np.array_equal(export["z/" + fkey], z)):
                    raise ValueError(f"test labels differ across policies of {fkey}")
                export["y/" + fkey], export["z/" + fkey] = y.astype(np.uint8), z.astype(np.uint8)
        if a.export_counts:
            counts_by_policy[key] = counts
        raw, corr = cmi_from_counts(counts)
        rows.append({"dataset": r.dataset, "method": r.method, "policy": r.policy, "fold": r.fold,
                     "soft_cmi": r.cmi_raw, "binned_cmi_raw": raw, "binned_cmi_corrected": corr})
    if saved is not None:
        saved.close()
    if a.export_counts:
        np.savez_compressed(a.export_counts, **counts_by_policy)
    if a.export_bins:
        np.savez_compressed(a.export_bins, **export)
    d = pd.DataFrame(rows)
    d.to_csv(src / "score_distribution_check_by_fold.csv", index=False)
    s = (d.groupby(["dataset", "policy", "method"])[["soft_cmi", "binned_cmi_corrected"]].mean() * 1e3).round(3)
    s.to_csv(src / "score_distribution_check.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
