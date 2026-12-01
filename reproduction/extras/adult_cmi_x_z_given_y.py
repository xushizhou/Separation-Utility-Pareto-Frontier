#!/usr/bin/env python3
"""Plug-in estimate of I(X;Z|Y) on Adult (Section 4.2.3), where X = (age decade, years of education) is discrete.

    python extras/adult_cmi_x_z_given_y.py [--data data/experiment_data_adult]

Reports the plug-in value with the hard-count (Miller-Madow, occupied-cell) correction on the full data and on each
training fold, H(Z|Y) (the largest possible value of I(X;Z|Y)), and a within-Y permutation null.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def cmi(x, z, y):
    d = pd.DataFrame({"x": x, "z": z, "y": y})
    n, tot, mm = len(d), 0.0, 0
    for _, g in d.groupby("y"):
        J = pd.crosstab(g.x, g.z).values.astype(float)
        J /= J.sum()
        px, pz = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
        m = J > 0
        tot += len(g) / n * (J[m] * np.log(J[m] / (px @ pz)[m])).sum()
        mm += max((J > 0).sum() - (J.sum(1) > 0).sum() - (J.sum(0) > 0).sum() + 1, 0)
    return tot, tot - mm / (2 * n)


def xyz(df):
    x = df["Age (decade)"].astype(str) + "|" + df["Education Years"].astype(str)
    return x.values, (df.Gender.str.strip() == "Male").astype(int).values, df["Income Binary"].values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "experiment_data_adult")
    a = ap.parse_args()
    full = pd.concat([pd.read_csv(a.data / "train_0.csv"), pd.read_csv(a.data / "test_0.csv")])
    x, z, y = xyz(full)
    raw, corr = cmi(x, z, y)
    hzy = sum((y == v).mean() * -(p * np.log(p) + (1 - p) * np.log(1 - p)) for v in np.unique(y) for p in [z[y == v].mean()])
    print(f"n={len(full)} distinct X={len(set(x))} plug-in={raw:.4f} corrected={corr:.4f} "
          f"H(Z|Y)={hzy:.4f} share={corr / hzy:.2%}")
    for k in range(5):
        print("training fold", k, [round(v, 4) for v in cmi(*xyz(pd.read_csv(a.data / f"train_{k}.csv")))])
    rng = np.random.default_rng(0)
    null = []
    for _ in range(100):
        zp = z.copy()
        for v in np.unique(y):
            ii = np.flatnonzero(y == v)
            zp[ii] = z[rng.permutation(ii)]
        null.append(cmi(x, zp, y)[1])
    print("within-Y permutation null (corrected): mean %.5f, 95th percentile %.5f" % (np.mean(null), np.percentile(null, 95)))


if __name__ == "__main__":
    main()
