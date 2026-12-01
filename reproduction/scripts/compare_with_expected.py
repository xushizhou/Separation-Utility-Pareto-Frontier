#!/usr/bin/env python3
"""Compare the regenerated tables and plot data with the copies in expected/.

    python scripts/compare_with_expected.py [--rtol 1e-9] [--atol 1e-12]

CSV files are compared column by column (numbers with a relative tolerance, everything else exactly; a missing
value matches a missing value), JSON files value by value with the same rules, and LaTeX files after whitespace
normalisation. Exit code 1 if anything differs.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "expected"


def _text(series):
    """Cell values as Python strings, with every missing value (NaN, None, pd.NA) as None."""
    return [None if pd.isna(v) else str(v) for v in series.astype(object)]


def _numbers(series):
    """The column as floats if every non-missing value is numeric, else None."""
    x = pd.to_numeric(series, errors="coerce")
    return None if (x.isna() & series.notna()).any() else x.to_numpy(float)


def cmp_csv(a, b, rtol, atol):
    x, y = pd.read_csv(a, low_memory=False), pd.read_csv(b, low_memory=False)
    if list(x.columns) != list(y.columns):
        return f"columns differ: {sorted(set(x.columns) ^ set(y.columns))}"
    if len(x) != len(y):
        return f"row count {len(x)} vs expected {len(y)}"
    for c in x.columns:
        u, v = x[c], y[c]
        uu, vv = _numbers(u), _numbers(v)
        if uu is not None and vv is not None:                 # numbers: tolerance, missing == missing
            ok = np.isclose(uu, vv, rtol=rtol, atol=atol, equal_nan=True)
            if not ok.all():
                i = int(np.flatnonzero(~ok)[0])
                return f"column {c!r}: {int((~ok).sum())} values differ (first: {uu[i]!r} vs {vv[i]!r})"
        else:                                                  # text: exact, missing == missing
            tu, tv = _text(u), _text(v)
            bad = [i for i, (p_, q_) in enumerate(zip(tu, tv)) if p_ != q_]
            if bad:
                return f"column {c!r}: text differs (first: {tu[bad[0]]!r} vs {tv[bad[0]]!r})"
    return None


def same_json(g, e, rtol, atol):
    """Recursive comparison: numbers with tolerance, NaN equal to NaN, everything else exactly."""
    if isinstance(g, dict) and isinstance(e, dict):
        return g.keys() == e.keys() and all(same_json(g[k], e[k], rtol, atol) for k in g)
    if isinstance(g, list) and isinstance(e, list):
        return len(g) == len(e) and all(same_json(p_, q_, rtol, atol) for p_, q_ in zip(g, e))
    num = (int, float)
    if isinstance(g, num) and isinstance(e, num) and not isinstance(g, bool) and not isinstance(e, bool):
        return bool(np.isclose(float(g), float(e), rtol=rtol, atol=atol, equal_nan=True))
    return g == e


def norm(t):
    return " ".join(t.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--atol", type=float, default=1e-12)
    a = ap.parse_args()
    bad = 0
    files = sorted(p for p in EXP.rglob("*") if p.is_file())
    for e in files:
        rel = e.relative_to(EXP)
        g = ROOT / rel
        if not g.exists():
            print(f"MISSING  {rel}")
            bad += 1
            continue
        if e.suffix == ".csv":
            msg = cmp_csv(g, e, a.rtol, a.atol)
        elif e.suffix == ".json":
            same = same_json(json.loads(g.read_text()), json.loads(e.read_text()), a.rtol, a.atol)
            msg = None if same else "JSON content differs"
        else:
            msg = None if norm(g.read_text()) == norm(e.read_text()) else "text differs"
        print(("OK       " if msg is None else "DIFFERS  ") + str(rel) + ("" if msg is None else f"  ({msg})"))
        bad += msg is not None
    print(f"\n{len(files) - bad}/{len(files)} files match expected/")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
