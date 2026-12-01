#!/usr/bin/env python3
"""Execute the code cells of a notebook headlessly, in one namespace, from the notebook's folder.

    python scripts/run_notebook.py notebooks/R3_manuscript_figures.ipynb

Equivalent to "Run All" in Jupyter; figures are written to files, nothing is displayed.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nbformat  # noqa: E402

path = Path(sys.argv[1]).resolve()
nb = nbformat.read(path, as_version=4)
os.chdir(path.parent)                       # the notebook locates the package root from its own folder
ns = {"__name__": "__main__"}
cells = [c for c in nb.cells if c.cell_type == "code"]
for i, cell in enumerate(cells):
    t0 = time.time()
    exec(compile(cell.source, f"<{path.name} cell {i}>", "exec"), ns)
    plt.close("all")
    print(f"--- cell {i + 1}/{len(cells)} done in {time.time() - t0:.1f}s", flush=True)
