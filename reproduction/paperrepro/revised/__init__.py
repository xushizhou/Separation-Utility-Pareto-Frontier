"""
paperrepro.revised -- the paper's ORIGINAL experiment (paperrepro._orig_*) with a minimal, named set
of corrections (C1-C5) and additions (A6-A12), each tied to a review comment (see config.py).

  binary.run_binary(dataset)      Adult, COMPAS, Bank, CelebA (+ "Adult-CI", semi-synthetic)
  acs.run_acs(which)              "ACS" (paper ACS, complete-case) and "ACS-large"
  theory.ci_probe / semisynthetic / exact_frontier
  analysis.analyze(dataset)       selection on validation, tables, budget attainment, fidelity, ...
  regression.run(dataset, fold)   corrections and additions off == original pipeline

All outputs are CSV files under results/revised/ (see README_REVISED.md); the plot notebook
notebooks/R1_revised_results.ipynb reads only those files.
"""
