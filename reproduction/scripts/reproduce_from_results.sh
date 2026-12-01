#!/usr/bin/env bash
# Rebuild the main figures and numerical appendix results from the shipped per-candidate results.
# No training; about 1-2 minutes on one CPU core. Outputs: results/manuscript_figures/,
# results/rr9t_cmi_batch_ablation/summary/, results/rr9t_baseline_batch_ablation/summary/, and paper_files/
# (the files under the names the manuscript uses). The last step compares everything with expected/.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONHASHSEED=0
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mplconfig}"

echo "== candidate table read by the figure notebook (from results/rr9t_revision/*/results.csv)"
python scripts/merge_runs.py --from-merged

echo "== figures (Figures 1-5 and appendix figures; Table: adaptations vs closer versions)"
python tools/build_manuscript_figures_notebook.py
python scripts/run_notebook.py notebooks/R3_manuscript_figures.ipynb

echo "== compact operating-point tables and bias diagnostics (Appendix D.4)"
python tools/build_rr9t3_tables.py --methods paper --constraint cmi --budget 0.001 --placement r3

echo "== resampling check of Proposition 3.1 (summary of the shipped per-policy resampling results)"
python tools/check_estimator_rates.py --summarize-only

echo "== sampled-label versus binned-score CMI (score-level table, Appendix on the probability vector)"
python tools/score_distribution_check.py --src rr9t3_paper_cmi --counts results/shipped/score_bin_counts.npz

echo "== ACSOccupation-Large sampling ablation (Appendix D.6)"
python tools/penalty_bias_table.py
python tools/plot_baseline_batch_ablation.py

echo "== collect the files used by the manuscript and compare with expected/"
python scripts/collect_paper_files.py
python scripts/compare_with_expected.py
