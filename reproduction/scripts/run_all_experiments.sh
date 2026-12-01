#!/usr/bin/env bash
# Re-run every experiment of the paper from the raw data, then rebuild all figures and tables.
#
#   bash scripts/run_all_experiments.sh            # WORKERS=8 by default; each fit uses one CPU thread
#   WORKERS=16 bash scripts/run_all_experiments.sh
#
# Cost on the reference machine (Apple-silicon laptop, CPU only): about 60 CPU-hours for the results in the main
# text and appendix tables, plus about 90 CPU-hours for the ACSOccupation-Large sampling ablation (Appendix D.6).
# ACS needs ~16 GB RAM. CelebA needs the ResNet18 embedding cache (data/README.md). Every step resumes: finished
# candidates are skipped when a step is restarted. This OVERWRITES the shipped per-candidate results in results/.
set -euo pipefail
cd "$(dirname "$0")/.."
W="${WORKERS:-8}"
export PAPERREPRO_DEVICE=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
export MPLBACKEND=Agg PYTHONHASHSEED=0 MPLCONFIGDIR="${TMPDIR:-/tmp}/mplconfig"
CELEBA=data/celeba_raw/celeba_original_resnet18.npz
BINARY_BLOCKS="erm cmi expgrad threshold fermi fairproj frtrain_full adv_fr fairdro infofair fairdummy"
ACS_BLOCKS="erm anchor cmi fermi fairproj adv_fr fairdro infofair"
COMMON="--threads 1 --n-perm 30 --skip-score-probe --save-checkpoints --out-root results/rr9t_revision"

run_parallel() {   # run the commands read from stdin, $W at a time
  xargs -P "$W" -I{} bash -c '{}'
}

JOBS="$(mktemp)"
echo "== 1. core pass: every paper method on every dataset and outer fold (run_revised.py)"
{
  for ds in COMPAS Adult Bank CelebA; do
    extra=""; [ "$ds" = CelebA ] && extra="--celeba-cache $CELEBA"
    for f in 0 1 2 3 4; do
      echo "python -u -B run_revised.py binary --dataset $ds --folds $f --blocks $BINARY_BLOCKS $COMMON $extra > results/log_core_${ds}_$f.txt 2>&1"
    done
  done
  for f in 0 1 2 3 4; do
    echo "python -u -B run_revised.py acs --which ACS --folds $f --blocks $ACS_BLOCKS $COMMON > results/log_core_ACS_$f.txt 2>&1"
    echo "python -u -B run_revised.py acs --which ACS-large --folds $f --blocks $ACS_BLOCKS $COMMON --acs-large-definition paper > results/log_core_ACS-large_$f.txt 2>&1"
  done
} > "$JOBS"; mkdir -p results; run_parallel < "$JOBS"

echo "== 2. author-code pass: closer-to-original FairDRO, InfoFair and Fair Dummies versions"
for ds in COMPAS Adult Bank CelebA ACS ACS-large; do
  for f in 0 1 2 3 4; do
    echo "python -u -B -m paperrepro.revised.author_comparisons --dataset $ds --fold $f --root results/rr9t_author_comparison --threads 1 --n-perm 30 > results/log_author_${ds}_$f.txt 2>&1"
  done
done | run_parallel
python scripts/merge_runs.py

echo "== 3. decision rules of multiplier methods on the common lambda_det scale; ExpGrad soft mixture"
python -u -B tools/recompute_operating_points.py
python -u -B tools/compute_expgrad_soft_mixture.py

echo "== 4. FR-Train (EO + robust) and FairDRO author port; FERMI and FairProjection released-code recipes"
python -u -B tools/run_retrain_fixes.py --fixes frtrain fairdro --workers "$W"
python -u -B tools/run_faithful_baselines.py --methods fermi fairproj --workers "$W"

echo "== 5. Adversarial-style with the separation (label-conditioned) adversary"
python -u -B tools/run_separation_adversary.py --workers "$W"

echo "== 6. ACSOccupation-Large: CMI with the penalty on 32,768 rows (main result) and the stratified arm (ablation)"
ALPHAS=$(python -c "print(' '.join(f'{0.05*i:.2f}' for i in range(1, 21)))")
python -u -B tools/run_cmi_batch_ablation.py --arms est32768 stratgb32 --alphas $ALPHAS --workers "$W"

echo "== 7. ACSOccupation-Large baselines on 32,768 rows (FR-Train-style, Adversarial-style: main result) and their sampling ablation"
python -u -B tools/run_baseline_batch_ablation.py --methods fr fermi advsep --arms est32768 strat32 --workers "$W"
python -u -B tools/check_penalty_bias.py

echo "== 8. figures and tables (as in reproduce_from_results.sh, but the bias and resampling checks are recomputed)"
python tools/build_manuscript_figures_notebook.py
python scripts/run_notebook.py notebooks/R3_manuscript_figures.ipynb
python tools/build_rr9t3_tables.py --methods paper --constraint cmi --budget 0.001 --placement r3
python tools/check_estimator_rates.py
python tools/score_distribution_check.py --src rr9t3_paper_cmi --export-counts results/shipped/score_bin_counts.npz
python tools/penalty_bias_table.py
python tools/plot_baseline_batch_ablation.py
python scripts/collect_paper_files.py
echo "done; compare with the shipped numbers: python scripts/compare_with_expected.py --rtol 1e-3 --atol 1e-5"
rm -f "$JOBS"
