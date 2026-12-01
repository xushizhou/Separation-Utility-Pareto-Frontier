#!/usr/bin/env bash
# Retrain every method of the paper on COMPAS, outer fold 0, in a scratch copy of the package, and compare the new
# per-candidate metrics with the shipped results. About 3-5 minutes on one CPU core.
#
#   bash scripts/smoke_test.sh [WORKDIR]       # default: a new temporary folder
#
# Expected outcome: identical metrics on the stack that trained the shipped COMPAS results (Linux x86-64, Python 3.10,
# environment/requirements-py310.txt); small floating-point drift on other stacks (see README, "Reproducibility").
set -euo pipefail
PKG="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:-$(mktemp -d)}/run"
mkdir -p "$WORK"
( cd "$PKG" && tar cf - --exclude=./.venv --exclude=./results --exclude=./expected --exclude=./paper_files --exclude=./data/2018 --exclude=./data/celeba_raw . ) | ( cd "$WORK" && tar xf - )
mkdir -p "$WORK/results"
cd "$WORK"
export PAPERREPRO_DEVICE=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
export MPLBACKEND=Agg PYTHONHASHSEED=0 MPLCONFIGDIR="${TMPDIR:-/tmp}/mplconfig"
echo "scratch copy: $WORK"

echo "== core pass (all paper methods), COMPAS fold 0"
python -u -B run_revised.py binary --dataset COMPAS --folds 0 \
  --blocks erm cmi expgrad threshold adv_fr fairdro infofair fairdummy \
  --out-root results/rr9t_revision --threads 1 --n-perm 30 --skip-score-probe --save-checkpoints
echo "== author-code pass (closer-to-original versions)"
python -u -B -m paperrepro.revised.author_comparisons --dataset COMPAS --fold 0 \
  --root results/rr9t_author_comparison --threads 1 --n-perm 30
echo "== FERMI and FairProjection (released-code recipes), FR-Train EO+robust and FairDRO port, separation adversary"
python -u -B tools/run_faithful_baselines.py --methods fermi fairproj --datasets COMPAS --folds 0 --workers 1
python -u -B tools/run_retrain_fixes.py --fixes frtrain fairdro --datasets COMPAS --folds 0 --workers 1
python -u -B tools/run_separation_adversary.py --datasets COMPAS --folds 0 --workers 1

echo "== comparison with the shipped results"
S="$PKG/results"
status=0
python scripts/compare_runs.py results/rr9t_revision/COMPAS/results.csv results/rr9t_author_comparison/COMPAS/results.csv \
  --against "$S/rr9t_revision/COMPAS/results.csv" || status=1
python scripts/compare_runs.py results/rr9t_faithful/faithful.csv --against "$S/rr9t_faithful/faithful.csv" || status=1
python scripts/compare_runs.py results/rr9t_retrain_fixes/retrain_fixes.csv --against "$S/rr9t_retrain_fixes/retrain_fixes.csv" || status=1
python scripts/compare_runs.py results/rr9t_sep_adversary/sep_adversary.csv --against "$S/rr9t_sep_adversary/sep_adversary.csv" || status=1
echo "(differences are reported per method; see README for the expected size on other software stacks)"
exit $status
