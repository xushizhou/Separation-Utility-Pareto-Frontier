# Reproduction guide

Run the commands below from this directory. The [quick start](../README.md) rebuilds the figures and tables from saved results. Training uses the same experiment configurations and evaluation code.

## Rebuild from saved results

```bash
bash scripts/reproduce_from_results.sh
```

The script regenerates and executes the figure notebook, selects operating points on validation folds, evaluates them on the corresponding test folds, and writes figure panels and LaTeX tables under `paper_files/`. It compares 32 files against the [reference values](expected/results), including the plot coordinates, fold selections, and score comparison. PDF rendering can depend on the plotting stack.

| Paper result | Where to look after the run |
| --- | --- |
| Figures 1–5 and the complete-case ACS figure | `paper_files/revisions/` for PDFs and `results/manuscript_figures/tables/` for coordinates and mixture vertices |
| Operating points, leading bias, and resampling | `paper_files/revisions/*_selected.tex`, `selected_bias.tex`, and `rate_check.tex` |
| ACSOccupation-Large sampling ablation | `paper_files/revisions/all_methods_sampling_*` and `penalty_bias_table.tex` |
| Sampled-label and binned-score CMI | `results/manuscript_figures/rr9t3_paper_cmi/score_distribution_check.csv` (units of 0.001 nats) |

The main curves report the trade-offs observed among each method's trained candidates and their revealed mixtures. For each validation CMI budget and outer fold, the middle row selects a mixture of at most two candidates. Its plotted coordinates are the means of its held-out test violation and utility.

The [figure gallery](../figures.pdf) contains the original paper panels. To assemble a gallery from your regenerated panels, run `pdflatex -output-directory=paper_files extras/figures.tex`.

The quick build uses saved per-candidate metrics, half-sample bias estimates, and per-policy resampling summaries. For the binary score comparison it computes CMI from counts by true label, group, and positive-class score bin (10 equal-width bins). Retraining produces the prediction archives used for these diagnostics.

## Retrain on a CPU

Install the training stack. For the macOS arm64 reference environment, use Python 3.12.

```bash
bash environment/setup_env.sh
source .venv/bin/activate
bash scripts/smoke_test.sh
```

The smoke test fits the methods on COMPAS outer fold 0 in a temporary directory and reports differences from the saved metrics. The COMPAS reference fits used Linux x86-64 and Python 3.10. To use that stack, run `PYTHON=python3.10 REQ=environment/requirements-py310.txt bash environment/setup_env.sh` in a fresh checkout. Other experiments used macOS arm64 and Python 3.12. Fresh fits can differ across platforms, particularly for adversarial and contrastive methods.

For the full run, use a separate checkout because the script writes new results under `results/`. Prepare the CelebA embeddings first. ACS downloads on first use, and the three smaller tabular benchmarks are included. [Dataset instructions](data/README.md)

```bash
WORKERS=8 bash scripts/run_all_experiments.sh
```

The reference runs used about 60 CPU-hours for the main comparisons and a further 90 CPU-hours for the ACS sampling ablation. Allow roughly 16 GB of RAM for ACS and about 50 GB of disk for prediction archives, plus space for datasets and checkpoints. Each fit uses one CPU thread.

### ACS gradient-normalization ablation

The complete-case ACS comparison in Appendix D.6 predates the main experiment pipeline. The two panels from the paper are archived here. [Information plane](extras/gradient_normalization/ACS_mi_gradnorm.png) · [Macro-AUROC](extras/gradient_normalization/ACS_roc_gradnorm.png)

Run the original training and plotting functions in the training environment.

```bash
PYTHONHASHSEED=0 PAPERREPRO_DEVICE=cpu OMP_NUM_THREADS=1 MPLBACKEND=Agg python -m extras.gradient_normalization.retrain
```

This writes five folds of fresh results and both plots under `results/gradient_normalization/`. The original notebook used Python's process-dependent string hash in the training seeds. Its process hash was not recorded, so an exact numerical replay of those historical panels is unavailable.

## Implementation

| Component | Source |
| --- | --- |
| Soft-count CMI and leading-bias evaluation | [Metrics](sepfair/metrics.py) |
| CMI training and gradient normalization | [Binary tasks](paperrepro/_orig_binary.py) · [ACS](paperrepro/_orig_acs.py) · [Large estimation samples](paperrepro/revised/cmi_estimation.py) |
| Method grids, seeds, and candidate assembly | [Configuration](paperrepro/revised/config.py) · [Candidate selection](paperrepro/revised/final_results.py) |
| Validation-selected mixtures and operating points | [Figure notebook generator](tools/build_manuscript_figures_notebook.py) · [Table generator](tools/build_rr9t3_tables.py) |
| Score comparison | [Binned-score estimator](tools/score_distribution_check.py) |

The project code uses the MIT license. Third-party code and datasets retain their own terms. [License](../LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
