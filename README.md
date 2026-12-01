# Separation-Utility Pareto Frontier

Code and results for **Separation-Utility Pareto Frontier: An Information-Theoretic Characterization**, by Shizhou Xu (TMLR). The experiments measure equalized-odds violations using conditional mutual information (CMI) on Adult, COMPAS, Bank, CelebA, and ACSOccupation. [Paper preprint](https://arxiv.org/abs/2602.04408)

## Reproduce Figures 1–5 and the appendix tables

With Python 3.12 and Bash, run the following on a CPU. The saved results are included in the clone.

```bash
git clone https://github.com/xushizhou/Separation-Utility-Pareto-Frontier.git
cd Separation-Utility-Pareto-Frontier/reproduction
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-figures.txt
bash scripts/reproduce_from_results.sh
```

Open `paper_files/revisions/` for the figure panels and LaTeX tables. The final check prints `32/32 files match expected/` after comparing plot coordinates, selections, and numerical tables.

## Find a result

| In the paper | Saved results |
| --- | --- |
| Figures 1–5 | [View all five figures (PDF)](figures.pdf) |
| Section 4, model sweeps and validation-selected mixtures | [Plot coordinates and mixture vertices](reproduction/expected/results/manuscript_figures/tables) |
| Appendix, operating points at a CMI budget of 0.001 nats | [Tables by dataset](reproduction/expected/results/manuscript_figures/rr9t3_paper_cmi/main_tables) |
| Appendix, sampled labels and probability scores | [Score comparison by method](reproduction/expected/results/manuscript_figures/rr9t3_paper_cmi/score_distribution_check.csv) |

For example, on Adult the selected CMI policies have mean sampled-label CMI of **0.000658 nats** and mean binned-score CMI of **0.043599 nats**. The CSV reports both in thousandths of a nat.

To retrain one COMPAS fold or run the full experiments, see the [reproduction guide](reproduction/README.md). It also includes the separate ACS gradient-normalization ablation and the original paper panels.
