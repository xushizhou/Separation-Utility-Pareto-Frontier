# Separation-Utility Pareto Frontier: An Information-Theoretic Characterization

Shizhou Xu. Accepted for publication in *Transactions on Machine Learning Research*.

[Preprint (arXiv:2602.04408)](https://arxiv.org/abs/2602.04408) · [Figures 1–5 (PDF)](figures.pdf) · [Tagged code and results (paper-v1.1)](https://github.com/xushizhou/Separation-Utility-Pareto-Frontier/tree/paper-v1.1)

## Paper overview

For a prediction $U$, true label $Y$, and sensitive attribute $Z$, the paper measures predictive utility by $I(U;Y)$ and separation violation by conditional mutual information (CMI), $I(U;Z\mid Y)$. Zero CMI is equivalent to equalized odds, which requires the same prediction distribution across groups within each true class. When a rule is drawn independently of the example and its identity is disclosed, the population frontier is the concave closure of the deterministic frontier. Some fairness budgets admit an optimal deterministic predictor. At others, attaining the best utility may require revealed randomization.

## Experimental results

The experiments evaluate a soft-count CMI training penalty on Adult, COMPAS, Bank, CelebA, and two ACSOccupation tasks with 20 occupation classes and nine sensitive groups. The curves show the trade-offs observed among each method’s trained models and their mixtures. For the mixture curves, validation data select up to two models and their weights in each split. The plotted coordinates are mean test violation and utility at budgets feasible in all five splits.

On Adult, the randomized CMI policies selected by validation accuracy at a CMI budget of 0.001 nats had mean test CMI of **0.000658 nats for the sampled class label** and **0.043599 nats for the binned probability score**. The scores retained group information conditional on the true label even though the sampled labels had very small CMI.

| Result in the paper | Repository files |
| --- | --- |
| Section 4, model sweeps and revealed mixtures | [Plot coordinates by dataset](reproduction/expected/results/manuscript_figures/tables) · [Mixture vertices (CSV)](reproduction/expected/results/manuscript_figures/tables/validation_closure_vertices.csv) |
| Appendix, operating points at a validation CMI budget of 0.001 nats | [Tables by dataset](reproduction/expected/results/manuscript_figures/rr9t3_paper_cmi/main_tables) |
| Appendix, sampled-label and bias-corrected binned-score CMI | [Estimates by dataset and method (CSV, in thousandths of a nat)](reproduction/expected/results/manuscript_figures/rr9t3_paper_cmi/score_distribution_check.csv) |

## Reproduce Figures 1–5 and the appendix tables

The following commands regenerate the figures and tables from the saved experiment results using Python 3.12 and Bash on a CPU.

```bash
git clone https://github.com/xushizhou/Separation-Utility-Pareto-Frontier.git
cd Separation-Utility-Pareto-Frontier/reproduction
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-figures.txt
bash scripts/reproduce_from_results.sh
```

The script writes the PDF panels and LaTeX tables to `reproduction/paper_files/revisions/` and checks the numerical outputs against 32 reference files. A successful run reports `32/32 files match expected/`.

For dataset preparation, retraining a single COMPAS fold, and running the full experiments, see the [reproduction guide](reproduction/README.md).

## Citation

Xu, Shizhou. “Separation-Utility Pareto Frontier: An Information-Theoretic Characterization.” Accepted for publication in *Transactions on Machine Learning Research*. [arXiv:2602.04408 (2026)](https://doi.org/10.48550/arXiv.2602.04408).

```bibtex
@misc{xu2026separation,
  author        = {Xu, Shizhou},
  title         = {Separation-Utility {Pareto} Frontier: An Information-Theoretic Characterization},
  year          = {2026},
  eprint        = {2602.04408},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2602.04408},
  url           = {https://arxiv.org/abs/2602.04408},
  note          = {Accepted for publication in Transactions on Machine Learning Research}
}
```
