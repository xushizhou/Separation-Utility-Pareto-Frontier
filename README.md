# Separation-Utility Pareto Frontier

**Separation-Utility Pareto Frontier: An Information-Theoretic Characterization**, by Shizhou Xu, accepted at *Transactions on Machine Learning Research*. [Paper preprint](https://arxiv.org/abs/2602.04408) · [Interactive paper companion](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/) · [Paper figures (PDF)](figures.pdf)

How much information about the true label can a predictor retain at a given fairness budget? The paper measures predictive utility by mutual information and separation violation by conditional mutual information (CMI). Zero violation means that within each true class, the distribution of predictions is the same across sensitive groups.

- **When mixing helps.** Disclosing which rule was drawn gives the concave closure of the deterministic frontier. Some budgets admit an optimal deterministic predictor. At others, the best utility can require randomization. [Mix two decision rules](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/#paper)
- **What the experiments show.** The soft-count CMI penalty uses predicted class probabilities and applies to multiple classes and groups. Compare the observed trade-offs of the trained models and their validation-selected mixtures across six tasks, including an occupation task with 20 classes and nine groups. [Explore the held-out results](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/#explorer)
- **Why the output matters.** On Adult, the selected CMI policies have mean sampled-label CMI of **0.000658 nats** and mean binned-score CMI of **0.043599 nats**. The probability scores still vary across groups conditional on the true label. [Compare labels and scores](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/#scores)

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

To retrain one COMPAS fold or run the full experiments, see the [reproduction guide](reproduction/README.md). The [paper-v1.1 snapshot](https://github.com/xushizhou/Separation-Utility-Pareto-Frontier/tree/paper-v1.1) preserves the results used by the companion. To rebuild its data from the CSVs, run `python3 reproduction/scripts/build_reader_data.py` from the repository root.
