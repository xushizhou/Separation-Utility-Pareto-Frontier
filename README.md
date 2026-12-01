# Separation-Utility Pareto Frontier: An Information-Theoretic Characterization

Shizhou Xu. Accepted for publication in *Transactions on Machine Learning Research*.

[Preprint (arXiv:2602.04408)](https://arxiv.org/abs/2602.04408) · [Figures 1–5 (PDF)](figures.pdf)

## Theory

The separation–utility frontier gives the best predictive utility at each fairness budget. We measure utility by the mutual information $I(U;Y)$ between a prediction $U$ and the true label $Y$. The budget limits how much the prediction reveals about group membership $Z$ given $Y$, measured by the conditional mutual information (CMI) $I(U;Z\mid Y)$. Zero CMI means that predictions have the same distribution across groups within each true class (equalized odds).

Under *revealed randomization*, a predictor draws a rule independently of the example and reports which rule it used. We prove that the resulting frontier is the concave closure of the deterministic frontier. Every point on it can be approached by mixing at most two deterministic rules. Some budgets already admit an optimal deterministic rule, while others may require randomization. We also give conditions under which improving on the best predictor that omits $Z$ requires a positive separation violation.

## Experiments

We use CMI as a training penalty, estimating it for a sampled label directly from the model’s class probabilities. We evaluate the method on Adult, COMPAS, Bank, CelebA, and two ACSOccupation tasks. The curves show the trade-offs observed on held-out data among the trained models and their mixtures. We use validation data to choose the mixtures.

- On **Bank**, predictive utility fell sharply as the equalized-odds violation approached zero. The decline was more gradual on **Adult** and **COMPAS**. [Trade-off curves by dataset](reproduction/expected/results/manuscript_figures/tables)
- On **Adult**, sampled labels revealed little about group membership conditional on the true label, even though the underlying probability scores still differed across groups. For the selected CMI models, mean test CMI was 0.00066 nats for sampled labels and 0.044 nats for binned scores. [Label and score estimates](reproduction/expected/results/manuscript_figures/rr9t3_paper_cmi/score_distribution_check.csv)
- On **ACSOccupation-Large** (20 occupation classes and nine racial groups), models trained with the CMI penalty retained more information about occupation in their sampled labels than the adversarial and FR-Train baselines did at a validation CMI budget of 0.001 nats. Both baselines achieved higher utility over parts of the curve at looser budgets. [Figure 5](figures.pdf#page=5) · [Results by budget](reproduction/expected/results/rr9t_baseline_batch_ablation/summary/validation_selected.csv)

## Reproduce Figures 1–5 and the appendix tables

To regenerate the figures and tables from the saved results, run these commands with Python 3.12 and Bash.

```bash
git clone https://github.com/xushizhou/Separation-Utility-Pareto-Frontier.git
cd Separation-Utility-Pareto-Frontier/reproduction
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-figures.txt
bash scripts/reproduce_from_results.sh
```

For dataset setup and model training, see the [reproduction guide](reproduction/README.md).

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
