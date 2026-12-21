# Separation-Utility Pareto Frontier: An Information-Theoretic Characterization

Shizhou Xu. Accepted for publication in *Transactions on Machine Learning Research*.

[Paper (OpenReview)](https://openreview.net/forum?id=Vtulf3SPT3) · [Preprint (arXiv:2602.04408)](https://arxiv.org/abs/2602.04408) · [Figures 1–5 (PDF)](figures.pdf) · [Interactive figures](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/)

## Theory

The separation–utility frontier gives the best predictive utility at each fairness budget. We measure utility by the mutual information $I(U;Y)$ between a prediction $U$ and the true label $Y$. The budget limits how much the prediction reveals about group membership $Z$ given $Y$, measured by the conditional mutual information (CMI) $I(U;Z\mid Y)$. Zero CMI means that predictions have the same distribution across groups within each true class (equalized odds).

- **Frontier and mixing.** Under *revealed randomization*, the predictor chooses a rule independently of the example and reports its choice with the prediction. The closed achievable region is the closed convex hull of the deterministic utility–violation pairs. Its upper frontier is concave and equals the concave closure of the deterministic frontier. Mixing at most two deterministic rules can approach any point on it. Some budgets already admit an optimal deterministic rule, while others may require randomization. [Explore how two rules generate frontier points on CelebA](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/#paper)
- **A sufficient condition for a strict trade-off.** Let $X$ denote the features other than $Z$. Suppose $X\perp Z\mid Y$ and $P_Y\otimes P_Z\ll P_{Y,Z}$. For discrete labels and groups, the latter means that every pair with positive marginal probabilities occurs with positive joint probability. Under these conditions, any predictor that improves on the best $X$-only utility must have positive separation violation.
- **A guarantee for bounded statistical queries.** If $I(U;Z\mid Y)=v$, then $\sqrt{2v}$ bounds the average over true labels of the absolute conditional covariance between any two queries $h(U)$ and $g(Z)$ that are bounded in magnitude by one and centered given $Y$.

## Experiments

We train models with a soft-count CMI penalty on Adult, COMPAS, Bank, CelebA, and two ACSOccupation tasks. The estimator averages predicted class probabilities within each true-label and group pair to measure the separation violation of a sampled label. The curves show held-out trade-offs among the trained models and their mixtures, with mixtures selected on validation data.

- **The trade-off on Adult.** Among the trained models, utility above the age-and-education baseline came with positive CMI. Adding gender raised utility from 0.0197 to 0.0285 nats and CMI from 0.000023 to 0.0162 nats. [Adult baselines](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/?finding=adult-tradeoff#findings)
- **Near equalized odds.** As CMI approached zero, utility fell more sharply on Bank than on Adult or COMPAS. [Bank curves](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/?dataset=Bank#explorer) · [COMPAS curves](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/?dataset=COMPAS#explorer)
- **Accuracy and AUROC.** On Adult, the CMI model with $\lambda = 0.8$ achieved an equalized-odds gap of 0.007, expected accuracy of 0.680, and an area under the ROC curve (AUROC) of 0.794, averaged over five test splits. [Accuracy plot](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/?finding=accuracy#findings) · [AUROC plot](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/?finding=auroc#findings)
- **Statistical interpretation of CMI.** For a fixed model, the soft-count estimate converges to sampled-label CMI on independent data. In resampling experiments on ACSOccupation-Large, increasing the sample size reduced the measured bias and brought it close to the predicted leading term. [Measured and predicted bias](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/?finding=estimation#findings)
- **Stability across penalty settings.** On CelebA, increasing the adversarial or InfoFair-style variational penalty sometimes increased the measured separation violation. The direct CMI penalty traced a smoother path through the utility–violation plane. [Compare the training sweeps](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/?finding=stability#findings)
- **Sampled labels and posterior scores.** On Adult, the selected CMI models revealed little group information in sampled labels even though their probability scores still varied across groups conditional on the true label. Mean test CMI was 0.00066 nats for the labels and 0.044 nats for the binned scores. [Compare labels and scores](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/#scores)
- **Multiclass prediction.** On ACSOccupation-Large (20 occupation classes and nine racial groups), CMI-trained models achieved higher mean test utility for sampled labels than the Adversarial-style and FR-Train-style baselines at a validation CMI budget of 0.001 nats. Both baselines achieved higher utility at 0.005 nats. This pattern held across all three sampling schemes (Table 16). [Compare methods by budget](https://xushizhou.github.io/Separation-Utility-Pareto-Frontier/?finding=multiclass#findings)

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
