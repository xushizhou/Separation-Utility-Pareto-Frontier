# Third-party code and data

Included in this package:

* `original_snapshot/third_party/fair_dummies/`: the released Fair Dummies code (Romano et al., 2020), MIT licence
  (`LICENSE` in that folder). Only the learner and its helper modules are included; it contains the facl
  package (`others/third_party/fairness_aware_learning/`, Apache 2.0 licence, see its `LICENSE`).

Re-implemented following the authors' released code (no code copied verbatim beyond short constraint and update
formulas, which are cited in the docstrings of `paperrepro/revised/faithful_baselines.py`):

* FERMI (Lowy et al., 2022), <https://github.com/optimization-for-data-driven-science/FERMI> (CC BY-NC-SA 4.0).
* FairProjection (Alghamdi et al., 2022), <https://github.com/HsiangHsu/Fair-Projection> (MIT).
* FR-Train (Roh et al., 2020), FairDRO (Jung et al., 2023), InfoFair (Kang et al., 2022): the closer-to-original
  versions in `paperrepro/revised/author_baselines.py` and `paperrepro/revised/fixed_baselines.py` follow the
  released code of each method; source URLs and commits are recorded in `paperrepro/revised/author_settings.py`.

Installed from PyPI (see `environment/requirements.txt`): PyTorch, NumPy, SciPy, pandas, scikit-learn, Fairlearn
(ExponentiatedGradient, ThresholdOptimizer), matplotlib, seaborn, folktables.

Data: see `data/README.md` for the sources and licences of Adult, COMPAS, Bank, ACS PUMS and CelebA.
