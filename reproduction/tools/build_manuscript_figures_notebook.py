"""
Build notebooks/R3_manuscript_figures.ipynb: the revised results drawn with the ORIGINAL manuscript
plotting code (paperrepro/_orig_plots.py = cells 2 and 4 of EO_Comparison_Fixed_Github_plots.ipynb,
copied verbatim) and the original calls (cells 8-13 of that notebook).

    python tools/build_manuscript_figures_notebook.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "R3_manuscript_figures.ipynb"

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ------------------------------------------------------------------------------------------------
md(r"""
# Manuscript figures in the original format

This notebook redraws the revised results with the **original plotting code of the manuscript**
(`paperrepro/_orig_plots.py`, the verbatim cells 2 and 4 of `EO_Comparison_Fixed_Github_plots.ipynb`) and the
same calls, titles, file names and axis ranges as cells 8 to 13 of that notebook. Nothing is retrained; the
inputs are `results/comparison/new_comparison_all_datasets.csv` and the four correction CSVs listed below.

What changes relative to the original figures, as requested:

1. **Separation versions only.** The statistical-parity variants (`InfoFair SP (author-code port)`,
   `FR-Train SP+robust [adaptation]`) are removed.
2. **One version per method in the main figures.** Where both our adaptation and an author-code version exist
   (FairDRO, InfoFair, Fair Dummies, FR-Train), the better one is chosen by a rule that uses validation data only
   (Section 3). The two versions are compared in appendix figures with the same format (Section 7).
3. **ACS-large uses the same format as ACS** (information plane, method-wise envelopes, accuracy and AUROC
   against CMI, both policies), instead of the earlier two-panel display.
4. **Each randomized point samples from a fairness-adjusted probability vector.** ExpGrad's randomized point is
   the soft mixture of its base networks (`results/rr9t_expgrad_soft/`); Fairlearn's ExpGrad policy and the
   Threshold Optimizer policy, which randomize over hard decisions, are drawn with the deterministic rules
   (Section 2).
5. **Operating points are selected on validation data only.** The middle row of every dataset figure, which held
   method-wise concave envelopes of the *test* measurements in the submitted manuscript, now shows
   validation-selected frontiers (Section 6): within each outer fold the candidate with the largest validation
   MI under a CMI budget is chosen and evaluated once on that fold's test partition. The test-derived envelopes
   are kept only as a descriptive appendix figure.
6. **Audit corrections** (Section 2): one scale for the deterministic threshold penalty
   (`results/rr9t_operating_points/`), FairProjection refitted without temperature scaling and with a tolerance
   grid that reaches the unconstrained model (`results/rr9t_fairproj_v2/`), and, once
   `tools/run_retrain_fixes.py` has been run, the corrected FR-Train (EO + robust), FairDRO (author code, X-only
   input) and FERMI (ERM-Deep recipe) fits (`results/rr9t_retrain_fixes/`).

Outputs go to `results/manuscript_figures/` (`main/`, `appendix/`, `appendix_descriptive/`, `tables/`, `latex/`).
""")

md("## 1. Settings")
code(r"""
import sys, json, warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display
pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 40)

ROOT =Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()   # .../rebuttal_experiments
sys.path.insert(0, str(ROOT))
from paperrepro import _orig_plots as P          # original manuscript plotting code (verbatim)

RESULTS_CSV = ROOT / 'results' / 'comparison' / 'new_comparison_all_datasets.csv'
EXPGRAD_SOFT_CSV = ROOT / 'results' / 'rr9t_expgrad_soft' / 'expgrad_soft_mixture.csv'   # tools/compute_expgrad_soft_mixture.py
OPERATING_POINTS_CSV = ROOT / 'results' / 'rr9t_operating_points' / 'deterministic_rows.csv'   # tools/recompute_operating_points.py
FAIRPROJ_V2_CSV = ROOT / 'results' / 'rr9t_fairproj_v2' / 'fairproj_v2.csv'                 # tools/refit_fairprojection.py
RETRAIN_FIXES_CSV = ROOT / 'results' / 'rr9t_retrain_fixes' / 'retrain_fixes.csv'           # tools/run_retrain_fixes.py
OUT = ROOT / 'results' / 'manuscript_figures'
DIRS = {k: OUT / k for k in ('main', 'appendix', 'appendix_descriptive', 'tables', 'latex')}
for p in DIRS.values():
    p.mkdir(parents=True, exist_ok=True)

# ---- switches ----
CMI_COL = 'cmi_yhat_z_given_y'     # raw plug-in CMI, as in the manuscript; 'cmi_calibrated' subtracts the permutation-null mean
PICK_SCOPE = 'fixed'               # 'fixed': the submitted manuscript's version of every method (our adaptation),
                                   #   chosen without looking at any result. 'global' / 'per_dataset' pick the
                                   #   version with more validation wins pooled over folds; because the outer
                                   #   splits overlap (Adult, COMPAS) or another fold's validation part holds this
                                   #   fold's test rows, that pooled choice is not nested and is kept descriptive only
KEEP_ADVERSARIAL = True            # original baseline; its adversary sees h only (no Y), so it targets h independent of Z
TO_PLACEMENT = 'decision_rules'    # Threshold Optimizer:
                                   #   'decision_rules': its policy (group thresholds, coin flip between two) is drawn with
                                   #                     the deterministic decision rules only; it has no fairness-adjusted
                                   #                     probability vector to sample from (the placement argued in the letter)
                                   #   'native': its policy in the randomized panels and its argmax in the deterministic ones
                                   #   'argmax': only its argmax, in the deterministic panels
EXPGRAD_PLACEMENT = 'split'        # ExpGrad:
                                   #   'split': randomized panels sample from the soft mixture of its base networks'
                                   #            probabilities, sum_k w_k p_k(y|x) (a fairness-adjusted probability
                                   #            vector, like every neural method); deterministic panels show
                                   #            Fairlearn's policy (mixture of the networks' hard decisions)
                                   #   'native': Fairlearn's policy in the randomized panels, its argmax in the deterministic ones
                                   #   'soft':   soft mixture in the randomized panels, its validation-thresholded score in the deterministic ones
SHOW_TO_MIX = False                # extra TO/ERM mixtures (not the original method)
USE_COMMON_LAMBDA_DET = True       # deterministic thresholds with lambda_det = v/(1+v) for multiplier knobs (audit fix)
USE_FAIRPROJ_V2 = False            # FairProjection without temperature scaling, tolerance grid up to 1 (audit fix)
USE_RETRAIN_FIXES = True           # corrected FR-Train (EO + robust), FairDRO (author code), FERMI fits where available
FRTRAIN_MAX_LAMBDA_F = 0.85        # released FR-Train maximum; 0.89 leaves a cross-entropy weight of 0.01
USE_FAITHFUL = True                # FERMI and FairProjection rebuilt from the authors' released code
                                   # (tools/run_faithful_baselines.py); used per dataset once all folds are present
USE_ACS_REFIT = False              # ACS test rows from models refit on the whole training fold, as in the original
                                   # ACS runner (tools/run_acs_refit.py); validation rows stay those of the inner fits
ADVFR_GRID = 'revised'             # Adversarial / FR-Train on COMPAS and CelebA (decided: revised everywhere):
                                   #   'revised' : multiplier grid {0} U 10^[-2,3] on every binary task (correction C2)
                                   #   'original': the submitted alpha grid, multiplier alpha/(1-alpha), alpha < 1
                                   #               (needs: python tools/run_faithful_baselines.py --methods advfr_alpha)
USE_ACS_LARGE_CMI_ARMS = True      # ACS-large: CMI with its penalty on 32,768 rows, plus 'CMI (stratified)'
                                   # (paperrepro/revised/final_results.py ACS_LARGE_CMI_ARM / ACS_LARGE_EXTRA_CMI;
                                   # each used once tools/run_cmi_batch_ablation.py has the full lambda grid)
USE_SEPARATION_ADVERSARY = True    # Adversarial-style with the separation adversary D(h, Y) -> Z instead of D(h) -> Z
                                   # (tools/run_separation_adversary.py); per dataset once complete
USE_ACS_LARGE_BASELINE_ARMS = True # ACS-large: FR-Train-style and Adversarial-style train their discriminator on the
                                   # same 32,768 rows per step as CMI's penalty; FERMI keeps its released recipe
                                   # (final_results.py ACS_LARGE_BASELINE_ARM; used per method once complete)
MIDDLE_ROW = 'closure'            # 'closure': validation-selected concave closure (revealed mixtures), no SD
                                   # 'frontier': validation-selected frontier with one-SD bands (previous version)
# Budgets for the validation-selected frontiers: a fixed grid in raw CMI, set before looking at any results
# (it contains the paper's table budgets 0.0005, 0.001, 0.0025, 0.005, 0.01).
SELECTION_BUDGETS = np.unique(np.round(np.r_[0.0, np.geomspace(1e-5, 0.5, 49),
                                             [0.0005, 0.001, 0.0025, 0.005, 0.01]], 10))
AXES_MODE = 'original+fit'         # 'original': original ranges only; 'original+fit': widen where new results fall outside
LEGEND_MODE = 'shared'             # user-approved shared legend; original panel styling is preserved
                                   # 'shared': no legend in the panels, one legend strip per dataset (latex/ uses it)
SAVE_PNG = True                    # PNG copies for the previews below (PDF is what the manuscript includes)
LATEX_FIG_DIR = 'revisions/manuscript_figures'   # path prefix used in the generated LaTeX snippets
W3_HALF_SAMPLE_REPEATS = 100       # balanced random partitions of each exact selected test candidate

DATASETS = ['Adult', 'COMPAS', 'Bank', 'CelebA', 'ACS', 'ACS-large']
FILE_NAME = {'ACS-large': 'ACS_large'}          # file prefix as in the original Plots/ folder
ACS_LIKE = {'ACS', 'ACS-large'}

def fname(ds):
    return FILE_NAME.get(ds, ds)

def rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)

print('input :', rel(RESULTS_CSV))
print('output:', rel(OUT))
""")

md(r"""
## 2. Load the results and keep the separation versions

Only test rows are plotted (the manuscript figures are descriptive test sweeps); validation rows are used in
Section 3 to choose between versions. `CMI (X)` on ACS is the alpha = 0 anchor of the CMI sweep and is identical
to `ERM-Deep (X)`, so it is not drawn twice.

Threshold Optimizer (`TO_PLACEMENT`): its fairness step acts on the decision policy. Its final policy has its own
class-probability vector, distinct from the unchanged base score. By user choice its native stochastic policy
is drawn in the decision-rules panel; this placement does not make the method deterministic or its soft-count
evaluation invalid. The policy probabilities, not the unconstrained base score, supply the reported metrics.
`ThresholdOptimizer (deterministic)` in the CSV is the argmax of that policy (`'native'` and `'argmax'` use it).

ExpGrad (`EXPGRAD_PLACEMENT`): every randomized point is computed analytically with the same soft-count estimator,
for every method; what differs is the probability vector supplied. Fairlearn's ExpGrad policy mixes the *hard*
decisions of its base networks and is one-hot on most rows, so in the randomized panels it would be a nearly
deterministic rule compared with methods that sample from soft probabilities. By default the randomized panels
therefore use the **soft mixture** of the same networks with the same weights, sum_k w_k p_k(y|x), computed from
the saved checkpoints by `tools/compute_expgrad_soft_mixture.py` (no retraining; the rebuilt networks reproduce the
stored hard-mixture policy on every test and validation row). Fairlearn's equalized-odds guarantee covers the
hard mixture, not the soft one, so the soft mixture's EO gap and CMI are measured, not guaranteed. Fairlearn's
policy itself is drawn with the deterministic decision rules, like the Threshold Optimizer.

Audit corrections (each is a separate, reproducible output; rows are replaced only where the corrected file
covers that dataset and method, and the provenance table below says which source every curve uses):

* `USE_COMMON_LAMBDA_DET`: a binary score model's deterministic rule is the validation threshold maximizing
  accuracy minus lambda_det times the EO gap. The submitted paper used lambda_det in [0, 1] for every method; the
  finite multipliers and the added baselines had put it up to 1e3 (1e9 for the original Fair Dummies grid), which
  forced constant predictions. lambda_det = v/(1+v) restores one scale (the original mapping for Adversarial and
  FR-Train). Recomputed from the saved scores; the trained models are unchanged.
* `USE_FAIRPROJ_V2`: FairProjection refitted from the saved base networks without the temperature step (not in the
  released code; it softened the randomized policy) and with tolerances 0.3, 0.5 and 1, so the curve reaches the
  unconstrained base model. Binary datasets are refitted here; ACS and ACS-large need
  `python tools/refit_fairprojection.py --datasets ACS ACS-large` (the ACS loader needs more memory).
* `USE_RETRAIN_FIXES`: FR-Train (EO + robust) with the released notebook's detached robustness term, FairDRO
  (author code) with the authors' X-only input, and FERMI on the ERM-Deep recipe (lambda = 0 is the ERM model).
  These need `python tools/run_retrain_fixes.py --workers 10`; until then the core fits are shown.
* FR-Train (EO + robust) is shown up to lambda_f = 0.85, the released maximum.
""")
code(r"""
ALL = pd.read_csv(RESULTS_CSV, low_memory=False)
if EXPGRAD_PLACEMENT != 'native':
    if EXPGRAD_SOFT_CSV.exists():
        SOFT = pd.read_csv(EXPGRAD_SOFT_CSV, low_memory=False)
        SOFT['source'] = 'derived: ExpGrad soft mixture from saved checkpoints'
        ALL = pd.concat([ALL[ALL.method != 'ExpGrad (soft mixture)'], SOFT], ignore_index=True, sort=False)
        print('ExpGrad soft-mixture rows added:', len(SOFT))
    else:
        print('MISSING', rel(EXPGRAD_SOFT_CSV), '- run: python tools/compute_expgrad_soft_mixture.py.',
              'Falling back to EXPGRAD_PLACEMENT = native.')
        EXPGRAD_PLACEMENT = 'native'
ALL['lambda'] = pd.to_numeric(ALL['lambda'], errors='coerce')
ALL['fold'] = pd.to_numeric(ALL['fold'], errors='coerce').astype(int)
ALL['row_source'] = np.where(ALL.method == 'ExpGrad (soft mixture)', 'ExpGrad soft mixture', 'core')
KEYS = ['dataset', 'method', '_lk', 'fold', 'policy', 'split']


def _lk(frame):
    return pd.to_numeric(frame['lambda'], errors='coerce').fillna(-1.0).round(8)


def replace_rows(base, new, label, scope):
    # Replace every row of `base` that has a counterpart (same KEYS) in `new`; `scope` limits the methods.
    new = new[new.method.isin(scope)].copy()
    if new.empty:
        return base, 0
    new['lambda'] = pd.to_numeric(new['lambda'], errors='coerce')
    new['fold'] = pd.to_numeric(new['fold'], errors='coerce').astype(int)
    new['row_source'] = label
    base, new = base.assign(_lk=_lk(base)), new.assign(_lk=_lk(new))
    hit = pd.MultiIndex.from_frame(base[KEYS]).isin(pd.MultiIndex.from_frame(new[KEYS]))
    out = pd.concat([base[~hit], new], ignore_index=True, sort=False).drop(columns='_lk')
    return out, int(hit.sum())


def replace_method_blocks(base, new, label):
    # Replace whole (dataset, method) blocks, e.g. a retrained grid that differs from the core grid.
    new = new.copy()
    new['lambda'] = pd.to_numeric(new['lambda'], errors='coerce')
    new['fold'] = pd.to_numeric(new['fold'], errors='coerce').astype(int)
    new['row_source'] = label
    blocks = set(map(tuple, new[['dataset', 'method']].drop_duplicates().to_numpy()))
    drop = np.array([(d, m) in blocks for d, m in zip(base.dataset, base.method)], dtype=bool)
    return pd.concat([base[~drop], new], ignore_index=True, sort=False), blocks


MULTIPLIER_METHODS = ['Adversarial', 'FR-Train', 'FERMI', 'FairDummy', 'FairDRO (author-code port)',
                      'InfoFair EO (author-code adaptation)', 'InfoFair SP (author-code port)']
RETRAINED = set()
if USE_RETRAIN_FIXES and RETRAIN_FIXES_CSV.exists():
    ALL, RETRAINED = replace_method_blocks(ALL, pd.read_csv(RETRAIN_FIXES_CSV, low_memory=False),
                                           'retrained (audit fix)')
    print('retrained blocks (dataset, method):', sorted(RETRAINED))
elif USE_RETRAIN_FIXES:
    print('no retrained fits yet (', rel(RETRAIN_FIXES_CSV), '): core FR-Train (EO + robust), FairDRO (author code) and FERMI are shown')
if USE_COMMON_LAMBDA_DET:
    if OPERATING_POINTS_CSV.exists():
        OP = pd.read_csv(OPERATING_POINTS_CSV, low_memory=False)
        OP = OP[[(d, m) not in RETRAINED for d, m in zip(OP.dataset, OP.method)]]   # retrained rows already use it
        ALL, n = replace_rows(ALL, OP, 'det. rows: lambda_det fix', MULTIPLIER_METHODS)
        print('deterministic rows replaced with the common lambda_det scale:', n)
    else:
        print('MISSING', rel(OPERATING_POINTS_CSV), '- run: python tools/recompute_operating_points.py')
if USE_FAIRPROJ_V2:
    if FAIRPROJ_V2_CSV.exists():
        ALL, blocks = replace_method_blocks(ALL, pd.read_csv(FAIRPROJ_V2_CSV, low_memory=False),
                                            'FairProjection v2')
        print('FairProjection v2 on:', sorted(d for d, _ in blocks))
    else:
        print('MISSING', rel(FAIRPROJ_V2_CSV), '- run: python tools/refit_fairprojection.py')
from paperrepro.revised import final_results as FRES
if USE_FAITHFUL:
    FA = pd.concat([FRES.faithful_blocks(ds) for ds in DATASETS], ignore_index=True, sort=False)
    if len(FA):
        ALL, blocks = replace_method_blocks(ALL, FA, 'released-code rebuild')
        print('released-code rebuilds on:', sorted(blocks))
    missing = [(d, m) for d in DATASETS for m in FRES.FAITHFUL_EXPECTED if not len(FA) or
               not ((FA.dataset == d) & (FA.method == m)).any()]
    if missing:
        print('released-code rebuild not complete yet (earlier version shown):', missing,
              '- run: python tools/run_faithful_baselines.py --workers 10')
if USE_ACS_REFIT:
    RF_ = pd.concat([FRES.acs_refit_rows(ds) for ds in ('ACS', 'ACS-large')], ignore_index=True, sort=False)
    if len(RF_):
        ALL, n = replace_rows(ALL, RF_, 'refit on the whole training fold', list(pd.unique(RF_.method)))
        print('ACS test rows replaced by whole-fold refits:', n)
    else:
        print('ACS whole-fold refits not run yet - run: python tools/run_acs_refit.py --workers 5')
if ADVFR_GRID == 'original':
    AF = pd.concat([FRES.advfr_alpha_blocks(ds, ALL[ALL.dataset == ds]) for ds in ('COMPAS', 'CelebA')],
                   ignore_index=True, sort=False)
    if len(AF):
        ALL, blocks = replace_method_blocks(ALL, AF, 'original alpha grid (alpha < 1)')
        print('Adversarial / FR-Train on the original alpha grid:', sorted(blocks))
    else:
        print('original alpha grid not run yet - run: python tools/run_faithful_baselines.py --methods advfr_alpha')
if USE_ACS_LARGE_CMI_ARMS:
    _n_cmi = int(((ALL.dataset == 'ACS-large') & (ALL.method == 'CMI')).sum())
    ALL = FRES.apply_acs_large_cmi(ALL)
    ALL['lambda'] = pd.to_numeric(ALL['lambda'], errors='coerce')
    _src = ALL[(ALL.dataset == 'ACS-large') & ALL.method.str.startswith('CMI')].groupby('method').row_source.first()
    print('ACS-large CMI rows:', _src.to_dict())
    if not ALL[(ALL.dataset == 'ACS-large') & (ALL.method == 'CMI')].row_source.astype(str).str.startswith('CMI penalty arm').any():
        print('ACS-large CMI arm', FRES.ACS_LARGE_CMI_ARM, 'not complete yet - 2,048-row penalty shown;',
              'run: python tools/run_cmi_batch_ablation.py --arms', FRES.ACS_LARGE_CMI_ARM, '--alphas <20 values>')
if USE_SEPARATION_ADVERSARY:
    _before = ALL[ALL.method == 'Adversarial'].groupby('dataset').size()
    ALL = FRES.apply_separation_adversary(ALL, enabled=True)
    ALL['lambda'] = pd.to_numeric(ALL['lambda'], errors='coerce')
    _done = sorted(ALL[ALL.row_source.astype(str).str.startswith('separation adversary')].dataset.unique())
    print('Adversarial-style with the separation adversary D(h, Y) on:', _done)
    if len(_done) < len(DATASETS):
        print('  not run yet on', [d for d in DATASETS if d not in _done],
              '(original D(h) adversary shown) - run: python tools/run_separation_adversary.py --workers 12')
if FRES.SHARED_LAMBDA0:
    ALL = FRES.apply_shared_lambda0(ALL)
    ALL['lambda'] = pd.to_numeric(ALL['lambda'], errors='coerce')
    print('lambda = 0 point shared with', FRES.SHARED_LAMBDA0_ERM, 'for:', FRES.SHARED_LAMBDA0_METHODS)
if USE_ACS_LARGE_BASELINE_ARMS:
    ALL = FRES.apply_acs_large_baselines(ALL)
    ALL['lambda'] = pd.to_numeric(ALL['lambda'], errors='coerce')
    _src = ALL[(ALL.dataset == 'ACS-large') & ALL.method.isin(list(FRES.ACS_LARGE_BASELINE_KINDS))
               & (ALL['lambda'] > 0)].groupby('method').row_source.unique()
    print('ACS-large baseline rows:', {k: list(v) for k, v in _src.items()})
if FRES.MAX_MULTIPLIER:
    _n = len(ALL)
    ALL = FRES.apply_multiplier_cap(ALL)
    print('multipliers above the cap removed (rows):', _n - len(ALL), FRES.MAX_MULTIPLIER)
FRT = (ALL.method == 'FR-Train EO+robust [adaptation]') & (ALL['lambda'] > FRTRAIN_MAX_LAMBDA_F + 1e-9)
ALL = ALL[~FRT].copy()

SP_VERSIONS = ['InfoFair SP (author-code port)', 'FR-Train SP+robust [adaptation]']   # request 1
NOT_DRAWN = ['CMI (X)']
if not SHOW_TO_MIX:
    NOT_DRAWN.append('ThresholdOptimizer (mix)')
if not KEEP_ADVERSARIAL:
    NOT_DRAWN.append('Adversarial')

D = ALL[~ALL.method.isin(SP_VERSIONS + NOT_DRAWN)].copy()
if TO_PLACEMENT == 'decision_rules':
    D = D[D.method != 'ThresholdOptimizer (deterministic)'].copy()
    D.loc[D.method == 'ThresholdOptimizer', 'policy'] = 'deterministic'
elif TO_PLACEMENT == 'argmax':
    D = D[D.method != 'ThresholdOptimizer'].copy()
elif TO_PLACEMENT != 'native':
    raise ValueError(TO_PLACEMENT)

EG, EGS = D.method == 'ExpGrad', D.method == 'ExpGrad (soft mixture)'
if EXPGRAD_PLACEMENT == 'split':
    D = D[~(EG & (D.policy == 'deterministic')) & ~(EGS & (D.policy == 'deterministic'))].copy()
    D.loc[D.method == 'ExpGrad', 'policy'] = 'deterministic'     # Fairlearn's hard-mixture policy
elif EXPGRAD_PLACEMENT == 'soft':
    D = D[D.method != 'ExpGrad'].copy()
elif EXPGRAD_PLACEMENT == 'native':
    D = D[D.method != 'ExpGrad (soft mixture)'].copy()
else:
    raise ValueError(EXPGRAD_PLACEMENT)
D.loc[D.method == 'ThresholdOptimizer (deterministic)', 'method'] = 'ThresholdOptimizer'
if CMI_COL != 'cmi_yhat_z_given_y':
    D['cmi_yhat_z_given_y'] = D[CMI_COL]      # the plotting code reads this column name

dup = D.duplicated(['dataset', 'method', 'lambda', 'fold', 'policy', 'split'])
assert not dup.any(), 'duplicate result rows'
print('rows removed (statistical-parity versions):', int(ALL.method.isin(SP_VERSIONS).sum()))
cov = (D[D.split == 'test'].groupby(['method', 'dataset']).fold.nunique()
       .unstack().reindex(columns=DATASETS))
print('folds with test results (blank = method not run on that dataset):')
display(cov)
PROVENANCE = (D[D.split == 'test'].groupby(['method', 'dataset']).row_source
              .agg(lambda s: ' + '.join(sorted(set(s)))).unstack().reindex(columns=DATASETS))
PROVENANCE.to_csv(DIRS['tables'] / 'row_provenance.csv')
print('source of the rows behind every curve:')
display(PROVENANCE)
""")

md(r"""
## 3. Choose between our adaptation and the author-code version

Pairs: FairDRO, InfoFair (our conditional surrogate vs the Y-conditioned adaptation of the released estimator),
Fair Dummies, and FR-Train (the original FR-Train-style adaptation vs the version with the released robustness
discriminator and reweighting, EO target).

**Rule (validation data only; test results are never used).** In each outer fold, for each policy and each of
the prespecified raw-CMI budgets of the paper (`CMI_BUDGETS` in `paperrepro/revised/config.py`), each version
takes the trade-off value with the largest validation MI(Y-hat; Y) among those with validation CMI within the
budget, which is the selection rule of the revised tables. The two versions are compared on that validation MI:
a win scores 1, a tie (equal within 1e-9, for example two constant predictors) 0.5, and a budget infeasible for
both is skipped. A version infeasible at a budget loses to a feasible one. The author-code version is chosen if
its win rate exceeds 0.5; a tie keeps our adaptation, the version of the submitted manuscript.

With `PICK_SCOPE = 'global'` one version is chosen per method from all datasets and both policies; a method whose
chosen version was not run on a dataset (the FR-Train robust version is binary-only) shows the other version
there, and Table `main_figure_versions.csv` records this.

**Limitation:** pooling validation results across outer folds can reuse observations that belong to another
fold's test set. This preference is therefore descriptive; the frontiers conditional on it are not a fully
nested comparison of implementation versions. The W3 compact tables and diagnostics report **every retained
implementation separately**, with selection only within that implementation and outer fold. No version wins
or pooled validation values enter those choices. Their `shown_in_r3_main` column is only a display cross-reference.
""")
code(r"""
try:
    from paperrepro.revised.config import CMI_BUDGETS
except Exception:
    CMI_BUDGETS = (0.0005, 0.001, 0.0025, 0.005, 0.01)

PAIRS = {
    'FairDRO':   dict(adaptation='FairDRO', author='FairDRO (author-code port)',
                      author_label='FairDRO (author code)'),
    'InfoFair':  dict(adaptation='InfoFair', author='InfoFair EO (author-code adaptation)',
                      author_label='InfoFair-EO (author code)'),
    'FairDummy': dict(adaptation='FairDummy', author='FairDummy (author-code port)',
                      author_label='FairDummy (author code)'),
    'FR-Train':  dict(adaptation='FR-Train', author='FR-Train EO+robust [adaptation]',
                      author_label='FR-Train (EO + robust)'),
}
VAL = D[D.split == 'val']


def _best_val_mi(g, budget):
    ok = g['cmi_yhat_z_given_y'] <= budget
    return g.loc[ok, 'mi_yhat_y'].max() if ok.any() else -np.inf


rows = []
for fam, pr in PAIRS.items():
    for ds in DATASETS:
        for pol in ('randomized', 'deterministic'):
            ga = VAL[(VAL.dataset == ds) & (VAL.method == pr['adaptation']) & (VAL.policy == pol)]
            gb = VAL[(VAL.dataset == ds) & (VAL.method == pr['author']) & (VAL.policy == pol)]
            if ga.empty or gb.empty:
                continue
            for fold in sorted(set(ga.fold) & set(gb.fold)):
                fa, fb = ga[ga.fold == fold], gb[gb.fold == fold]
                for b in CMI_BUDGETS:
                    xa, xb = _best_val_mi(fa, b), _best_val_mi(fb, b)
                    if xa == -np.inf and xb == -np.inf:
                        continue
                    win = 0.5 if (np.isfinite(xa) and np.isfinite(xb) and abs(xa - xb) <= 1e-9) else float(xb > xa)
                    rows.append(dict(family=fam, dataset=ds, policy=pol, fold=fold, budget=b,
                                     val_mi_adaptation=xa, val_mi_author=xb, author_win=win))
DUEL = pd.DataFrame(rows)

by_cell = (DUEL.groupby(['family', 'dataset', 'policy'])
           .agg(author_win_rate=('author_win', 'mean'), comparisons=('author_win', 'size')).reset_index())
by_family = (DUEL.groupby('family')
             .agg(author_win_rate=('author_win', 'mean'), comparisons=('author_win', 'size')).reset_index())
by_dataset = (DUEL.groupby(['family', 'dataset'])
              .agg(author_win_rate=('author_win', 'mean'), comparisons=('author_win', 'size')).reset_index())
for t in (by_family, by_dataset):
    t['chosen'] = np.where(t.author_win_rate > 0.5, 'author', 'adaptation')


def chosen_version(fam, ds):
    if PICK_SCOPE == 'fixed':
        return 'adaptation'
    if PICK_SCOPE == 'per_dataset':
        r = by_dataset[(by_dataset.family == fam) & (by_dataset.dataset == ds)]
        if len(r):
            return r.chosen.iloc[0]
    r = by_family[by_family.family == fam]
    return r.chosen.iloc[0] if len(r) else 'adaptation'


by_cell.to_csv(DIRS['tables'] / 'version_choice_by_dataset_policy.csv', index=False)
by_family.to_csv(DIRS['tables'] / 'version_choice_by_method.csv', index=False)
DUEL.to_csv(DIRS['tables'] / 'version_choice_comparisons.csv', index=False)
print('author-code win rate on validation, by method (choice uses PICK_SCOPE = ' + repr(PICK_SCOPE) + '):')
display(by_family.round(3))
print('by dataset and policy:')
display(by_cell.pivot_table(index=['family', 'dataset'], columns='policy', values='author_win_rate').round(2))
""")

md(r"""
## 4. Tables for the main figures

Method names follow the manuscript. A method shown in its author-code version is labelled as such
(for example `FairDRO (author code)`) and keeps the colour of the method in the original palette. Methods added
in the revision get fixed colours so that every figure uses the same colour for the same method.
""")
code(r"""
EXTRA_COLORS = {
    'FERMI': '#882255',
    'FairProjection': '#999933',
    'CMI (stratified)': '#332288',
    'ThresholdOptimizer': '#6F6F6F',
    'ExpGrad (soft mixture)': '#000000',     # same colour as ExpGrad; the two never share a panel under 'split'
    'Uniform random': '#F0E442',     # the colour it had in the original ACS figures
}
for fam, pr in PAIRS.items():
    EXTRA_COLORS[pr['author_label']] = P.METHOD_COLOR_FIXED[fam]
P.METHOD_COLOR_FIXED.update(EXTRA_COLORS)

TEST = D[D.split == 'test']
version_rows = []


def main_table(ds):
    d = D[D.dataset == ds].copy()          # test and validation rows (validation feeds the frontiers)
    for fam, pr in PAIRS.items():
        have = {v: bool((d.method == pr[v]).any()) for v in ('adaptation', 'author')}
        if not any(have.values()):
            continue
        want = chosen_version(fam, ds)
        use = want if have[want] else [v for v in have if have[v]][0]
        d = d[~d.method.isin([pr[v] for v in ('adaptation', 'author') if v != use])]
        label = fam if use == 'adaptation' else pr['author_label']
        d.loc[d.method == pr[use], 'method'] = label
        version_rows.append(dict(dataset=ds, family=fam, shown=use, source_method=pr[use], label=label,
                                 note='' if use == want else 'chosen version not run on this dataset'))
    return d


BOTH = {ds: main_table(ds) for ds in DATASETS}
TABLES = {ds: t[t.split == 'test'].copy() for ds, t in BOTH.items()}       # descriptive panels: test rows
VAL_TABLES = {ds: t[t.split == 'val'].copy() for ds, t in BOTH.items()}    # frontier selection: validation rows
VERSIONS = pd.DataFrame(version_rows)
VERSIONS.to_csv(DIRS['tables'] / 'main_figure_versions.csv', index=False)
display(VERSIONS.pivot(index='family', columns='dataset', values='label').reindex(columns=DATASETS))
""")

md(r"""
## 5. Axis ranges

`ORIGINAL_AXES` holds the ranges of the original plotting notebook (cell 8), including its `ACS_large` entry,
which ACS-large now uses. With `AXES_MODE = 'original+fit'` a range is only ever widened, never narrowed:

* the horizontal range is widened to contain the mean of every single-point baseline (ERM, ExpGrad, Threshold
  Optimizer, uniform random);
* the vertical range is widened to contain every plotted mean (baselines and trade-off points) that lies inside
  the horizontal range.

Error bars and bands may extend past the frame, as in the original figures.

Points far to the right of all baselines, for example the large-rho FairDRO author-code points on ACS-large, are
clipped as in the original figures; the appendix figures show them in full. Every change is printed; set
`AXES_MODE = 'original'` to keep the original ranges exactly.
""")
code(r"""
ORIGINAL_AXES = {   # verbatim from cell 8 of EO_Comparison_Fixed_Github_plots.ipynb
    'Adult': dict(mi_cmi_det_xlim=(-0.005, 0.06), mi_cmi_det_ylim=(-0.01, 0.09),
                  mi_cmi_rand_xlim=(-0.0025, 0.025), mi_cmi_rand_ylim=(-0.005, 0.035),
                  eo_acc_det_xlim=(-0.05, 0.6), eo_acc_det_ylim=(0.10, 0.90),
                  eo_acc_rand_xlim=(-0.025, 0.3), eo_acc_rand_ylim=(0.15, 0.85),
                  eo_auroc_det_xlim=(-0.05, 0.55), eo_auroc_det_ylim=(0.20, 0.90),
                  eo_auroc_rand_xlim=(-0.025, 0.3), eo_auroc_rand_ylim=(0.25, 0.90)),
    'COMPAS': dict(mi_cmi_det_xlim=(-0.005, 0.04), mi_cmi_det_ylim=(-0.01, 0.06),
                   mi_cmi_rand_xlim=(-0.001, 0.01), mi_cmi_rand_ylim=(-0.0025, 0.0125),
                   eo_acc_det_xlim=(-0.025, 0.3), eo_acc_det_ylim=(0.4, 0.7),
                   eo_acc_rand_xlim=(-0.0125, 0.175), eo_acc_rand_ylim=(0.45, 0.6),
                   eo_auroc_det_xlim=(-0.025, 0.3), eo_auroc_det_ylim=(0.25, 0.775),
                   eo_auroc_rand_xlim=(-0.02, 0.175), eo_auroc_rand_ylim=(0.25, 0.75)),
    'Bank': dict(mi_cmi_det_xlim=(-0.0001, 0.002), mi_cmi_det_ylim=(-0.011, 0.09),
                 mi_cmi_rand_xlim=(-0.00025, 0.003), mi_cmi_rand_ylim=(-0.005, 0.055),
                 eo_acc_det_xlim=(-0.01, 0.1), eo_acc_det_ylim=(0.0, 1.1),
                 eo_acc_rand_xlim=(-0.01, 0.08), eo_acc_rand_ylim=(0.0, 1.0),
                 eo_auroc_det_xlim=(-0.01, 0.15), eo_auroc_det_ylim=(0.3, 1.0),
                 eo_auroc_rand_xlim=(-0.01, 0.07), eo_auroc_rand_ylim=(0.3, 1.0)),
    'CelebA': dict(mi_cmi_det_xlim=(-0.001, 0.008), mi_cmi_det_ylim=(-0.05, 0.3),
                   mi_cmi_rand_xlim=(-0.001, 0.008), mi_cmi_rand_ylim=(-0.05, 0.25),
                   eo_acc_det_xlim=(-0.01, 0.16), eo_acc_det_ylim=(0.3, 1.0),
                   eo_acc_rand_xlim=(-0.01, 0.16), eo_acc_rand_ylim=(0.3, 1.0),
                   eo_auroc_det_xlim=(-0.01, 0.15), eo_auroc_det_ylim=(0.2, 1.1),
                   eo_auroc_rand_xlim=(-0.01, 0.15), eo_auroc_rand_ylim=(0.2, 1.0)),
    'ACS': dict(mi_cmi_rand_xlim=(-0.005, 0.04), mi_cmi_rand_ylim=(-0.005, 0.0125),
                mi_cmi_det_xlim=(-0.01, 0.15), mi_cmi_det_ylim=(-0.01, 0.15),
                cmi_acc_rand_xlim=(-0.005, 0.04), cmi_acc_rand_ylim=(0.04, 0.10),
                cmi_acc_det_xlim=(-0.005, 0.04), cmi_acc_det_ylim=(0.0, 0.25),
                cmi_auroc_rand_xlim=(-0.005, 0.04), cmi_auroc_rand_ylim=(0.45, 0.65),
                cmi_auroc_det_xlim=(-0.005, 0.04), cmi_auroc_det_ylim=(0.45, 0.65)),
    'ACS-large': dict(mi_cmi_rand_xlim=(-0.005, 0.04), mi_cmi_rand_ylim=(-0.005, 0.1),   # original 'ACS_large'
                      mi_cmi_det_xlim=(-0.01, 0.15), mi_cmi_det_ylim=(-0.01, 0.5),
                      cmi_acc_rand_xlim=(-0.005, 0.04), cmi_acc_rand_ylim=(0.04, 0.10),
                      cmi_acc_det_xlim=(-0.005, 0.05), cmi_acc_det_ylim=(0.0, 0.25),
                      cmi_auroc_rand_xlim=(-0.005, 0.04), cmi_auroc_rand_ylim=(0.45, 0.9),
                      cmi_auroc_det_xlim=(-0.005, 0.05), cmi_auroc_det_ylim=(0.45, 0.9)),
}

# panel key -> (x column, y column, policy)
def panels(ds):
    x2 = 'cmi_yhat_z_given_y' if ds in ACS_LIKE else 'eo_gap'
    k = 'cmi' if ds in ACS_LIKE else 'eo'
    out = {}
    for pol, s in (('deterministic', 'det'), ('randomized', 'rand')):
        out['mi_cmi_' + s] = ('cmi_yhat_z_given_y', 'mi_yhat_y', pol)
        out[k + '_acc_' + s] = (x2, 'acc', pol)
        out[k + '_auroc_' + s] = (x2, 'auroc', pol)
    return out


def fold_means(df, x, y, pol):
    d = df[df.policy == pol].dropna(subset=[x, y]).copy()
    single = d['lambda'].isna()
    d['lk'] = d['lambda'].fillna(-1.0)
    m = d.groupby(['method', 'lk']).agg(mx=(x, 'mean'), sx=(x, 'std'), my=(y, 'mean'), sy=(y, 'std')).reset_index()
    m['single'] = m['method'].isin(d.loc[single, 'method'])
    return m.fillna({'sx': 0.0, 'sy': 0.0})


def widen(lim, need, pad=0.06):
    lo, hi = lim
    span = max(hi, need[1]) - min(lo, need[0])
    return (lo if need[0] >= lo else need[0] - pad * span, hi if need[1] <= hi else need[1] + pad * span)


AXES, CHANGES = {}, []
for ds in DATASETS:
    AXES[ds] = {}
    for key, (x, y, pol) in panels(ds).items():
        xl, yl = ORIGINAL_AXES[ds][key + '_xlim'], ORIGINAL_AXES[ds][key + '_ylim']
        if AXES_MODE == 'original+fit':
            m = fold_means(TABLES[ds], x, y, pol)
            b = m[m['single']]
            nxl = widen(xl, (b['mx'].min(), b['mx'].max())) if len(b) else xl
            inside = m[(m['mx'] >= nxl[0]) & (m['mx'] <= nxl[1])]
            nyl = widen(yl, (inside['my'].min(), inside['my'].max())) if len(inside) else yl
            if (nxl, nyl) != (xl, yl):
                CHANGES.append(dict(dataset=ds, panel=key, original_xlim=xl, xlim=tuple(np.round(nxl, 5)),
                                    original_ylim=yl, ylim=tuple(np.round(nyl, 5))))
            xl, yl = nxl, nyl
        AXES[ds][key + '_xlim'], AXES[ds][key + '_ylim'] = xl, yl
print('axis ranges widened to show the new results:' if CHANGES else 'all original axis ranges kept')
if CHANGES:
    display(pd.DataFrame(CHANGES))
""")

md(r"""
## 6. Main figures (original calls) and validation-selected frontiers

The loops below are the calls of cells 9 to 13 of the original notebook: information plane (`_mi_`) and
accuracy / AUROC against EO gap (binary) or CMI (ACS, ACS-large), each for the deterministic and the randomized
policy. These panels are **descriptive**: every prespecified candidate's test mean, in parameter order, with no
test-based filtering. ACS-large is in the ACS loop, so it gets the same panels and titles.

**Validation-selected frontiers (`_sel_`)** replace the concave-envelope row. For each method, policy and outer
fold, and for every budget b in `SELECTION_BUDGETS` (a fixed raw-CMI grid set in advance), the candidate with the
largest *validation* MI(Y-hat; Y) among those with *validation* CMI <= b is selected (ties: first value of the
method's grid). The selected candidate is then evaluated once on that fold's test partition. A budget is drawn
only if it is feasible in all five folds, and consecutive budgets that select the same candidates are merged.
Each point is the mean (band: one across-fold standard deviation) of the five selected test results, plotted with
the same original function. Single-candidate baselines (ERM, ExpGrad, Threshold Optimizer, uniform random) need
no selection and appear as points. The test partition never influences which candidate is shown.

**Concave closure (`MIDDLE_ROW = 'closure'`, default).** The middle row shows each method's concave closure, the
randomized frontier of Theorem 2.2, without test-based selection. Within each outer fold, the upper concave
envelope of the method's *validation* (CMI, MI) points is computed over its trained candidates (dominated
candidates, including a dominated lambda = 0 point, are not forced in); for every raw-CMI budget b it gives the
revealed mixture of at most two trained candidates with the largest validation MI under validation CMI <= b, i.e. the
solution of max sum_j a_j MI_j s.t. sum_j a_j CMI_j <= b, sum_j a_j = 1, a >= 0, so the validation curve is
non-decreasing in b. With revealed randomization the mixture's test CMI and MI are the
same convex combination of the two candidates' test values, so each fold gives a test curve over b; the panel draws
the mean of the five fold curves over the whole range of budgets at which every fold is feasible, with no SD band.
`validation_closure_vertices.csv` lists every fold's envelope vertices with their validation and test values.
`MIDDLE_ROW = 'frontier'` draws the earlier validation-selected frontier (single candidates, one-SD bands).

The method-wise concave envelopes of the test measurements (original cell 11) are still written, but to
`appendix_descriptive/` and labelled descriptive, because taking an envelope of test points is itself a selection
on test data.
""")
code(r"""
@contextmanager
def quiet_show():
    # The original functions call plt.show(); keep the figures for saving and draw the previews below instead.
    orig = plt.show
    plt.show = lambda *a, **k: None
    try:
        yield
    finally:
        plt.show = orig


SAVED, LEGENDS = [], {}


# Names shown in the legends (requested by the reviewers): the adaptations carry the suffix "-style", as in the tables,
# and the ERM model with sensitive input is written ERM-Deep (X,Z). Only the displayed text changes.
DISPLAY_NAMES = {'Adversarial': 'Adversarial-style', 'FR-Train': 'FR-Train-style', 'FairDRO': 'FairDRO-style',
                 'InfoFair': 'InfoFair-style', 'FairDummy': 'FairDummy-style', 'ERM-Deep ([Z|X])': 'ERM-Deep (X,Z)'}


def finish(fig, ax, pdf_path, ds, shared):
    # The figure is saved exactly as the original functions save it (dpi 300, tight box); with a shared legend the
    # in-panel legend is removed first and its entries are collected for the dataset's legend strip.
    if shared:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            LEGENDS.setdefault(ds, {}).setdefault(DISPLAY_NAMES.get(ll, ll), hh)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    elif ax.get_legend() is not None:
        for t in ax.get_legend().get_texts():
            t.set_text(DISPLAY_NAMES.get(t.get_text(), t.get_text()))
    fig.savefig(pdf_path, dpi=300, bbox_inches='tight')
    if SAVE_PNG:
        fig.savefig(Path(pdf_path).with_suffix('.png'), dpi=110, bbox_inches='tight')
    plt.close(fig)
    SAVED.append(Path(pdf_path))


def pareto(df, ds, x, y, pol, xlim, ylim, title, path, shared=None):
    shared = (LEGEND_MODE == 'shared') if shared is None else shared
    with quiet_show(), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fig, ax = P.plot_pareto_gridlines(df, x_col=x, y_col=y, policy=pol, title=title, xlim=xlim, ylim=ylim,
                                          save_path=None, add_inset_full_range=False)
    if pol == 'deterministic' and df.method.isin(['ExpGrad', 'ThresholdOptimizer']).any():
        ax.set_title(ax.get_title().replace('policy: deterministic', 'policy: decision rules'))
    finish(fig, ax, path, ds, shared)


def envelope(df, ds, pol, xlim, ylim, title, path):
    with quiet_show(), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fig, ax = P.plot_methodwise_concave_envelopes_mi_cmi(df, policy=pol, title=title,
                                                             x_col='cmi_yhat_z_given_y', y_col='mi_yhat_y',
                                                             xlim=xlim, ylim=ylim, save_path=None,
                                                             show_lambda0_anchor=False)
    if pol == 'deterministic' and df.method.isin(['ExpGrad', 'ThresholdOptimizer']).any():
        ax.set_title(ax.get_title().replace('policy: deterministic', 'policy: decision rules'))
    finish(fig, ax, path, ds, LEGEND_MODE == 'shared')


def legend_strip(ds, path, ncol=6):
    # One legend for a dataset figure: line entries (trade-off sweeps) first, then point baselines.
    items = LEGENDS.get(ds, {})
    if not items:
        return None
    lines = [(l, h) for l, h in items.items() if isinstance(h, matplotlib.lines.Line2D)]
    other = [(l, h) for l, h in items.items() if not isinstance(h, matplotlib.lines.Line2D)]
    labels, handles = zip(*sorted(lines) + other)
    fig = plt.figure(figsize=(16, 0.5 + 0.42 * int(np.ceil(len(labels) / ncol))))
    fig.legend(handles, labels, loc='center', ncol=ncol, frameon=False, fontsize=15)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    if SAVE_PNG:
        fig.savefig(Path(path).with_suffix('.png'), dpi=110, bbox_inches='tight')
    plt.close(fig)
    return path


def validation_frontier(ds, pol, budgets=SELECTION_BUDGETS):
    # Rows to plot (selected test rows, 'lambda' := budget) and the per-fold selection record.
    te, va = TABLES[ds], VAL_TABLES[ds]
    te, va = te[te.policy == pol], va[va.policy == pol].dropna(subset=['cmi_yhat_z_given_y', 'mi_yhat_y'])
    plot_rows, record = [], []
    for m in pd.unique(te.method):
        tm, vm = te[te.method == m], va[va.method == m]
        if tm['lambda'].isna().all():                       # single candidate: nothing to select
            plot_rows.append(tm.assign(frontier_budget=np.nan, selected_lambda=np.nan))
            continue
        folds = sorted(set(tm.fold) & set(vm.fold))
        prev = None
        for b in budgets:
            picks = []
            for f in folds:
                ok = vm[(vm.fold == f) & (vm.cmi_yhat_z_given_y <= b)]
                if ok.empty:
                    picks = None
                    break
                best = ok.sort_values(['mi_yhat_y', 'lambda'], ascending=[False, True]).iloc[0]
                picks.append((f, float(best['lambda']), float(best.cmi_yhat_z_given_y), float(best.mi_yhat_y)))
            if picks is None or len(picks) < 5:
                continue                                   # draw only budgets feasible in all five folds
            key = tuple(p[1] for p in picks)
            if key == prev:
                continue                                   # same candidates as the previous budget
            prev = key
            for f, lam, vc, vmi in picks:
                r = tm[(tm.fold == f) & np.isclose(tm['lambda'], lam)]
                plot_rows.append(r.assign(frontier_budget=b, selected_lambda=lam))
                record.append(dict(dataset=ds, method=m, policy=pol, budget=b, fold=f, selected_lambda=lam,
                                   val_cmi=vc, val_mi=vmi, test_cmi=float(r.cmi_yhat_z_given_y.iloc[0]),
                                   test_mi=float(r.mi_yhat_y.iloc[0]), test_acc=float(r.acc.iloc[0]),
                                   test_meets_budget=bool(r.cmi_yhat_z_given_y.iloc[0] <= b)))
    out = pd.concat(plot_rows, ignore_index=True)
    out['lambda'] = out['frontier_budget']                 # curve index for the original plotting function
    return out, pd.DataFrame(record)


def frontier_vertices(vx, vy, anchor=None, x_tol=1e-10):
    # Indices of the upper concave envelope of (vx, vy) (x = violation, y = utility), computed as in the original
    # manuscript (P.upper_concave_envelope_with_anchor): near-equal x merged keeping the highest y, dominated points
    # removed, slopes non-increasing; an optional anchor is re-inserted even when it is dominated (the closure below
    # passes anchor=None, so it is the validation-optimal frontier over the trained candidates).
    merged = []
    for i in np.argsort(vx, kind='stable'):
        if merged and abs(vx[i] - vx[merged[-1]]) <= x_tol:
            if vy[i] > vy[merged[-1]]:
                merged[-1] = i
        else:
            merged.append(i)
    nondom, best = [], -np.inf
    for i in merged:
        if vy[i] > best + 1e-12:
            nondom.append(i)
            best = vy[i]
    hull = []
    for i in nondom:
        hull.append(i)
        while len(hull) >= 3:
            a, b, c = hull[-3], hull[-2], hull[-1]
            if (vy[c] - vy[b]) / max(vx[c] - vx[b], 1e-14) > (vy[b] - vy[a]) / max(vx[b] - vx[a], 1e-14) + 1e-12:
                hull.pop(-2)
            else:
                break
    if anchor is not None and anchor not in hull and not any(abs(vx[anchor] - vx[h]) <= x_tol for h in hull):
        hull = sorted(hull + [anchor], key=lambda i: vx[i])
    return hull


CLOSURE_GRID = np.unique(np.r_[0.0, np.geomspace(1e-6, 1.0, 600)])


def validation_closure(ds, pol, grid=CLOSURE_GRID):
    # Concave closure selected on validation data and evaluated on test data. Within each outer fold, the upper
    # concave envelope of the method's VALIDATION (CMI, MI) points gives, for every budget b, the revealed mixture
    # of at most two trained candidates with the largest validation MI under validation CMI <= b. Under revealed
    # randomization the mixture's test CMI and MI are the same convex combination of the two candidates' test
    # values, so each fold gives a test curve indexed by b; the curve shown is the mean of the five fold curves
    # (no SD), drawn for budgets at which every fold is feasible.
    X, Y = 'cmi_yhat_z_given_y', 'mi_yhat_y'
    te, va = TABLES[ds], VAL_TABLES[ds]
    te, va = te[te.policy == pol].dropna(subset=[X, Y]), va[va.policy == pol].dropna(subset=[X, Y])
    rows, verts = [], []
    for m in pd.unique(te.method):
        tm, vm = te[te.method == m], va[va.method == m]
        if tm['lambda'].isna().all():                          # single candidate: fold-mean point
            rows.append({'method': m, 'policy': pol, 'lambda': np.nan, X: tm[X].mean(), Y: tm[Y].mean(),
                         'dataset': ds})
            continue
        curves = []
        for f in sorted(set(tm.fold) & set(vm.fold)):
            t = tm[tm.fold == f].assign(_k=lambda d: d['lambda'].round(8)).drop_duplicates('_k').set_index('_k')
            v = vm[vm.fold == f].assign(_k=lambda d: d['lambda'].round(8)).drop_duplicates('_k')
            v = v[v._k.isin(t.index)]
            if v.empty:
                continue
            vx, vy, keys = v[X].to_numpy(float), v[Y].to_numpy(float), v._k.to_numpy()
            # lambda = 0 anchor restored (decided 2026-10-31, after the shared zero-penalty point): for the methods whose
            # lambda = 0 point is the shared ERM ([Z|X]) fit, every closure keeps the ERM point as its endpoint, even
            # when it is dominated on validation. FairProjection (lambda = tolerance) and FairDummy (no zero point) get
            # no anchor.
            zero = np.flatnonzero(np.isclose(keys, 0.0))
            use_anchor = bool(len(zero)) and FRES.SHARED_LAMBDA0 and m in FRES.SHARED_LAMBDA0_METHODS
            H = frontier_vertices(vx, vy, anchor=int(zero[0]) if use_anchor else None)
            cx = vx[H]
            tx, ty = t.loc[keys[H], X].to_numpy(float), t.loc[keys[H], Y].to_numpy(float)
            curves.append((cx, tx, ty))
            verts += [{'dataset': ds, 'method': m, 'policy': pol, 'fold': f, 'vertex': i, 'lambda': float(keys[h]),
                       'val_cmi': float(vx[h]), 'val_mi': float(vy[h]), 'test_cmi': float(a), 'test_mi': float(b)}
                      for i, (h, a, b) in enumerate(zip(H, tx, ty))]
        if len(curves) < 5:
            continue
        start, stop = max(c[0][0] for c in curves), max(c[0][-1] for c in curves)
        for b in np.unique(np.r_[start, grid[(grid > start) & (grid < stop)], stop]):
            rows.append({'method': m, 'policy': pol, 'lambda': float(b), 'dataset': ds,
                         X: float(np.mean([np.interp(b, cx, tx) for cx, tx, _ in curves])),
                         Y: float(np.mean([np.interp(b, cx, ty) for cx, _, ty in curves]))})
    return pd.DataFrame(rows), pd.DataFrame(verts)


def closure_plot(df, ds, pol, xlim, ylim, title, path, shared=None):
    shared = (LEGEND_MODE == 'shared') if shared is None else shared
    if AXES_MODE == 'original+fit' and len(df):               # never clip a closure: widen the y-range if needed
        inside = df[(df['cmi_yhat_z_given_y'] >= xlim[0]) & (df['cmi_yhat_z_given_y'] <= xlim[1])]
        if len(inside):
            ylim = widen(ylim, (inside['mi_yhat_y'].min(), inside['mi_yhat_y'].max()))
    with quiet_show(), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fig, ax = P.plot_pareto_gridlines(df, x_col='cmi_yhat_z_given_y', y_col='mi_yhat_y', policy=pol, title=title,
                                          xlim=xlim, ylim=ylim, save_path=None, add_inset_full_range=False,
                                          show_std_bands=False)
    for line in ax.get_lines():                                # continuous curves: no per-budget markers
        if len(line.get_xdata()) > 1:
            line.set_marker('None')
    if pol == 'deterministic' and df.method.isin(['ExpGrad', 'ThresholdOptimizer']).any():
        ax.set_title(ax.get_title().replace('policy: deterministic', 'policy: decision rules'))
    finish(fig, ax, path, ds, shared)


MAIN, DESC = DIRS['main'], DIRS['appendix_descriptive']
FRONTIERS, FRONTIER_RECORDS = {}, []
CLOSURES, CLOSURE_VERTICES = {}, []
for ds in DATASETS:
    df, A, n = TABLES[ds], AXES[ds], fname(ds)
    acs = ds in ACS_LIKE
    det_title = f'{ds}: deterministic hard policy' if acs else f'{ds}: decision rules'
    # information plane (cells 9 and 10), descriptive
    pareto(df, ds, 'cmi_yhat_z_given_y', 'mi_yhat_y', 'deterministic', A['mi_cmi_det_xlim'], A['mi_cmi_det_ylim'],
           det_title, MAIN / f'{n}_mi_det.pdf')
    pareto(df, ds, 'cmi_yhat_z_given_y', 'mi_yhat_y', 'randomized', A['mi_cmi_rand_xlim'], A['mi_cmi_rand_ylim'],
           f'{ds}: randomized policy', MAIN / f'{n}_mi_rand.pdf')
    # middle row: validation-selected concave closure (or the earlier validation-selected frontier)
    for pol, s in (('deterministic', 'det'), ('randomized', 'rand')):
        sel, rec = validation_frontier(ds, pol)
        FRONTIERS[(ds, pol)] = sel
        FRONTIER_RECORDS.append(rec)
        clo, ver = validation_closure(ds, pol)
        CLOSURES[(ds, pol)] = clo
        CLOSURE_VERTICES.append(ver)
        if MIDDLE_ROW == 'closure':
            closure_plot(clo, ds, pol, A[f'mi_cmi_{s}_xlim'], A[f'mi_cmi_{s}_ylim'],
                         f'{ds}: concave closure (validation-selected)', MAIN / f'{n}_sel_{s}.pdf')
        else:
            pareto(sel, ds, 'cmi_yhat_z_given_y', 'mi_yhat_y', pol, A[f'mi_cmi_{s}_xlim'], A[f'mi_cmi_{s}_ylim'],
                   f'{ds}: validation-selected', MAIN / f'{n}_sel_{s}.pdf')
    # method-wise concave envelopes of test points (cell 11): descriptive, appendix only
    for pol, s in (('deterministic', 'det'), ('randomized', 'rand')):
        envelope(df, ds, pol, A[f'mi_cmi_{s}_xlim'], A[f'mi_cmi_{s}_ylim'],
                 f'{ds}: test envelopes (descriptive)', DESC / f'{n}_env_{s}.pdf')
    # accuracy and AUROC (cell 12: against EO gap; cell 13: against CMI for ACS)
    x2, k = ('cmi_yhat_z_given_y', 'cmi') if acs else ('eo_gap', 'eo')
    for y, tag, key in (('acc', 'acc', 'acc'), ('auroc', 'roc', 'auroc')):
        pareto(df, ds, x2, y, 'deterministic', A[f'{k}_{key}_det_xlim'], A[f'{k}_{key}_det_ylim'],
               det_title, MAIN / f'{n}_{tag}_det.pdf')
        pareto(df, ds, x2, y, 'randomized', A[f'{k}_{key}_rand_xlim'], A[f'{k}_{key}_rand_ylim'],
               f'{ds}: randomized policy', MAIN / f'{n}_{tag}_rand.pdf')
    if LEGEND_MODE == 'shared':
        legend_strip(ds, MAIN / f'{n}_shared_legend.pdf')
FRONTIER_RECORDS = pd.concat(FRONTIER_RECORDS, ignore_index=True)
FRONTIER_RECORDS.to_csv(DIRS['tables'] / 'validation_frontier_selections.csv', index=False)
CLOSURE_VERTICES = pd.concat(CLOSURE_VERTICES, ignore_index=True)
CLOSURE_VERTICES.to_csv(DIRS['tables'] / 'validation_closure_vertices.csv', index=False)
print(len(SAVED), 'figures written (main + descriptive envelopes) | legend mode:', LEGEND_MODE)
att = (FRONTIER_RECORDS.groupby(['dataset', 'policy']).test_meets_budget.mean().unstack().reindex(DATASETS))
print('share of validation-selected points whose TEST CMI meets the budget (selection never used test data):')
display(att.round(2))
""")

md(r"""
### Preview in the manuscript layout

Each dataset figure keeps the manuscript's six-panel layout: descriptive information-plane sweeps (randomized,
deterministic), validation-selected frontiers (randomized, deterministic) in place of the test envelopes, and
descriptive accuracy and AUROC for the randomized policy.
""")
code(r"""
LAYOUT = [('mi_rand', 'mi_det'), ('sel_rand', 'sel_det'), ('acc_rand', 'roc_rand')]


def preview(paths_grid, title):
    if not SAVE_PNG:
        print('SAVE_PNG is False: no preview'); return
    nr, nc = len(paths_grid), len(paths_grid[0])
    fig, axes = plt.subplots(nr, nc, figsize=(7.2 * nc, 4.45 * nr), dpi=60)
    axes = np.atleast_2d(axes)
    for i, row in enumerate(paths_grid):
        for j, p in enumerate(row):
            ax = axes[i, j]; ax.axis('off')
            if p is not None and Path(p).with_suffix('.png').exists():
                ax.imshow(plt.imread(Path(p).with_suffix('.png')))
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


for ds in DATASETS:
    n = fname(ds)
    preview([[MAIN / f'{n}_{a}.pdf', MAIN / f'{n}_{b}.pdf'] for a, b in LAYOUT], ds)
    strip = MAIN / f'{n}_shared_legend.png'
    if LEGEND_MODE == 'shared' and strip.exists():
        img = plt.imread(strip)
        fig = plt.figure(figsize=(14, 14 * img.shape[0] / img.shape[1]), dpi=60)
        plt.imshow(img); plt.axis('off'); plt.show()
""")

md(r"""
### Plot-point reference tables

As in cells 14 to 16 of the original notebook: the mean and standard deviation over folds behind every plotted
point (descriptive and validation-selected panels), and the descriptive envelope vertices, one CSV per dataset.
`validation_frontier_selections.csv` lists, for every budget and fold, the selected trade-off value with its
validation and test values.
""")
code(r"""
def plot_points(df, ds, x, y, pol):
    d = df[df.policy == pol].dropna(subset=[x, y]).copy()
    d['lk'] = d['lambda'].fillna(-1.0)
    t = (d.groupby(['method', 'policy', 'lk'])
         .agg(lambda_=('lambda', 'first'), x_mean=(x, 'mean'), x_std=(x, 'std'),
              y_mean=(y, 'mean'), y_std=(y, 'std'), n_folds=(y, 'count')).reset_index())
    t = t.drop(columns='lk').rename(columns={'lambda_': 'lambda'})
    t.insert(0, 'dataset', ds); t.insert(3, 'x_metric', x); t.insert(4, 'y_metric', y)
    return t


def envelope_points(df, ds, pol):
    rows = []
    for m in pd.unique(df[df.policy == pol].method):
        pts, anchor = P._method_policy_mean_points_with_anchor(df, method=m, policy=pol)
        if len(pts) == 0:
            continue
        hull = P.upper_concave_envelope_with_anchor(pts, anchor_point=anchor, x_tol=1e-10)
        rows += [dict(dataset=ds, method=m, policy=pol, envelope_index=i, cmi=hx, mi=hy)
                 for i, (hx, hy) in enumerate(hull)]
    return pd.DataFrame(rows)


for ds in DATASETS:
    df = TABLES[ds]
    pts = [plot_points(df, ds, x, y, pol).assign(panel='descriptive') for (x, y, pol) in panels(ds).values()]
    mid = CLOSURES if MIDDLE_ROW == 'closure' else FRONTIERS
    pts += [plot_points(mid[(ds, pol)], ds, 'cmi_yhat_z_given_y', 'mi_yhat_y', pol)
            .rename(columns={'lambda': 'budget'})
            .assign(panel='validation-selected closure' if MIDDLE_ROW == 'closure' else 'validation-selected')
            for pol in ('randomized', 'deterministic')]
    pd.concat(pts, ignore_index=True).to_csv(DIRS['tables'] / f'{fname(ds)}_plot_points.csv', index=False)
    env = pd.concat([envelope_points(df, ds, p) for p in ('randomized', 'deterministic')], ignore_index=True)
    env.to_csv(DIRS['tables'] / f'{fname(ds)}_envelope_points.csv', index=False)
print('reference tables written to', rel(DIRS['tables']))
""")

md(r"""
## 7. Appendix: our adaptation versus the author-code version

For every method with both versions and every dataset where both were run: the information plane with the same
plotting function, the randomized policy on the left and the deterministic policy on the right, with the ERM
references. Axis ranges are automatic so that every trade-off point of both versions is visible. Colours: our
adaptation keeps the method colour, the author-code version is black.
""")
code(r"""
APPX = DIRS['appendix']
AUTHOR_COLOR = '#000000'
APPX_FIGS = {}


@contextmanager
def palette(mapping):
    old = {k: P.METHOD_COLOR_FIXED.get(k) for k in mapping}
    P.METHOD_COLOR_FIXED.update(mapping)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                P.METHOD_COLOR_FIXED.pop(k, None)
            else:
                P.METHOD_COLOR_FIXED[k] = v


for fam, pr in PAIRS.items():
    lab_a, lab_b = f'{fam} (our adaptation)', pr['author_label']
    for ds in DATASETS:
        d = TEST[(TEST.dataset == ds) & TEST.method.isin([pr['adaptation'], pr['author'], 'ERM-Deep (X)', 'ERM-Deep ([Z|X])'])].copy()
        if not ((d.method == pr['adaptation']).any() and (d.method == pr['author']).any()):
            continue
        d['method'] = d['method'].replace({pr['adaptation']: lab_a, pr['author']: lab_b})
        with palette({lab_a: P.METHOD_COLOR_FIXED[fam], lab_b: AUTHOR_COLOR}):
            for pol, s in (('randomized', 'rand'), ('deterministic', 'det')):
                path = APPX / f'{fname(ds)}_{fam}_versions_mi_{s}.pdf'
                title = f'{ds}: {fam} versions'
                pareto(d, ds, 'cmi_yhat_z_given_y', 'mi_yhat_y', pol, None, None, title, path, shared=False)
                APPX_FIGS.setdefault(fam, {}).setdefault(ds, {})[s] = path
print(sum(len(v) * 2 for v in APPX_FIGS.values()), 'appendix figures written to', rel(APPX))

for fam, per_ds in APPX_FIGS.items():
    preview([[per_ds[ds]['rand'], per_ds[ds]['det']] for ds in per_ds], f'{fam}: our adaptation vs author code')
""")

md(r"""
## 8. LaTeX snippets

* `latex/main_figures.tex`: the six-panel layout for all six datasets (ACS-large included), with the
  validation-selected frontiers in the middle row.
* `latex/operating_points.tex`: appendix subsection stating how operating points are chosen and kept separate from
  test evaluation (label `append:operating_points`, cited by the captions; it cites a tuning table `tab:tuning`).
* `latex/appendix_versions.tex` and `latex/version_choice_table.tex`: adapted versus author-code versions.
* `latex/appendix_descriptive_envelopes.tex`: the test envelopes of the submitted manuscript, labelled descriptive.

Copy `results/manuscript_figures/{main,appendix,appendix_descriptive}` to `LATEX_FIG_DIR` in the manuscript folder
(or change `LATEX_FIG_DIR`). Captions are drafts to edit.
""")
code(r"""
BS = chr(92)
NAMES = {'Adult': 'Adult', 'COMPAS': 'COMPAS', 'Bank': 'Bank', 'CelebA': 'CelebA',
         'ACS': 'ACSOccupation', 'ACS-large': 'ACSOccupation-Large'}


def sub(path):
    return BS + 'subfloat{' + BS + 'includegraphics[width=0.49' + BS + 'textwidth]{' + path + '}}'


def shown_versions(ds):
    v = VERSIONS[(VERSIONS.dataset == ds) & (VERSIONS.shown == 'author')]
    return ', '.join(v.label) if len(v) else 'none'


blocks = []
for ds in DATASETS:
    n = fname(ds)
    acs = ds in ACS_LIKE
    xname = 'CMI' if acs else 'EO gap'
    rows = []
    for a, b in LAYOUT:
        rows.append(sub(f'{LATEX_FIG_DIR}/main/{n}_{a}.pdf') + chr(10) + sub(f'{LATEX_FIG_DIR}/main/{n}_{b}.pdf'))
    cap = (BS + 'textbf{' + NAMES[ds] + ' comparison.} '
           'Top: descriptive test sweeps, randomized outputs (left) and decision rules (right). '
           + ('Middle: concave closure selected on validation data: within each fold, the upper concave envelope of '
              'the validation (CMI, MI) points gives, for each raw-CMI budget, the revealed mixture of trained '
              'candidates with the largest validation MI; the curve is the mean over the five folds of that '
              "mixture's test values (no SD shown). "
              if MIDDLE_ROW == 'closure' else
              'Middle: maximize same-fold validation MI under each raw-CMI budget, then report test values; '
              'all five folds must be validation-feasible. ')
           + 'Bottom: accuracy and AUROC against ' + xname + '. '
           'Means and one across-fold SD are descriptive, not confidence intervals. '
           'The pooled validation preference between implementation versions is descriptive; W3 tables keep versions separate. '
           'Author-code versions shown: ' + shown_versions(ds) + '.'
           + (' Native ExpGrad and Threshold Optimizer remain stochastic in the decision-rules panel; '
              'the randomized panel uses the ExpGrad soft-mixture adaptation.'
              if (EXPGRAD_PLACEMENT == 'split' and TO_PLACEMENT == 'decision_rules' and not acs) else ''))
    legend = ''
    if LEGEND_MODE == 'shared':
        legend = (BS + 'par' + BS + 'vspace{2pt}' + BS + 'includegraphics[width=0.98' + BS + 'textwidth]{'
                  + f'{LATEX_FIG_DIR}/main/{n}_shared_legend.pdf' + '}' + chr(10))
    blocks.append(BS + 'begin{figure*}[!p]' + chr(10) + BS + 'centering' + chr(10) + BS + 'setlength{' + BS + 'tabcolsep}{1pt}' + chr(10)
                  + (' ' + BS + BS + chr(10)).join(rows) + chr(10) + legend + BS + 'caption{' + BS + 'sx{' + cap + '}}' + chr(10)
                  + BS + 'label{fig:' + n + '_combined}' + chr(10) + BS + 'end{figure*}' + chr(10))
(DIRS['latex'] / 'main_figures.tex').write_text(chr(10).join(blocks))

ablocks = []
for fam, per_ds in APPX_FIGS.items():
    rows = []
    for ds, p in per_ds.items():
        rows.append(sub(f'{LATEX_FIG_DIR}/appendix/{p["rand"].name}') + chr(10) + sub(f'{LATEX_FIG_DIR}/appendix/{p["det"].name}'))
    cap = (BS + 'textbf{' + fam + ': our adaptation versus the author-code version (' + PAIRS[fam]['author_label'] + ').} '
           'Information plane on the test folds, randomized policy (left) and deterministic policy (right), one row per '
           'dataset (' + ', '.join(NAMES[d] for d in per_ds) + '). Means over five outer folds; bands are one across-fold '
           'standard deviation. The version used in the main figures was chosen on validation data only (Table~' + BS + 'ref{tab:version_choice}).')
    ablocks.append(BS + 'begin{figure*}[!p]' + chr(10) + BS + 'centering' + chr(10) + BS + 'setlength{' + BS + 'tabcolsep}{1pt}' + chr(10)
                   + (' ' + BS + BS + chr(10)).join(rows) + chr(10) + BS + 'caption{' + cap + '}' + chr(10)
                   + BS + 'label{fig:versions_' + fam.replace('-', '') + '}' + chr(10) + BS + 'end{figure*}' + chr(10))
(DIRS['latex'] / 'appendix_versions.tex').write_text(chr(10).join(ablocks))

piv = by_cell.pivot_table(index=['family', 'dataset'], columns='policy', values='author_win_rate').reset_index()
lines = [BS + 'begin{table}[t]', BS + 'centering', BS + 'small',
         BS + 'begin{tabular}{llccl}', BS + 'hline',
         'Method & Dataset & Randomized & Deterministic & Shown in main figures ' + BS + BS, BS + 'hline']
for _, r in piv.iterrows():
    shown = VERSIONS[(VERSIONS.dataset == r.dataset) & (VERSIONS.family == r.family)].label
    f = lambda v: '--' if pd.isna(v) else f'{v:.2f}'
    lines.append(f'{r.family} & {NAMES[r.dataset]} & {f(r.get("randomized"))} & {f(r.get("deterministic"))} & '
                 f'{shown.iloc[0] if len(shown) else "--"} ' + BS + BS)
lines += [BS + 'hline', BS + 'end{tabular}',
          BS + 'caption{Share of validation comparisons won by the author-code version against our adaptation '
          '(same fold, policy and raw-CMI budget; ties count one half). The choice uses validation data only.}',
          BS + 'label{tab:version_choice}', BS + 'end{table}']
(DIRS['latex'] / 'version_choice_table.tex').write_text(chr(10).join(lines) + chr(10))

# operating-point protocol (appendix text; edit the table reference for the tuning table)
nb = len(SELECTION_BUDGETS)
op_text = r'''\subsection{Operating points and selection}
\label{append:operating_points}
\paragraph{Trade-off grids.} Each method is trained on a grid of trade-off values fixed before any result was
inspected (Table~\ref{tab:tuning}: the values, their meaning---mixture weight, multiplier, uncertainty radius or
post-processing tolerance---and the remaining hyperparameters).
\paragraph{Policies.} A trained model defines two policies. The randomized policy samples
$\hat Y\sim Q(\cdot\mid x,z)$ from the model's class probabilities, and its MI and CMI are computed analytically
from soft counts; for ExpGrad, $Q$ is the weighted average of its base networks' probabilities. For binary data
the deterministic rule thresholds the score at the value maximizing validation accuracy minus
$\lambda_{\det}$ times the EO gap over a 256-point quantile grid, with $\lambda_{\det}=v$ for a knob
$v\in[0,1]$ (mixture weights) and $\lambda_{\det}=v/(1+v)$ for a multiplier or radius $v$, the mapping the
submitted experiments used for adversarial training. For multiclass data it is the argmax. Policies that
randomize over hard decisions (Fairlearn's ExpGrad mixture and the Threshold Optimizer) are compared with the
deterministic rules.
\paragraph{Displayed curves.} Descriptive panels show every candidate's test mean in parameter order; no test
Pareto filtering or envelope is applied, and they support no deployment claim. Frontier panels are traced within
each outer fold $k$: for each budget $b$ on a fixed grid of NB raw-CMI values (zero and log-spaced values from
$10^{-5}$ to $0.5$, including the table budgets), we select
$j^*_k(b)\in\arg\max\{\widehat I^{\,\rm val}_{kj}(\hat Y;Y):\ \widehat{\rm CMI}^{\,\rm val}_{kj}\le b\}$, breaking
ties by grid order, and evaluate $j^*_k(b)$ once on fold $k$'s test partition. A budget is shown only if it is
feasible in all five folds, and we report the share of selected test results that meet the budget.
The concave-closure panels use revealed mixtures: within fold $k$, the upper concave envelope of the validation
points $(\widehat{\rm CMI}^{\,\rm val}_{kj},\widehat I^{\,\rm val}_{kj})$ (with the $\lambda=0$ point kept, as in the
submitted envelopes) gives for each $b$ the mixture of at most two candidates with the largest validation MI under
validation CMI $\le b$. Its test CMI and MI are the same convex combination of the two candidates' test values;
the curve is the mean of the five fold curves.
\paragraph{Separation from test evaluation.} Within a fixed implementation, thresholds, trade-off parameters,
and FairProjection tolerances use that outer fold's inner training and validation data. Thresholds and
selection reuse the same validation split, so validation values are optimistic. The pooled preference between
implementation versions in Table~\ref{tab:version_choice} is descriptive: another fold's validation set can
contain the current fold's test observations. The W3 tables therefore report implementations separately,
without this pooled preference; frontiers conditional on that preference do not establish a fully nested
comparison between implementation versions.
'''.replace('NB', str(nb))
(DIRS['latex'] / 'operating_points.tex').write_text(op_text)

dblocks = []
for ds in DATASETS:
    n = fname(ds)
    rows = sub(f'{LATEX_FIG_DIR}/appendix_descriptive/{n}_env_rand.pdf') + chr(10) + \
        sub(f'{LATEX_FIG_DIR}/appendix_descriptive/{n}_env_det.pdf')
    cap = (BS + 'textbf{' + NAMES[ds] + ': test envelopes (descriptive).} Method-wise upper concave envelopes of '
           'the test means, randomized policy (left) and deterministic rules (right), drawn as in the submitted '
           'manuscript. An envelope of test points is a selection on test data, so these panels are descriptive and '
           'are not used for any comparison; the validation-selected frontiers are in Figure~' + BS + 'ref{fig:' + n + '_combined}.')
    dblocks.append(BS + 'begin{figure*}[!p]' + chr(10) + BS + 'centering' + chr(10) + rows + chr(10)
                   + BS + 'caption{' + cap + '}' + chr(10) + BS + 'label{fig:' + n + '_envelopes}' + chr(10)
                   + BS + 'end{figure*}' + chr(10))
(DIRS['latex'] / 'appendix_descriptive_envelopes.tex').write_text(chr(10).join(dblocks))
for name in ('main_figures.tex', 'operating_points.tex', 'appendix_versions.tex',
             'version_choice_table.tex', 'appendix_descriptive_envelopes.tex'):
    path = DIRS['latex'] / name
    path.write_text(BS + 'sx{' + chr(10) + path.read_text() + chr(10) + '}' + chr(10))
print('LaTeX written to', rel(DIRS['latex']))
""")

md(r"""
## 9. W3: final-source compact tables, bias checks, and comparison stability

All implementations are kept separately here. Compact tables maximize validation accuracy under EO gap <= .05
on binary datasets and raw CMI <= .001 on ACS; the bias appendix maximizes accuracy under raw CMI <= .001;
frontier checks maximize MI under each stated raw-CMI budget. Each fold keeps the same candidate before and
after signed correction. Infeasible folds remain in denominators; partial-fold means are not ranked.

Half-sample checks use 100 balanced random partitions of the saved test predictions, without retraining or
sampling categorical labels. The mean half-minus-full contrast tests the leading 1/n approximation; Monte
Carlo errors describe partition variability, not population uncertainty. Sparse ACS-small results are not
certified by applying this correction. The original full-support screen is not a validity theorem.
""")
code(r"""
# Superseded: the W3 tables quoted in the manuscript and the response are built by tools/build_rr9t3_tables.py
# (raw validation CMI <= 1e-3 on all six tasks) and tools/check_estimator_rates.py. Set True to rerun this older
# diagnostic (EO-gap budget on the binary tasks), which writes w3_* files to tables/ and latex/.
RUN_W3_SECTION9 = False
if RUN_W3_SECTION9:
    from paperrepro.revised.w3_diagnostics import run as build_w3
    W3 = build_w3(D, ROOT, OUT, VERSIONS,
                  source_paths=[RESULTS_CSV, RETRAIN_FIXES_CSV, FAIRPROJ_V2_CSV,
                                OPERATING_POINTS_CSV, EXPGRAD_SOFT_CSV],
                  frontier_records=FRONTIER_RECORDS, repeats=W3_HALF_SAMPLE_REPEATS)
    display(W3['summary'].query("rule_id == 'compact' and method == 'CMI'"))
    display(W3['half_sample'].query("rule_id == 'compact' and method == 'CMI'"))
else:
    print('section 9 skipped (superseded by tools/build_rr9t3_tables.py and tools/check_estimator_rates.py)')
""")

md(r"""
## 10. Files written

| Folder | Content |
|---|---|
| `main/` | `<dataset>_{mi,sel,acc,roc}_{rand,det}.pdf` (+ `.png`) for Adult, COMPAS, Bank, CelebA, ACS, ACS_large; `mi`, `acc`, `roc` keep the manuscript `Plots/` names, `sel` are the validation-selected frontiers |
| `appendix/` | `<dataset>_<method>_versions_mi_{rand,det}.pdf` (+ `.png`) |
| `appendix_descriptive/` | `<dataset>_env_{rand,det}.pdf`: the submitted manuscript's test envelopes, labelled descriptive |
| `tables/` | `row_provenance.csv`, `version_choice_*.csv`, `main_figure_versions.csv`, `validation_frontier_selections.csv`, `<dataset>_plot_points.csv`, `<dataset>_envelope_points.csv` |
| `tables/w3_*.csv` | final-source compact selections and summaries, matched R3 frontier diagnostics, half-sample checks, budget attainment, complete-fold rank stability; `w3_manifest.json` hashes all five inputs |
| `latex/` | `main_figures.tex`, `operating_points.tex`, `appendix_versions.tex`, `version_choice_table.tex`, `appendix_descriptive_envelopes.tex` |
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
NB.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NB)
print("wrote", NB.relative_to(ROOT))
