"""
Experiment drivers shared by the notebooks and run_all.py.

E1  binary benchmarks (Adult, COMPAS, Bank, CelebA): all baselines, validation selection
E2  ACS multiclass / multigroup: ACS-Large main, ACS-small stress test, cell counts,
    batch-size ablation on ACS-Large, runtime (optimization overhead)
E3  theory checks: exact synthetic frontier, Thm 2.2 / 2.8, secant line, I(X;Z|Y) probe,
    semi-synthetic Adult with Z~ ~ P(Z|Y)
E4  estimator checks (numpy only): soft-count bias formula, concentration bound,
    sparse-cell regime, noise floors of reported numbers
E5  ablations: gradient normalization, fixed multiplier, debiased penalty, MI utility,
    budget-targeted dual, FERMI-GN, input convention, batch size
Every driver accepts smoke=True for a minutes-long end-to-end check.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as DA
from . import models as MD
from . import runner as R
from . import selection as S
from . import metrics as M
from . import diagnostics as D
from . import frontier as FR

ROOT = Path(__file__).resolve().parents[1]          # rebuttal_experiments/
DATA_ROOT = ROOT.parent / "data"                    # Separation/data
CELEBA_NPZ = DATA_ROOT / "celeba_resnet18.npz"

EO_BUDGETS = (0.01, 0.02, 0.05)
CMI_BUDGETS = (0.0005, 0.001, 0.0025, 0.005, 0.01)


# ----------------------------------------------------------------------------
# dataset factory
# ----------------------------------------------------------------------------
def load_dataset(name: str, smoke: bool = False, **kw) -> DA.Dataset:
    if name == "Adult":
        ds = DA.load_adult(str(DATA_ROOT / "experiment_data_adult"))
    elif name == "COMPAS":
        ds = DA.load_compas(str(DATA_ROOT / "experiment_data_compass"), swap=kw.get("compas_swap", True))
    elif name == "Bank":
        ds = DA.load_bank(str(DATA_ROOT / "experiment_data_bank" / "bank"),
                          drop_sensitive_source=kw.get("bank_drop_marital", True))
    elif name == "CelebA":
        ds = DA.load_celeba(str(kw.get("celeba_npz", CELEBA_NPZ)))
    elif name == "ACS-Large":
        ds = DA.load_acs_large(str(DATA_ROOT / "2018" / "1-Year"),
                               max_n=kw.get("max_n", 30000 if smoke else None))
    elif name == "ACS-small":
        ds = DA.load_acs_small(str(DATA_ROOT / "2018" / "1-Year"))
    else:
        raise ValueError(name)
    if smoke:
        _shrink(ds, n_train=3000, n_test=1500)
    return ds


def _shrink(ds, n_train, n_test):
    for f in ds.folds:
        f.Xtr, f.ytr, f.ztr = f.Xtr[:n_train], f.ytr[:n_train], f.ztr[:n_train]
        f.Xte, f.yte, f.zte = f.Xte[:n_test], f.yte[:n_test], f.zte[:n_test]


def default_config(name: str, smoke: bool = False) -> MD.TrainConfig:
    big = name in ("CelebA", "ACS-Large")
    cfg = MD.TrainConfig(epochs=60, batch_size=256)
    if name == "CelebA":
        cfg.epochs, cfg.batch_size = 20, 1024
    if name == "ACS-Large":
        cfg.batch_size, cfg.epochs = 2048, 20      # ~225 steps per epoch on ~460k training rows
    if name == "ACS-small":
        # ~1,650 training rows: batch 2048 would be ONE step per epoch (60 steps in total, which
        # leaves the network at the class prior); 256 x 100 epochs gives ~650 steps
        cfg.batch_size, cfg.epochs = 256, 100
    if smoke:
        cfg.epochs = 2
        cfg.batch_size = min(cfg.batch_size, 512)
    return cfg


SMOKE_GRIDS = dict(alpha_grid=[0.0, 0.9], mu_grid=[0.0, 5.0], slack_grid=[0.05, 0.0],
                   mix_grid=[0.0, 1.0], eg_grid=[0.05], eg_base="logistic",
                   mu01_grid=[0.0, 0.9], lamf_grid=[0.0, 0.5], rho_grid=[0.0, 1.0])


# ----------------------------------------------------------------------------
# reporting shared by E1/E2/E5
# ----------------------------------------------------------------------------
def report(df: pd.DataFrame, out: Path, name: str, K: int):
    out = Path(out)
    tabs = {}
    # Utility targets: randomized policies are judged by expected accuracy and I(Yhat;Y); AUROC is
    # NOT used there, because shrinking a posterior toward a constant keeps the ranking (AUROC)
    # while making the randomized policy fair by construction.  AUROC is reported for decisions.
    R_T, D_T = ("acc", "mi"), ("acc", "auroc")
    def both(constraint, budgets):
        r = S.select_operating_points(df, constraint=constraint, budgets=budgets, targets=R_T, policies=("randomized",))
        d = S.select_operating_points(df, constraint=constraint, budgets=budgets, targets=D_T, policies=("deterministic",))
        return pd.concat([r, d], ignore_index=True)
    if K == 2:
        tabs["eo_budget"] = both("eo_gap_max", EO_BUDGETS)
        tabs["eo_budget_paperdef"] = both("eo_gap_avg", EO_BUDGETS)
        tabs["optimism_eo"] = S.optimism_gap(df, constraint="eo_gap_max", budgets=EO_BUDGETS, targets=("acc",))
    else:
        tabs["eo_tv_budget"] = both("eo_tv_max_c5", (0.05, 0.1, 0.2))
    tabs["cmi_budget"] = S.select_operating_points(df, constraint="cmi_calibrated", budgets=CMI_BUDGETS,
                                                   targets=R_T, policies=("randomized",))
    tabs["score_budget"] = S.select_operating_points(df, constraint="score_cmi_calibrated",
                                                     budgets=(0.005, 0.01, 0.02, 0.05), targets=R_T,
                                                     policies=("randomized",))
    tabs["optimism_cmi"] = S.optimism_gap(df, constraint="cmi_calibrated", budgets=CMI_BUDGETS,
                                          targets=("acc",), policies=("randomized",))
    tabs["runtime"] = S.runtime_table(df).reset_index()
    t = df[(df.split == "test") & (df.policy == "randomized")]
    keep = [c for c in ["cmi", "cmi_null_mean", "cmi_null_q95", "cmi_calibrated", "cmi_mm_bias",
                        "score_cmi_calibrated", "probe_ce_gain", "probe_auc"] if c in t]
    tabs["noise_floor_and_score_level"] = t.groupby(["method", "value"], dropna=False)[keep].mean().reset_index()
    tabs["degenerate_share"] = (df[df.split == "test"].groupby(["method", "policy"])[["degenerate", "uninformative", "excluded"]]
                                .mean().reset_index())
    for k, v in tabs.items():
        v.to_csv(out / f"{R.slug(name)}_{k}.csv", index=False)
    return tabs


# ----------------------------------------------------------------------------
# E1 / E2 main comparison
# ----------------------------------------------------------------------------
def run_main(name: str, out_dir, *, smoke=False, folds=None, methods=None, cfg=None, **kw):
    ds = load_dataset(name, smoke=smoke, **kw)
    cfg = cfg or default_config(name, smoke)
    grids = SMOKE_GRIDS if smoke else {}
    methods = methods or R.main_methods(**grids)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = R.run_experiment(ds, methods, out, cfg, folds=folds if folds is not None else ([0] if smoke else None),
                          n_perm_val=10 if smoke else 50, n_perm_test=20 if smoke else 200,
                          probe_max_n=1500 if smoke else 20000,
                          save_preds=kw.get("save_preds", name not in ("ACS-Large", "CelebA")))
    tabs = report(df, out, name, ds.K)
    return ds, df, tabs


def acs_cell_report(ds: DA.Dataset, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    y = np.concatenate([ds.folds[0].ytr, ds.folds[0].yte])
    z = np.concatenate([ds.folds[0].ztr, ds.folds[0].zte])
    tab = D.cell_table(y, z, ds.K, ds.G, ds.class_names, ds.group_names)
    tab.to_csv(out / f"{R.slug(ds.name)}_label_group_counts.csv")
    per_fold = pd.DataFrame([{"fold": k, **{f"test_{a}": b for a, b in D.cell_summary(f.yte, f.zte, ds.K, ds.G).items()},
                              **{f"train_{a}": b for a, b in D.cell_summary(f.ytr, f.ztr, ds.K, ds.G).items()}}
                             for k, f in enumerate(ds.folds)])
    per_fold.to_csv(out / f"{R.slug(ds.name)}_cells_per_fold.csv", index=False)
    return tab, per_fold


def run_batch_size_ablation(name, out_dir, *, smoke=False, batch_sizes=(512, 1024, 2048, 4096, 8192),
                            alphas=(0.0, 0.5, 0.8, 0.9, 0.95)):
    ds = load_dataset(name, smoke=smoke)
    base = default_config(name, smoke)
    rows = []
    for bs in (batch_sizes[:2] if smoke else batch_sizes):
        cfg = MD.TrainConfig(**{**base.to_dict(), "batch_size": bs})
        spec = R.MethodSpec(f"CMI-GN bs={bs}", "inproc", "alpha", list(alphas[:2] if smoke else alphas),
                            MD.train_cmi, {"variant": "gradnorm"})
        df = R.run_experiment(ds, [spec], Path(out_dir) / f"bs{bs}", cfg, folds=[0] if smoke else None,
                              n_perm_val=10, n_perm_test=20 if smoke else 100, score_probe=False)
        df["batch_size"] = bs
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------
# E3 theory checks
# ----------------------------------------------------------------------------
def run_exact_frontier(out_dir, *, smoke=False, m=6, n_train=20000, n_eval=5000, seed=0,
                       ci_values=(True, False)):
    """
    Exact separation-utility frontier vs trained models on a discrete problem (M1, M2).
    The reference frontier is the upper concave hull of ACHIEVABLE points -- all 2^(2m)
    deterministic maps, local optima of u - mu v over kernels, and the exact F(0) from vertex
    enumeration -- so it is a lower bound on the true frontier (exact at v = 0).  Hence
    "secant below the reference" proves the secant is not an upper bound, and reported gaps
    to the frontier are lower bounds on the true gaps.
    """
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    res = {}
    for ci in ci_values:
        p = FR.make_problem(m, ci=ci, seed=seed)
        v, u, xo = FR.deterministic_points(p)
        hx, hy = FR.upper_hull(v, u)                                   # Thm 2.2: deterministic hull
        kv, ku = FR.kernel_points(p, restarts=3 if smoke else 20,
                                  mus=np.r_[0, np.logspace(-2, 4, 8 if smoke else 40)])
        F0, q0 = FR.exact_v0_frontier(p)
        allv, allu = np.r_[kv, v, 0.0], np.r_[ku, u, F0]
        khx, khy = FR.upper_hull(allv, allu)                           # kernel (hidden-randomization) hull
        uX = float(u[xo].max())
        res[ci] = dict(p=p, v=v, u=u, xo=xo, hull=(hx, hy), kernel=(kv, ku), khull=(khx, khy),
                       u_star_X=uX, max_u_at_v0_det=float(u[v <= 1e-12].max()), F0_kernels=F0)
        X, y, z = FR.sample_problem(p, 2000 if smoke else n_train, seed=seed)
        cfg = MD.TrainConfig(epochs=3 if smoke else 60, batch_size=256, hidden=32, dropout=0.0, seed=seed)
        pts = []
        specs = [
            ("ERM (X)", MD.train_erm, None, [None], {"use_z": False}),
            ("ERM (X,Z)", MD.train_erm, None, [None], {"use_z": True}),
            ("CMI-GN (ours)", MD.train_cmi, "alpha", [0.0, 0.3, 0.6, 0.8, 0.9, 0.95, 0.98], {}),
            ("CMI-GN, MI utility", MD.train_cmi, "alpha", [0.3, 0.6, 0.8, 0.9, 0.95], {"variant": "miutil"}),
            ("CMI-dual (budget)", MD.train_cmi, "eps_target", [1e-4, 1e-3, 5e-3, 2e-2], {"variant": "dual"}),
            ("CMI-raw (fixed mu)", MD.train_cmi, "mu", [0.1, 1, 10, 100, 1000], {"variant": "raw"}),
            ("FERMI (reimpl.)", MD.train_fermi, "mu", [0.1, 1, 10, 100, 1000], {}),
            ("Adversarial", MD.train_adversarial, "mu", [0.1, 1, 5], {}),
        ]
        for name, fn, param, grid, kw in specs:
            for val in (grid[:2] if smoke else grid):
                kk = dict(kw)
                if param:
                    kk[param] = val
                pred, info = fn(X, y, z, 2, 2, cfg, **kk)
                for hard in (False, True):
                    vv, uu = FR.model_point(pred, p, hard=hard)
                    ev, eu = FR.plugin_point(pred, p, 1000 if smoke else n_eval, seed=seed + 7, hard=hard)
                    fr = float(FR.frontier_at(khx, khy, vv)[0])
                    pts.append({"ci": ci, "method": name, "param": param, "value": val,
                                "policy": "deterministic" if hard else "randomized",
                                "v": vv, "u": uu, "v_plugin": ev, "u_plugin": eu,
                                "frontier_u_at_v": fr, "gap_to_frontier_lower_bound": fr - uu,
                                "mu_final": info.get("mu_final", np.nan)})
        mdl = pd.DataFrame(pts)
        res[ci]["models"] = mdl
        mdl.to_csv(out / f"exact_frontier_models_ci{int(ci)}.csv", index=False)
        # secant diagnostic (Sec. 2.3): lines through two empirical points, extrapolated below v1
        srows = []
        for pol in ("randomized", "deterministic"):
            for coords in ("population", "plugin"):
                vc, uc = ("v", "u") if coords == "population" else ("v_plugin", "u_plugin")
                d = mdl[mdl.policy == pol]
                pairs = [("X-only & (X,Z)", d[d.method == "ERM (X)"].iloc[0], d[d.method == "ERM (X,Z)"].iloc[0])]
                cg = d[d.method == "CMI-GN (ours)"].sort_values(vc)
                pairs += [("CMI-GN neighbours", cg.iloc[i], cg.iloc[i + 1]) for i in range(len(cg) - 1)]
                for kind, a_, b_ in pairs:
                    v1, u1, v2, u2 = a_[vc], a_[uc], b_[vc], b_[uc]
                    if not (v2 > v1 > 1e-8):
                        continue
                    for vv in np.linspace(0, v1, 6)[:-1]:
                        sec = float(FR.secant_extrapolation(v1, u1, v2, u2, vv))
                        tru = float(FR.frontier_at(khx, khy, vv)[0])
                        srows.append({"policy": pol, "coords": coords, "pair": kind, "v1": v1, "u1": u1,
                                      "v2": v2, "u2": u2, "v": vv, "secant": sec, "frontier_lower_bound": tru,
                                      "secant_is_upper_bound": bool(sec >= tru - 1e-12)})
        res[ci]["secant"] = pd.DataFrame(srows)
        res[ci]["secant"].to_csv(out / f"secant_check_ci{int(ci)}.csv", index=False)
    summary = pd.DataFrame([{
        "X_indep_Z_given_Y": ci, "u_star_X": r["u_star_X"],
        "F0_deterministic_maps": r["max_u_at_v0_det"], "F0_all_kernels_exact": r["F0_kernels"],
        "max_u_any": float(r["u"].max()),
        "max_kernel_excess_over_det_hull": float(np.nanmax(np.r_[r["kernel"][1], r["F0_kernels"]] -
                                                           FR.frontier_at(*r["hull"], np.r_[r["kernel"][0], 0.0]))),
        "secant_upper_bound_share": float(r["secant"]["secant_is_upper_bound"].mean()) if len(r["secant"]) else np.nan,
        "n_secant_checks": int(len(r["secant"]))} for ci, r in res.items()])
    summary.to_csv(out / f"exact_frontier_summary_{'_'.join(str(int(c)) for c in ci_values)}.csv", index=False)
    return res, summary


def run_ci_probe(datasets, out_dir, *, smoke=False):
    """Lower-bound estimates of I(X; Z | Y) for each dataset (+ semi-synthetic Adult)."""
    rows = []
    for name in datasets:
        try:
            ds = load_dataset(name, smoke=smoke)
        except Exception as e:  # missing data (e.g., CelebA embeddings)
            rows.append({"dataset": name, "error": str(e)}); continue
        variants = [ds] + ([DA.resample_sensitive(ds, seed=0)] if name == "Adult" else [])
        for d in variants:
            f = d.folds[0]
            X = np.concatenate([f.Xtr, f.Xte]); y = np.concatenate([f.ytr, f.yte]); z = np.concatenate([f.ztr, f.zte])
            try:
                r = D.conditional_dependence_probe(X, y, z, d.K, d.G, max_n=3000 if smoke else 30000,
                                                   n_null=1 if smoke else 3)
            except Exception as e:
                r = {"error": f"{type(e).__name__}: {e}"}
            rows.append({"dataset": d.name, **r})
    df = pd.DataFrame(rows)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out_dir) / "ci_probe_I_XZ_given_Y.csv", index=False)
    return df


def run_semisynthetic_adult(out_dir, *, smoke=False, folds=None):
    ds = DA.resample_sensitive(load_dataset("Adult", smoke=smoke), seed=0)
    cfg = default_config("Adult", smoke)
    grid = [0.0, 0.9] if smoke else R.ALPHA_GRID
    methods = [R.MethodSpec("ERM (X)", "erm", kwargs={"use_z": False}),
               R.MethodSpec("ERM (X,Z)", "erm", kwargs={"use_z": True}),
               R.MethodSpec("CMI-GN (ours)", "inproc", "alpha", list(grid), MD.train_cmi, {"variant": "gradnorm"})]
    df = R.run_experiment(ds, methods, out_dir, cfg, folds=[0] if smoke else folds,
                          n_perm_val=10 if smoke else 50, n_perm_test=20 if smoke else 200, score_probe=False)
    return ds, df


# ----------------------------------------------------------------------------
# E4 estimator checks (numpy only)
# ----------------------------------------------------------------------------
def _sim_soft(n, K, G, KU, conc, rng, pz=None, py=None):
    py = np.ones(K) / K if py is None else py
    pz = np.ones(G) / G if pz is None else pz
    y = rng.choice(K, n, p=py); z = rng.choice(G, n, p=pz)
    base = rng.dirichlet(np.ones(KU) * 3, size=K)
    Gm = rng.gamma(base[y] * conc * KU + 1e-3)          # vectorized Dirichlet rows
    P = Gm / Gm.sum(1, keepdims=True)
    return P, y, z


def run_bias_check(out_dir, *, smoke=False, seed=0):
    """Soft-count bias formula vs Monte Carlo, and hard Miller-Madow, under separation."""
    rng = np.random.default_rng(seed)
    rows = []
    settings = [(3, 4, 5), (2, 2, 2)] if smoke else [(2, 2, 2), (3, 4, 5), (10, 8, 10), (20, 9, 20)]
    for K, G, KU in settings:
        for conc in (0.3, 3.0, 30.0):
            for n in ((500,) if smoke else (500, 2000, 10000)):
                reps = 20 if smoke else 200
                soft, hard, pred = [], [], []
                for _ in range(reps):
                    P, y, z = _sim_soft(n, K, G, KU, conc, rng)
                    soft.append(M.cmi_yhat_z_given_y(P, y, z, K, G))
                    pred.append(M.soft_cmi_bias_estimate(P, y, z, K, G))
                    U = (rng.random(n)[:, None] > np.cumsum(P, 1)).sum(1).clip(0, KU - 1)
                    hard.append(M.cmi_yhat_z_given_y(M.onehot(U, KU), y, z, K, G))
                C = M.cell_counts(y, z, K, G)
                rows.append({"K": K, "G": G, "K_U": KU, "concentration": conc, "n": n,
                             "cells_occupied": int((C > 0).sum()), "min_cell": int(C.min()),
                             "soft_mean": np.mean(soft), "soft_formula": np.mean(pred),
                             "hard_mean": np.mean(hard), "hard_MM": K * (KU - 1) * (G - 1) / (2 * n)})
    df = pd.DataFrame(rows)
    df["formula_rel_err"] = (df.soft_formula - df.soft_mean) / df.soft_mean
    df["soft_over_hard"] = df.soft_mean / df.hard_mean
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out_dir) / "soft_bias_formula_check.csv", index=False)
    return df


def concentration_bound(n, K, delta):
    return 4 * (np.log(K) + np.log(n) + 1) * np.sqrt(np.log(2 / delta) / (2 * n))


def run_concentration_check(out_dir, *, smoke=False, seed=0, delta=0.05):
    rng = np.random.default_rng(seed)
    rows = []
    for (K, G, KU) in ([(2, 2, 2)] if smoke else [(2, 2, 2), (20, 9, 20)]):
        for n in ((500,) if smoke else (200, 1000, 5000, 20000)):
            vals = []
            base = rng.dirichlet(np.ones(KU) * 3, size=K)
            for _ in range(30 if smoke else 300):
                y = rng.integers(0, K, n); z = rng.integers(0, G, n)
                Gm = rng.gamma(base[y] * 3 * KU); P = Gm / Gm.sum(1, keepdims=True)
                vals.append(M.cmi_yhat_z_given_y(P, y, z, K, G))
            vals = np.array(vals)
            dev = np.abs(vals - vals.mean())
            rows.append({"K": K, "G": G, "K_U": KU, "n": n, "empirical_dev_q95": float(np.quantile(dev, 1 - delta)),
                         "bound_delta": float(concentration_bound(n, K * G * KU, delta)), "mean": vals.mean()})
    df = pd.DataFrame(rows)
    df.to_csv(Path(out_dir) / "concentration_check.csv", index=False)
    return df


def noise_floor_summary(results: dict) -> pd.DataFrame:
    """For each dataset's test rows: noise floor and share of points indistinguishable from 0."""
    rows = []
    for name, df in results.items():
        t = df[(df.split == "test") & (df.policy == "randomized")]
        if "cmi_null_q95" not in t:
            continue
        rows.append({"dataset": name, "n_test_median": t["n"].median(),
                     "null_mean_median": t["cmi_null_mean"].median(),
                     "null_q95_median": t["cmi_null_q95"].median(),
                     "share_points_below_null_q95": float((t["cmi"] <= t["cmi_null_q95"]).mean()),
                     "hard_MM_term_at_fold_size": np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# E5 ablations
# ----------------------------------------------------------------------------
def run_ablations(name, out_dir, *, smoke=False, folds=None):
    ds = load_dataset(name, smoke=smoke)
    cfg = default_config(name, smoke)
    if smoke:
        meths = R.ablation_methods(alpha_grid=[0.0, 0.9], mu_grid=[0.0, 5.0], eps_grid=[1e-3, 1e-2])
    else:
        meths = R.ablation_methods()
    # input convention: Z-blind CMI-GN (posterior cannot read Z directly)
    zb = R.MethodSpec("CMI-GN, X-only input", "inproc", "alpha",
                      [0.0, 0.9] if smoke else list(R.ALPHA_GRID), _zblind(MD.train_cmi), {"variant": "gradnorm"})
    meths = meths + [zb, R.MethodSpec("ERM (X)", "erm", kwargs={"use_z": False})]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = R.run_experiment(ds, meths, out, cfg, folds=folds if folds is not None else ([0] if smoke else None),
                          n_perm_val=10 if smoke else 50, n_perm_test=20 if smoke else 200,
                          probe_max_n=1500 if smoke else 20000)
    att = S.budget_attainment(df)
    att.to_csv(out / f"{R.slug(name)}_budget_attainment.csv", index=False)
    mu = df[(df.split == "test") & (df.policy == "randomized") & df["method"].eq("CMI-GN (ours)")]
    if "info_mu_eff" in mu:
        mu.groupby("value")["info_mu_eff"].agg(["mean", "std"]).reset_index().to_csv(
            out / f"{R.slug(name)}_mu_eff.csv", index=False)
    tabs = report(df, out, name + "_ablation", ds.K)
    return ds, df, att, tabs


def _zblind(fn):
    def wrapped(X, y, z, K, G, cfg, **kw):
        c = MD.TrainConfig(**{**cfg.to_dict(), "use_sensitive_input": False})
        return fn(X, y, z, K, G, c, **kw)
    wrapped.__name__ = fn.__name__ + "_zblind"
    return wrapped


def noise_floor_vs_n(ds: DA.Dataset, sizes=(250, 500, 1000, 2000, 5000, 20000, 100000), *,
                     cfg: MD.TrainConfig | None = None, n_perm: int = 100, seed: int = 0, smoke=False):
    """
    Sample-complexity side of the scalability claim: train ERM (X,Z) on fold 0, then compute
    the permutation noise floor of soft-count CMI on test subsets of increasing size, next to
    the hard-count Miller-Madow term K_Y (K_U - 1)(K_Z - 1) / 2n and the soft formula.
    """
    cfg = cfg or default_config(ds.name, smoke)
    f = ds.folds[0]
    pred, _ = MD.train_erm(f.Xtr, f.ytr, f.ztr, ds.K, ds.G, cfg, use_z=True)
    P = pred.predict_proba(f.Xte, f.zte)
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        if n > len(f.yte):
            continue
        idx = rng.choice(len(f.yte), size=n, replace=False)
        nl = M.cmi_permutation_null(P[idx], f.yte[idx], f.zte[idx], ds.K, ds.G, n_perm=n_perm, seed=seed)
        C = M.cell_counts(f.yte[idx], f.zte[idx], ds.K, ds.G)
        rows.append({"dataset": ds.name, "n_test": n, "cells_occupied": int((C > 0).sum()),
                     "cells_total": ds.K * ds.G, "soft_null_mean": nl["null_mean"], "soft_null_q95": nl["null_q95"],
                     "soft_formula": M.soft_cmi_bias_estimate(P[idx], f.yte[idx], f.zte[idx], ds.K, ds.G),
                     "hard_MM_term": ds.K * (ds.K - 1) * (ds.G - 1) / (2 * n),
                     "observed_cmi": nl["obs"]})
    return pd.DataFrame(rows)



def tuning_table(out_dir, dataset: str, latex_path=None) -> pd.DataFrame:
    """Appendix D table: shared training settings and each method's swept parameter and grid."""
    conf = json.load(open(Path(out_dir) / f"config_{R.slug(dataset)}.json"))
    tc = conf["train_config"]
    shared = (f"MLP {tc['hidden']}-{tc['hidden']}, dropout {tc['dropout']}, Adam lr {tc['lr']}, "
              f"weight decay {tc['weight_decay']}, {tc['epochs']} epochs, batch {tc['batch_size']}, "
              f"seed {tc['seed']}; validation fraction {conf['val_frac']}")
    rows = []
    for m in conf["methods"]:
        grid = m["grid"] if m["grid"] != [None] else []
        extra = {"Adversarial": f"k_D={tc['kD']}, disc. lr {tc['lr_adv']}, disc. width {tc['disc_hidden']}",
                 "Y-cond. adversary (FR-Train-style)": f"k_D={tc['kD']}, disc. width {tc['disc_hidden']}",
                 "Fair Dummies-style": f"k_D={tc['kD']}, disc. width {tc['disc_hidden']}",
                 "FairDRO": f"eta={tc['dro_eta']}",
                 "Cond. InfoNCE (InfoFair-style)": f"tau={tc['nce_tau']}",
                 "FERMI (reimpl.)": f"W step {tc['fermi_lr_w']}, {tc['fermi_kw']} ascent step(s)"}.get(m["name"], "")
        rows.append({"method": m["name"], "parameter": m["param"] or "-", "n_values": len(grid),
                     "grid": ", ".join(f"{g:g}" for g in grid) if grid else "-",
                     "method-specific": extra, "note": m["note"]})
    df = pd.DataFrame(rows)
    if latex_path:
        with open(latex_path, "w") as fh:
            fh.write("% shared: " + shared + "\n")
            fh.write(df.to_latex(index=False, escape=True))
    df.attrs["shared"] = shared
    return df


# ----------------------------------------------------------------------------
# E7 baseline fidelity: paper code vs official code vs paper-based reimplementations
# ----------------------------------------------------------------------------
MU01_GRID = [0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.999, 0.9999, 0.99999]   # official (1-mu)CE + mu*penalty
LAMF_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.89]           # FR-Train lambda_f (lambda_r = 0.1)
RHO_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]          # FairDRO chi^2 radius
PAPER_ALPHA = [float(a) for a in np.round(np.linspace(0.0, 1.0, 11), 2)]                     # the paper's grid
MATCHED = {"lr": 1e-3, "batch_size": 256}


def fidelity_methods(smoke: bool = False):
    from . import official as OF, faithful as FT, papercode as PC
    sg = (lambda g: [g[0], g[len(g) // 2]]) if smoke else (lambda g: list(g))
    S = R.MethodSpec
    fam = []  # (family, spec)
    add = lambda f, s: fam.append((f, s))
    add("ERM", S("ERM (X)", "erm", kwargs={"use_z": False}))
    add("ERM", S("ERM (X,Z)", "erm", kwargs={"use_z": True}))
    add("CMI", S("CMI-GN [paper code]", "inproc", "alpha", sg(PAPER_ALPHA), PC.paper_cmi, binary_only=True))
    add("CMI", S("CMI-GN [rebuttal code]", "inproc", "alpha", sg(R.ALPHA_GRID), MD.train_cmi, {"variant": "gradnorm"}))
    add("Adversarial", S("Adversarial [paper code: D(h)->Z, no Y]", "inproc", "mu", sg(R.MU_GRID), PC.paper_adversarial, binary_only=True))
    add("Adversarial", S("Adv. debiasing EO [official code, author defaults]", "inproc", "mu", sg(MU01_GRID),
                         OF.train_adv_debiasing_official, {}, binary_only=True))
    add("Adversarial", S("Adv. debiasing EO [official code, matched budget]", "inproc", "mu", sg(MU01_GRID),
                         OF.train_adv_debiasing_official, {**MATCHED, "steps": 60, "epochs": 100}, binary_only=True))
    add("Adversarial", S("Zhang et al. projection [paper-based]", "inproc", "alpha", sg(R.MU_GRID), FT.train_zhang_projection))
    add("FR-Train", S("FR-Train-style [paper code: D_F(p,Y)]", "inproc", "mu", sg(R.MU_GRID), PC.paper_frtrain, binary_only=True))
    add("FR-Train", S("FR-Train [paper-based: D_F + D_R]", "inproc", "lam_f", sg(LAMF_GRID), FT.train_frtrain_full))
    add("FairDRO", S("FairDRO-style [paper code: softmax weights]", "inproc", "alpha", sg(PAPER_ALPHA), PC.paper_fairdro, binary_only=True))
    add("FairDRO", S("FairDRO [paper-based: classwise chi2]", "inproc", "rho", sg(RHO_GRID), FT.train_fairdro_chi2))
    add("InfoFair", S("InfoFair-style [paper code: InfoNCE]", "inproc", "alpha", sg(PAPER_ALPHA), PC.paper_infofair, binary_only=True))
    add("InfoFair", S("InfoFair [paper-based: variational, SP target]", "inproc", "beta", sg(R.MU_GRID),
                      FT.train_infofair_variational, {"conditional": False}))
    add("InfoFair", S("InfoFair [paper-based: variational, EO adaptation]", "inproc", "beta", sg(R.MU_GRID),
                      FT.train_infofair_variational, {"conditional": True}))
    add("Fair Dummies", S("Fair Dummies-style [paper code]", "inproc", "mu", sg(R.MU_GRID), PC.paper_fairdummy, binary_only=True))
    add("Fair Dummies", S("Fair Dummies [official code, author defaults]", "inproc", "mu", sg(MU01_GRID),
                          OF.train_fair_dummies_official, {}, binary_only=True))
    add("Fair Dummies", S("Fair Dummies [official code, matched budget]", "inproc", "mu", sg(MU01_GRID),
                          OF.train_fair_dummies_official, {**MATCHED, "pretrain": 60, "epochs": 100}, binary_only=True))
    add("HGR", S("HGR [official code, author defaults]", "inproc", "mu", sg(MU01_GRID), OF.train_hgr_official, {}, binary_only=True))
    add("ThresholdOptimizer", S("ThresholdOptimizer [paper code, never run]", "post", None, [None], PC.paper_threshold, binary_only=True))
    add("ThresholdOptimizer", S("ThresholdOptimizer (mix with ERM)", "post", "t", sg(R.MIX_GRID), None, {}, binary_only=True))
    add("ExpGrad", S("ExpGrad", "post", "difference_bound", sg(R.EG_GRID), None, {"base": "logistic" if smoke else "mlp"}, binary_only=True))
    add("Uniform", S("Uniform", "const"))
    return fam


def fidelity_summary(df: pd.DataFrame, families, budgets=(0.0005, 0.001, 0.0025)) -> pd.DataFrame:
    """Per method: best fold-mean test MI under calibrated-CMI budgets (randomized), and the
    validation-selected decision accuracy / AUROC at EO <= 0.05 (deterministic)."""
    fam_of = {s.name: f for f, s in families}
    t = df[(df.split == "test") & (df.policy == "randomized")]
    g = t.groupby(["method", "value"], dropna=False)[["mi", "acc", "cmi_calibrated", "excluded", "probe_ce_gain"]].mean().reset_index()
    rows = []
    for m, gm in g.groupby("method"):
        gm = gm[gm["excluded"] < 0.5]
        row = {"family": fam_of.get(m, "?"), "method": m}
        for b in budgets:
            c = gm[gm["cmi_calibrated"] <= b]
            row[f"rand_MI@cmi<={b}"] = c["mi"].max() if len(c) else np.nan
            row[f"rand_acc@cmi<={b}"] = c["acc"].max() if len(c) else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    if df["eo_gap_max"].notna().any():
        sel = S.select_operating_points(df, constraint="eo_gap_max", budgets=(0.05,), targets=("acc", "auroc"),
                                        policies=("deterministic",))
        for tgt in ("acc", "auroc"):
            s = sel[sel.target == tgt].set_index("method")
            out[f"det_{tgt}@EO<=0.05 (val-selected)"] = out["method"].map(s["test_target_mean"])
            if tgt == "acc":
                out["det_share_folds_meeting_EO"] = out["method"].map(s["share_folds_test_meets_budget"])
    order = {f: i for i, f in enumerate(dict.fromkeys(f for f, _ in families))}
    return out.sort_values(["family", "method"], key=lambda c: c.map(order) if c.name == "family" else c)


def run_fidelity(name: str, out_dir, *, smoke=False, folds=None):
    ds = load_dataset(name, smoke=smoke)
    cfg = default_config(name, smoke)
    fam = fidelity_methods(smoke)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = R.run_experiment(ds, [s for _, s in fam], out, cfg, folds=folds if folds is not None else ([0] if smoke else None),
                          n_perm_val=10 if smoke else 50, n_perm_test=20 if smoke else 200,
                          probe_max_n=1500 if smoke else 20000)
    tabs = report(df, out, name + "_fidelity", ds.K)
    summ = fidelity_summary(df, fam)
    summ.to_csv(out / f"{R.slug(name)}_fidelity_summary.csv", index=False)
    return ds, df, tabs, summ


def check_fermi_against_official(n: int = 64, seed: int = 0) -> pd.DataFrame:
    """
    Numerical check that sepfair's ERMI min-max penalty equals the official FERMI package's
    (pip FERMI-ODDS, binary logistic, demographic parity) for the same predictions and W.
    The official regularizer SUMS over the batch; sepfair AVERAGES (so official = n * ours).
    """
    import torch
    from FERMI.FERMIBinary import FERMI
    rng = np.random.default_rng(seed)
    d = 5
    X = rng.normal(size=(n, d)); S = np.eye(2)[rng.integers(0, 2, n)]; Y = rng.integers(0, 2, (n, 1)).astype(float)
    f = FERMI(X, X, Y, Y, S, S, batch_size=n, epochs=1, lam=1.0)
    with torch.no_grad():
        f.theta.copy_(torch.tensor(rng.normal(size=(d, 1))))
        f.W.copy_(torch.tensor(rng.normal(size=(2, 2))))
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        off = float(f.fairness_regularizer(torch.tensor(X).double(), torch.tensor(S).double()))
    # same quantity with sepfair's formula: one "class" (DP), W_y = official W (k x m), P_z from the batch
    p1 = 1 / (1 + np.exp(-(X @ f.theta.detach().numpy().ravel())))
    P = np.c_[1 - p1, p1]
    W = f.W.detach().numpy()                                      # (k=G, m=K)
    Pu = P.mean(0)                                                # E[p]
    Puz = (P[:, :, None] * S[:, None, :]).mean(0)                 # E[p (x) s]  (K x G)
    Ps = S.sum(0) / n
    Dz = 1 / np.sqrt(Ps)
    quad = (W ** 2 * Pu[None, :]).sum()
    lin = (W * (Puz.T * Dz[:, None])).sum()
    ours = -quad + 2 * lin - 1
    return pd.DataFrame([{"official_sum": off, "official_mean": off / n, "sepfair_mean": ours,
                          "abs_diff_mean": abs(off / n - ours)}])
