"""
Revised ACS pipeline (paper "ACS" = ACS-small, and ACS-large): the ORIGINAL
run_pareto_frontiers_acs_occ (same loaders, alpha grid of 21 values, seeds fold_seed + offset +
int(1000 alpha), epochs 60, batch 2048, lr 1e-3, shared alpha = 0 anchor from ERM ([Z|X]),
Uniform random baseline, soft metrics for the randomized policy and hard argmax metrics for the
deterministic policy), with corrections and additions as switches:
  C1  stratified 80/20 train/validation split of each training fold (as in the binary pipeline);
      models train on the 80%, all metrics are also computed on the validation 20%
  C5  permutation-calibrated CMI columns          A9  score-level diagnostics
  A6  FERMI (multiclass, multigroup) and FairProjection-KL
  A8  CMI with X-only input                        A12 cells per fold/split, noise floor vs n
With corrections=() and additions=() the test rows equal the original runner.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from . import config as C
from . import evaluate as E
from . import methods_added as MA
from .binary import _slug, _lamtag, _cfg_tag, collect, _write_run_info, _atomic_csv

warnings.filterwarnings("ignore")

SWEPT = ["CMI", "Adversarial", "FR-Train", "FairDRO", "InfoFair"]


def load_acs(which: str, *, smoke: bool = False, large_definition: str = "notebook"):
    """Same loader calls as paperrepro.pipelines.reproduce_acs (the paper's settings)."""
    if which == "ACS":
        from .._orig_acs_loader_small import build_acs_occ_folds
        return build_acs_occ_folds(states=("CA", "NY", "TX"), year="2018", sensitive_col="RAC1P",
                                   max_n=120_000, top_k_occ=20, n_folds=5, seed=42)
    if which == "ACS-large":
        from .._orig_acs_loader_large import build_acs_occ_folds
        states = ("NY", "GA", "MI") if smoke else ("CA", "NY", "TX", "FL", "IL", "PA", "OH", "GA", "NC", "MI")
        if large_definition not in ("paper", "notebook"):
            raise ValueError(f"Unknown ACS-large definition: {large_definition}")
        # The user selected the manuscript's top-20 OCCP//100 task with all nine races.
        # Keep the extracted notebook loader and its historical definition available.
        return build_acs_occ_folds(states=states, year="2018", sensitive_col="RAC1P", top_k_occ=20,
                                   occ_group_divisor=100 if large_definition == "paper" else 1000,
                                   min_y_count=50, min_z_count=1 if large_definition == "paper" else 50, collapse_rare_z=False,
                                   require_complete_yz=False, max_n=None, n_folds=5, seed=42)
    raise ValueError(which)


def _smoke_subsample(lists, n_tr=1500, n_te=800):
    rng = np.random.default_rng(0)
    out = [[] for _ in range(6)]
    for k in range(len(lists[0])):
        itr = rng.permutation(len(lists[1][k]))[:n_tr]
        ite = rng.permutation(len(lists[4][k]))[:n_te]
        for j, idx in ((0, itr), (1, itr), (2, itr), (3, ite), (4, ite), (5, ite)):
            out[j].append(np.asarray(lists[j][k])[idx])
    return tuple(out)


def cell_report(lists, K, G, splits_by_fold) -> pd.DataFrame:
    """A12: label-group cell counts for every fold and split."""
    from sepfair.diagnostics import cell_summary
    rows = []
    for fold, d in splits_by_fold.items():
        for split, (y, z) in d.items():
            rows.append({"fold": fold, "split": split, **cell_summary(np.asarray(y).ravel(), np.asarray(z).ravel(), K, G)})
    return pd.DataFrame(rows)


def noise_floor_rows(pmf, y, z, K, G, sizes, n_perm, seed=0, label="ERM-Deep ([Z|X])"):
    """A12: permutation noise floor of the plug-in CMI on test subsets of size n, next to the hard-count
    Miller-Madow term K_Y (K_U - 1)(K_Z - 1) / 2n quoted by the reviewers and the soft-count term."""
    rng = np.random.default_rng(seed)
    out = []
    for n in sizes:
        if n > len(y):
            continue
        idx = rng.choice(len(y), size=n, replace=False)
        m, q = E.perm_null(pmf[idx], y[idx], z[idx], K, G, n_perm, seed)
        Cc = np.zeros((K, G)); np.add.at(Cc, (y[idx], z[idx]), 1)
        out.append({"n": n, "predictor": label, "null_mean": m, "null_q95": q,
                    "obs_cmi": E.fast_cmi(pmf[idx], y[idx], z[idx], K, G),
                    "soft_mm_bias": E.soft_mm_bias(pmf[idx], y[idx], z[idx], K, G),
                    "hard_mm_formula": K * (K - 1) * (G - 1) / (2.0 * n),
                    "cells_occupied": int((Cc > 0).sum()), "cells_possible": K * G})
    return out


def run_acs(which: str, out_dir=None, *, folds=None, corrections=C.ALL_CORRECTIONS, additions=C.ALL_ADDITIONS,
            smoke=False, n_perm=None, probe_max_n=None, epochs=60, batch_size=2048, lr=1e-3, seed=C.SEED,
            time_budget_sec=None, verbose=True, blocks=None, score_probe=True,
            save_checkpoints=False, large_definition="paper") -> pd.DataFrame:
    from .. import _orig_acs as A
    out = Path(out_dir) if out_dir is not None else C.out_dir(which, smoke)
    out.mkdir(parents=True, exist_ok=True)
    *lists, meta = load_acs(which, smoke=smoke, large_definition=large_definition)
    lists = tuple([np.asarray(a) for a in L] for L in lists)
    if smoke:
        lists = _smoke_subsample(lists)
        epochs = 2
    K, G = int(meta["n_classes"]), int(meta["n_groups"])
    A.N_CLASSES, A.N_GROUPS = K, G                                   # notebook globals
    F = len(lists[0])
    folds = ([0] if smoke else list(range(F))) if folds is None else list(folds)
    n_perm = (10 if smoke else C.N_PERM) if n_perm is None else n_perm
    probe_max_n = (600 if smoke else 20000) if probe_max_n is None else probe_max_n
    _write_run_info(out, which, corrections, additions, smoke, A.device,
                    settings={"requested_folds": folds, "n_perm": n_perm,
                              "epochs": epochs, "batch_size": batch_size, "lr": lr,
                              "score_probe_requested": score_probe,
                              "dataset_definition": large_definition if which == "ACS-large" else "original_small",
                              "save_checkpoints": save_checkpoints})
    tag = _cfg_tag(corrections, additions)
    LAM = np.asarray(C.LAMDAS_ACS, dtype=float)
    if smoke:
        LAM = LAM[[0, 10, 20]]
    t_start, done_all = time.time(), True
    cells = {}
    nf_rows = []
    for fold in folds:
        Xtr0, Ytr0, Ztr0 = lists[0][fold], lists[1][fold].ravel(), lists[2][fold].ravel()
        Xte, Yte, Zte = lists[3][fold], lists[4][fold].ravel(), lists[5][fold].ravel()
        if "C1" in corrections:
            tr, va = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(Xtr0, Ytr0))
            Xtr, Ytr, Ztr, Xva, Yva, Zva = Xtr0[tr], Ytr0[tr], Ztr0[tr], Xtr0[va], Ytr0[va], Ztr0[va]
        else:
            Xtr, Ytr, Ztr, Xva, Yva, Zva = Xtr0, Ytr0, Ztr0, None, None, None
        ctx = E.FoldCtx(which, fold, K, G, Xtr, Ytr, Ztr, Xte, Yte, Zte, Xva, Yva, Zva,
                        tuple(corrections), tuple(additions), n_perm=n_perm, probe_max_n=probe_max_n,
                        probe=score_probe)
        cells[fold] = {"train": (Ytr, Ztr), "test": (Yte, Zte), **({"val": (Yva, Zva)} if Xva is not None else {})}
        fold_seed = seed + 1000 * fold
        cache = out / "runs" / tag / f"fold{fold}"
        cache.mkdir(parents=True, exist_ok=True)
        if corrections:
            ctx.extra["predictions_dir"] = cache / "predictions"
        kw = dict(epochs=epochs, lr=lr, batch_size=batch_size)

        def pmfs(model, use_z=True):
            te = model.predict_proba(Xte, Z0=Zte) if use_z else model.predict_proba(Xte)
            va = None if Xva is None else (model.predict_proba(Xva, Z0=Zva) if use_z else model.predict_proba(Xva))
            return te, va

        erm_memory = {}
        def erm(use_z):
            if use_z in erm_memory:
                return erm_memory[use_z]
            f = cache / f"_erm_{'zx' if use_z else 'x'}_pmf.npz"
            if f.exists() and not ctx.extra.get("force_fit"):
                d = np.load(f)
                erm_memory[use_z] = d["te"], (d["va"] if "va" in d.files else None), float(d["rt"])
                return erm_memory[use_z]
            t0 = time.time()
            m = A.train_base_erm(Xtr, Ytr, z=Ztr if use_z else None, use_sensitive=use_z,
                                 seed=fold_seed + (1 if use_z else 0), normalize_ce=True, **kw)
            rt = time.time() - t0
            te, va = pmfs(m, use_z)
            np.savez(f, te=te, rt=rt, **({"va": va} if va is not None else {}))
            erm_memory[use_z] = te, va, rt
            return erm_memory[use_z]

        jobs = []

        def job(block, method, lam, fn):
            if blocks is None or block in blocks:
                jobs.append((block, method, lam, fn))

        job("erm", "ERM-Deep (X)", None, lambda: E.acs_rows(A, ctx, "ERM-Deep (X)", np.nan, np.nan, *erm(False)[:2],
                                                            runtime=erm(False)[2], block="erm", anchor_note="single_baseline"))
        job("erm", "ERM-Deep ([Z|X])", None, lambda: E.acs_rows(A, ctx, "ERM-Deep ([Z|X])", np.nan, np.nan, *erm(True)[:2],
                                                                runtime=erm(True)[2], block="erm", anchor_note="single_baseline"))

        def uni():
            u_te = np.ones((len(Yte), K)) / K
            u_va = None if Xva is None else np.ones((len(Yva), K)) / K
            return E.acs_rows(A, ctx, "Uniform random", np.nan, np.nan, u_te, u_va, runtime=0.0, block="erm",
                              anchor_note="trivial_fair_baseline")
        job("erm", "Uniform random", None, uni)
        for mth in SWEPT:
            job("anchor", mth, 0.0, lambda mth=mth: E.acs_rows(A, ctx, mth, 0.0, 0.0, *erm(True)[:2], runtime=0.0,
                                                               block="anchor", anchor_note="shared_alpha0_from_ERM_ZX"))

        def trained(method, block, lam, lam_train, build, use_z=True, anchor="trained"):
            def f():
                t0 = time.time()
                m = build()
                rt = time.time() - t0
                return E.acs_rows(A, ctx, method, lam, lam_train, *pmfs(m, use_z), runtime=rt, block=block,
                                  anchor_note=anchor)
            job(block, method, lam, f)

        for lam in LAM:
            alpha = float(lam)
            if alpha <= 0.0:
                continue
            lam_eff = np.inf if alpha >= 1.0 - 1e-8 else alpha / max(1.0 - alpha, 1e-8)
            trained("CMI", "cmi", alpha, alpha, lambda a=alpha: A.train_cmi_gradnorm(
                Xtr, Ytr, Ztr, lam=a, use_sensitive=True, seed=fold_seed + 10 + int(1000 * a), **kw))
            trained("Adversarial", "adv_fr", alpha, lam_eff, lambda a=alpha, l=lam_eff: A.train_adversarial_alt(
                Xtr, Ytr, Ztr, lam=l, epochs=epochs, batch_size=batch_size, lr_pred=lr, lr_adv=lr, kD=3,
                seed=fold_seed + 20 + int(1000 * a), use_sensitive_input=True))
            trained("FR-Train", "adv_fr", alpha, lam_eff, lambda a=alpha, l=lam_eff: A.train_fr(
                Xtr, Ytr, Ztr, lam=l, epochs=epochs, batch_size=batch_size, lr_pred=lr, lr_adv=lr, kD=3,
                seed=fold_seed + 30 + int(1000 * a), use_sensitive_input=True))
            trained("FairDRO", "fairdro", alpha, alpha, lambda a=alpha: A.train_fairdro(
                Xtr, Ytr, Ztr, lam=a, epochs=epochs, batch_size=batch_size, lr=lr,
                seed=fold_seed + 40 + int(1000 * a), use_sensitive_input=True))
            trained("InfoFair", "infofair", alpha, alpha, lambda a=alpha: A.train_infofair(
                Xtr, Ytr, Ztr, lam=a, use_sensitive=True, epochs=epochs, lr=lr, batch_size=batch_size,
                seed=fold_seed + 50 + int(1000 * a)))
            if "A8" in additions:
                trained("CMI (X)", "cmi_x", alpha, alpha, lambda a=alpha: A.train_cmi_gradnorm(
                    Xtr, Ytr, Ztr, lam=a, use_sensitive=False, seed=fold_seed + 60 + int(1000 * a), **kw), use_z=False)
        if "A8" in additions:
            job("anchor", "CMI (X)", 0.0, lambda: E.acs_rows(A, ctx, "CMI (X)", 0.0, 0.0, *erm(False)[:2], runtime=0.0,
                                                             block="anchor", anchor_note="shared_alpha0_from_ERM_X"))
        if "A6" in additions:
            fgrid = C.FERMI_GRID if not smoke else C.FERMI_GRID[[0, 6, 11]]
            for i, v in enumerate(fgrid):
                v = float(v)
                # FERMI uses raw CE: lambda=0 is NOT the normalized-CE shared anchor.
                trained("FERMI", "fermi", v, v, lambda v=v, i=i: MA.train_fermi_orig(
                    A, Xtr, Ytr, Ztr, lam=v, K=K, G=G, append=A._append_sensitive, epochs=epochs, lr=lr,
                    batch_size=batch_size, seed=fold_seed + 70 + i))
            # FairProjection: base ERM (X,Z) on 75% of the training part, projection fitted on the other 25%
            # (the same convention as the paper's Threshold Optimizer), selected on validation
            slacks = C.FAIRPROJ_SLACK if not smoke else [C.FAIRPROJ_SLACK[0], C.FAIRPROJ_SLACK[5]]

            def fp_base():
                f = cache / "_fairproj_base.npz"
                bt, bf = next(StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(Xtr, Ytr))
                m = A.train_base_erm(Xtr[bt], Ytr[bt], z=Ztr[bt], use_sensitive=True, seed=fold_seed + 80,
                                     normalize_ce=True, **kw)
                return m, bf
            state = {}
            for s in slacks:
                def f(s=s):
                    if "base" not in state:
                        state["base"] = fp_base()
                    m, bf = state["base"]
                    t0 = time.time()
                    pol, info = MA.fit_fairprojection(m, Xtr[bf], Ytr[bf], Ztr[bf], K, G, s, seed=fold,
                                                      use_sensitive=True)
                    te = pol.policy_pmf(Xte, Zte)
                    va = None if Xva is None else pol.policy_pmf(Xva, Zva)
                    rows = E.acs_rows(A, ctx, "FairProjection", float(s), float(s), te, va, runtime=time.time() - t0,
                                      block="fairproj", anchor_note="post-processing",
                                      note=f"iters={info.get('iters')};temperature={info.get('temperature')};"
                                           "regularized ratio-EO KL projection")
                    for row in rows:
                        row.update({"projection_" + k: v for k, v in info.items()
                                    if np.isscalar(v) or isinstance(v, str)})
                    return rows
                job("fairproj", "FairProjection", float(s), f)

        for block, method, lam, fn in jobs:
            f = cache / f"{block}__{_slug(method)}__{_lamtag(lam)}.csv"
            checkpoint_dir = cache / "checkpoints" / f.stem if save_checkpoints else None
            if f.exists() and (checkpoint_dir is None or (checkpoint_dir / "manifest.json").exists()):
                continue
            if time_budget_sec is not None and time.time() - t_start > time_budget_sec:
                done_all = False
                break
            t0 = time.time()
            try:
                from .checkpoints import capture_models
                ctx.extra["force_fit"] = save_checkpoints
                identity = {"dataset": which, "fold": fold, "method": method, "lambda": lam,
                            "K": K, "G": G, "block": block}
                if block == "anchor":
                    base_method = "ERM-Deep (X)" if method == "CMI (X)" else "ERM-Deep ([Z|X])"
                    identity["alias_checkpoint"] = f"../erm__{_slug(base_method)}__none/manifest.json"
                elif method == "Uniform random":
                    identity["constant_probabilities"] = [1.0 / K] * K
                with capture_models(checkpoint_dir, identity, A, MA):
                    rows = fn()
                if checkpoint_dir is not None:
                    for row in rows:
                        row["checkpoint_manifest"] = str(checkpoint_dir / "manifest.json")
                _atomic_csv(pd.DataFrame(rows), f, index=False)
                if verbose:
                    print(f"[{which} f{fold}] {method} lam={_lamtag(lam)}: ok ({time.time() - t0:.1f}s)", flush=True)
            except Exception as e:
                done_all = False
                print(f"[{which} f{fold}] {method} lam={_lamtag(lam)}: FAILED {type(e).__name__}: {e}", flush=True)
        if "A12" in additions and (cache / "_erm_zx_pmf.npz").exists():
            te = np.load(cache / "_erm_zx_pmf.npz")["te"]
            sizes = [n for n in C.NOISE_FLOOR_SIZES if n <= len(Yte)] + ([len(Yte)] if len(Yte) not in C.NOISE_FLOOR_SIZES else [])
            for r in noise_floor_rows(te, Yte.astype(int), Zte.astype(int), K, G, sizes, n_perm, seed=fold):
                nf_rows.append({"dataset": which, "fold": fold, **r})
        if "A12" in additions:
            _atomic_csv(cell_report(lists, K, G, {fold: cells[fold]}).assign(dataset=which, K=K, G=G),
                        out / f"cells_fold{fold}_summary.csv", index=False)
            current_noise = [r for r in nf_rows if r["fold"] == fold]
            if current_noise:
                _atomic_csv(pd.DataFrame(current_noise), out / f"noise_floor_fold{fold}.csv", index=False)
    if "A12" in additions:
        _atomic_csv(pd.concat([pd.read_csv(p) for p in sorted(out.glob("cells_fold*_summary.csv"))], ignore_index=True),
                    out / "cells.csv", index=False)
        fold0 = 0 if 0 in cells else folds[0]
        Cc = np.zeros((K, G), dtype=int)
        np.add.at(Cc, (np.asarray(cells[fold0]["test"][0]).astype(int), np.asarray(cells[fold0]["test"][1]).astype(int)), 1)
        pd.DataFrame(Cc, columns=[f"z{g}" for g in range(G)]).rename_axis("y").to_csv(out / f"cells_fold{fold0}_test_table.csv")
        noise_files = sorted(out.glob("noise_floor_fold*.csv"))
        if noise_files:
            _atomic_csv(pd.concat([pd.read_csv(p) for p in noise_files], ignore_index=True), out / "noise_floor.csv", index=False)
        keep = {k: v for k, v in meta.items() if np.isscalar(v) or (hasattr(v, "__len__") and len(v) <= 40)}
        pd.DataFrame([{"dataset": which, "n_train_fold0": len(lists[1][0]), "n_test_fold0": len(lists[4][0]),
                       **{k: (v if np.isscalar(v) else str(list(v))) for k, v in keep.items()}}]).to_csv(
            out / "data_meta.csv", index=False)
    df = collect(out, corrections, additions)
    if len(df):
        _atomic_csv(df, out / ("results.csv" if tag.startswith("revised") else f"results_{tag}.csv"), index=False)
    if verbose:
        print(f"{which}: {len(df)} rows -> {out} ({'complete' if done_all else 'INCOMPLETE, re-run to resume'})")
    return df
