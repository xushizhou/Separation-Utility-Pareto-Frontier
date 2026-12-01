"""
FERMI and FairProjection rebuilt to follow the authors' released code (paperrepro/revised/faithful_baselines.py).

    method      rows written as        what is run
    fermi       FERMI                  retrained on every (dataset, fold, lambda in FERMI_GRID); released recipe
    fairproj    FairProjection         post-processing refit from the saved core base networks (no retraining),
                                       as the released run-mp.py: meo constraints, coreMP.admm_tf solver (rho 2,
                                       500 iterations), projection fitted on the base model's training split,
                                       tolerances = union of the released grids

Same folds, inner splits, seeds, epochs, batch sizes and evaluator as the earlier runs. Outputs go to a new root,
results/rr9t_faithful/<dataset>/fold<k>/{fermi__<lambda>.csv, fairproj_meo__<tolerance>.csv} (+ predictions/), combined in
results/rr9t_faithful/faithful.csv. Finished jobs are skipped, so the command can be re-run after an interruption.

    python tools/run_faithful_baselines.py --workers 10                         # everything
    python tools/run_faithful_baselines.py --methods fairproj --datasets COMPAS Adult Bank CelebA
    python tools/run_faithful_baselines.py --methods fermi --datasets Adult --folds 0 --workers 1
    python tools/run_faithful_baselines.py --methods advfr_alpha --datasets COMPAS CelebA   # optional, see below

Optional (advfr_alpha): Adversarial and FR-Train on the original manuscript's alpha grid for COMPAS and CelebA,
without alpha = 1. Used only if paperrepro/revised/final_results.py has ADVFR_GRID = "original".
"""
from __future__ import annotations

import os
os.environ.setdefault("PAPERREPRO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse                       # noqa: E402
import hashlib                        # noqa: E402
import json                           # noqa: E402
import sys                            # noqa: E402
import time                           # noqa: E402
import traceback                      # noqa: E402
from multiprocessing import get_context   # noqa: E402
from pathlib import Path              # noqa: E402

import numpy as np                    # noqa: E402
import pandas as pd                   # noqa: E402
import torch                          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "results" / "rr9t_faithful"
ALL = ("COMPAS", "Adult", "Bank", "CelebA", "ACS", "ACS-large")


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def fermi_jobs(dataset, fold, n_perm, epochs, out):
    import run_retrain_fixes as RT
    from paperrepro.revised import config as C, evaluate as E, methods_added as MA
    from paperrepro.revised import faithful_baselines as FB
    ctx_for, M = RT.load_fold_contexts(dataset, n_perm, smoke=False)
    ctx = ctx_for(fold)
    acs = dataset.startswith("ACS")
    ctx.extra["predictions_dir"] = out / "predictions"
    done = 0
    for v in [float(x) for x in C.FERMI_GRID]:
        csv = out / f"fermi__{v:g}.csv"
        if csv.exists():
            continue
        t0 = time.perf_counter()
        try:
            seed = C.SEED if not acs else C.SEED + 1000 * fold + 1
            append = M._append_sensitive if acs else MA._append_binary
            wrap = FB.train_fermi_released(M, ctx.Xtr, ctx.Ytr, ctx.Ztr, lam=v, K=ctx.K, G=ctx.G, append=append,
                                           epochs=epochs, lr=1e-3, batch_size=2048 if acs else 256, seed=seed)
            te, va = wrap.predict_proba(ctx.Xte, ctx.Zte), wrap.predict_proba(ctx.Xva, ctx.Zva)
            runtime = time.perf_counter() - t0
            note = "FERMI, released-code recipe"
            if acs:
                rows = E.acs_rows(M, ctx, "FERMI", v, v, te, va, runtime=runtime, block="faithful", note=note)
            else:
                rows = E.binary_score_rows(M, ctx, "FERMI", v, np.asarray(te)[:, 1], np.asarray(va)[:, 1],
                                           lam_det=v / (1.0 + v), lam_train=v, runtime=runtime, block="faithful",
                                           note=note)
            info = dict(wrap.fix_info, seed=seed)
            for r in rows:
                r.update({"training_" + k: x for k, x in info.items() if np.isscalar(x) or isinstance(x, str)})
                r.update({"prediction_archive": rel(r.get("prediction_archive", "")),
                          "lambda_det": (v / (1.0 + v) if not acs else np.nan),
                          "source": "faithful rebuild (paperrepro/revised/faithful_baselines.py)"})
            out.mkdir(parents=True, exist_ok=True)
            (out / "models").mkdir(exist_ok=True)
            torch.save({k: t.cpu() for k, t in wrap.mdl.state_dict().items()}, out / "models" / f"fermi__{v:g}.pt")
            tmp = csv.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(csv)
            done += 1
            print(f"[{dataset} f{fold}] FERMI {v:g}: {runtime:.0f}s", flush=True)
        except Exception:
            print(f"[{dataset} f{fold}] FERMI {v:g}: FAILED\n{traceback.format_exc()}", flush=True)
    return done


# The released drivers' tolerance grids: adult-compas/run-mp.py {0, .001, .005, .01, .05, .1, .5, 1} and
# enem/multi-group-multi-class/run-mp.py {.02, .05, .1, .2, .5, 1}; their union is used on every task.
FAIRPROJ_TOLERANCES = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
FAIRPROJ_MAX_FIT = 150000       # projection sample cap for compute; only ACS-large (about 368K training rows) exceeds it


def load_erm_zx(dataset, fold, module):
    """The fold's ERM-Deep ([Z|X]) network from the core run: trained on the whole inner-training part with the
    shared recipe, i.e. on exactly the rows every in-processing method trains on."""
    import refit_fairprojection as RF
    folder = RF.CORE / dataset / "runs" / RF.SCHEMA / f"fold{fold}" / "checkpoints" / "erm__ERM-Deep_Z_X__none"
    meta = json.loads((folder / "00_train_base_erm.json").read_text())
    csv = folder / meta["parameter_csv"]
    if RF.sha256(csv) != meta["csv_sha256"]:
        raise ValueError(f"parameter export does not match its metadata: {csv}")
    state = {}
    for name, dtype, shape, values in pd.read_csv(csv).itertuples(index=False):
        if name.startswith("model.mdl."):
            arr = np.array(str(values).split(";"), dtype=np.float64).astype(dtype).reshape(json.loads(shape))
            state[name[len("model.mdl."):]] = torch.from_numpy(np.ascontiguousarray(arr))
    net = module.build_backbone(state["feature.0.weight"].shape[1])
    net.load_state_dict(state, strict=True)
    from paperrepro.revised.methods_added import WithSensitive
    return WithSensitive(module.TorchWrap(net, concatZ=True)), rel(folder / "manifest.json")


def fairproj_jobs(dataset, fold, n_perm, out):
    """FairProjection as the released run-mp.py runs it -- the projection is fitted on the base model's own
    training data (gf.project(X=X_train, s=s_train, ...)), with the released meo constraints and the released
    ADMM solver (rho = 2, 500 iterations), separately for every tolerance -- on the same data budget as every
    in-processing method: the base model is the fold's ERM-Deep ([Z|X]) network, trained on the whole
    inner-training part, and the projection is fitted on that same part. Validation rows only select the
    tolerance; test rows are only evaluated."""
    import refit_fairprojection as RF
    from paperrepro.revised import faithful_baselines as FB
    todo = [s for s in FAIRPROJ_TOLERANCES if not (out / f"fairproj_meo__{s:g}.csv").exists()]
    if not todo:
        return 0
    for f, ctx, K, G, module in RF.contexts(dataset, n_perm):
        if f != fold:
            continue
        ctx.extra["predictions_dir"] = out / "predictions"
        base, manifest = load_erm_zx(dataset, fold, module)
        fit = np.arange(len(ctx.Ytr))
        if len(fit) > FAIRPROJ_MAX_FIT:
            fit = np.random.default_rng(fold).choice(fit, size=FAIRPROJ_MAX_FIT, replace=False)
        Xf, yf, zf = ctx.Xtr[fit], ctx.Ytr[fit].astype(int), ctx.Ztr[fit].astype(int)
        done = 0
        for s in todo:                                            # one file per tolerance (resumable)
            pol, info = FB.fit_fairprojection_meo_admm(base, Xf, yf, zf, K, G, s, seed=fold)
            info["projection_fit_data"] = "whole inner-training part (the ERM-Deep ([Z|X]) base model's training data)"
            info["base_model"] = "ERM-Deep ([Z|X]) of the fold"
            rows = RF.evaluate_rows(dataset, ctx, module, pol, s, info, manifest)
            for row in rows:
                row.update({"block": "faithful", "note": "FairProjection, released meo constraints and ADMM",
                            "source": "faithful rebuild from the saved base network (released run-mp.py protocol)"})
            out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(out / f"fairproj_meo__{s:g}.csv", index=False)
            done += 1
            print(f"[{dataset} f{fold}] FairProjection tolerance {s:g}: {info['runtime_sec']:.0f}s "
                  f"(n = {info['n_postprocessor_fit']})", flush=True)
        return done
    return 0


ALPHA_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]     # original COMPAS/CelebA grid without alpha = 1


def advfr_alpha_jobs(dataset, fold, n_perm, epochs, out):
    """Adversarial and FR-Train on the original manuscript's alpha grid for COMPAS and CelebA (multiplier
    alpha/(1-alpha)), dropping alpha = 1, whose infinite multiplier collapsed the models. The trainers are the
    original ones (paperrepro._orig_binary.train_adversarial_alt / train_fr), exactly as in the core run; alpha = 0
    is the core multiplier-0 fit and is not retrained."""
    if dataset not in ("COMPAS", "CelebA"):
        return 0
    import run_retrain_fixes as RT
    from paperrepro.revised import config as C, evaluate as E
    ctx_for, B = RT.load_fold_contexts(dataset, n_perm, smoke=False)
    c = ctx_for(fold)
    c.extra["predictions_dir"] = out / "predictions"
    done = 0
    for a in ALPHA_GRID:
        lam_eff = a / (1.0 - a)
        keep = os.environ.get("ADVFR_METHODS", "Adversarial,FR-Train").split(",")   # e.g. ADVFR_METHODS=FR-Train
        for method, train in (("Adversarial", B.train_adversarial_alt), ("FR-Train", B.train_fr)):
            if method not in keep:
                continue
            csv = out / f"advfr_alpha__{method}__{a:g}.csv"
            if csv.exists():
                continue
            t0 = time.perf_counter()
            try:
                m = train(c.Xtr, c.Ytr, c.Ztr, lam=float(lam_eff), use_sensitive_input=True, seed=C.SEED, epochs=epochs)
                s_te, s_va = m.predict_proba(c.Xte, Z0=c.Zte)[:, 1], m.predict_proba(c.Xva, Z0=c.Zva)[:, 1]
                rows = E.binary_score_rows(B, c, method, a, s_te, s_va, lam_det=a, lam_train=lam_eff,
                                           runtime=time.perf_counter() - t0, block="advfr_alpha",
                                           note="original alpha grid, alpha = 1 dropped")
                for r in rows:
                    r.update({"prediction_archive": rel(r.get("prediction_archive", "")), "lambda_det": a,
                              "multiplier": lam_eff, "source": "original alpha grid (COMPAS/CelebA), alpha<1"})
                out.mkdir(parents=True, exist_ok=True)
                tmp = csv.with_suffix(".tmp")
                pd.DataFrame(rows).to_csv(tmp, index=False)
                tmp.replace(csv)
                done += 1
                print(f"[{dataset} f{fold}] {method} alpha={a:g}: {time.perf_counter() - t0:.0f}s", flush=True)
            except Exception:
                print(f"[{dataset} f{fold}] {method} alpha={a:g}: FAILED\n{traceback.format_exc()}", flush=True)
    return done


def run_task(task):
    dataset, fold, methods, n_perm, epochs, out_root = task
    torch.set_num_threads(1)
    out = Path(out_root) / dataset / f"fold{fold}"
    done = 0
    if "fairproj" in methods:
        done += fairproj_jobs(dataset, fold, n_perm, out)
    if "fermi" in methods:
        done += fermi_jobs(dataset, fold, n_perm, epochs, out)
    if "advfr_alpha" in methods:
        done += advfr_alpha_jobs(dataset, fold, n_perm, epochs, out)
    return dataset, fold, done


def combine(root):
    parts = [pd.read_csv(f, low_memory=False) for f in sorted(root.glob("*/fold*/*.csv"))]
    if parts:
        d = pd.concat(parts, ignore_index=True)
        d.to_csv(root / "faithful.csv", index=False)
        return len(d)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=["fairproj", "fermi"], choices=["fairproj", "fermi", "advfr_alpha"])
    p.add_argument("--datasets", nargs="+", default=list(ALL))
    p.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-perm", type=int, default=30)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    tasks = [(d, f, a.methods, a.n_perm, a.epochs, str(root)) for d in a.datasets for f in a.folds]
    tasks.sort(key=lambda t: {"ACS-large": 0, "CelebA": 1}.get(t[0], 2))
    src = [ROOT / "paperrepro/revised/faithful_baselines.py", Path(__file__)]
    (root / "run_info.json").write_text(json.dumps({
        "methods": a.methods, "datasets": a.datasets, "folds": a.folds, "epochs": a.epochs, "n_perm": a.n_perm,
        "device": os.environ.get("PAPERREPRO_DEVICE"), "torch": torch.__version__,
        "code_sha256": {s.name: hashlib.sha256(s.read_bytes()).hexdigest() for s in src}}, indent=2) + "\n")
    if a.workers <= 1:
        for t in tasks:
            run_task(t)
    else:
        with get_context("spawn").Pool(min(a.workers, len(tasks)), maxtasksperchild=1) as pool:
            for dataset, fold, done in pool.imap_unordered(run_task, tasks):
                print(f"== {dataset} fold {fold}: {done} new jobs", flush=True)
    print("combined", combine(root), "rows ->", rel(root / "faithful.csv"))


if __name__ == "__main__":
    main()
