"""
ExpGrad as a probability model: the soft mixture of its base networks, from the saved checkpoints.

Fairlearn's ExpGrad policy mixes the HARD decisions of its base classifiers,
    q_hard(x) = sum_k w_k * 1[argmax p_k(x) = 1],
which is one-hot on most rows. For the randomized panel (U sampled from a fairness-adjusted class-probability
vector, as for every neural method) we use the same networks and weights with their probabilities,
    q_soft(x) = sum_k w_k * p_k(y = 1 | x).

Nothing is retrained. Each base network is rebuilt from the portable parameter export of the completed
checkpoint (00_train_expgrad_parameters.csv; its SHA-256 is checked against the checkpoint metadata), so no
pickle is executed. As a check, the rebuilt networks must reproduce the stored hard-mixture policy of the core
run (prediction archives of results/rr9t_revision) on the test and validation rows of every fold.

Rows are written with the shared evaluator (paperrepro.revised.evaluate.binary_score_rows), so every column
(soft-count MI/CMI, EO gap, permutation null, calibrated CMI, ...) is computed exactly as for the other score
models: randomized = [1 - q_soft, q_soft]; deterministic = threshold on q_soft chosen on the same-fold
validation split (lambda_det = 0, as for ERM). The frozen core output root is not modified.

    python tools/compute_expgrad_soft_mixture.py                 # all four binary datasets, 5 folds
    python tools/compute_expgrad_soft_mixture.py --datasets COMPAS --folds 0 1
"""
from __future__ import annotations

import os
os.environ.setdefault("PAPERREPRO_DEVICE", "cpu")   # same device as the core run

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperrepro import _orig_binary as M                       # noqa: E402  (original backbone + metric code)
from paperrepro.revised import binary as B, config as C, evaluate as E   # noqa: E402
from paperrepro.revised.prediction_archives import load_prediction_archive  # noqa: E402

CORE = ROOT / "results" / "rr9t_revision"
SCHEMA = "revised-rr9t-v2"
OUT = ROOT / "results" / "rr9t_expgrad_soft"
METHOD = "ExpGrad (soft mixture)"
CELEBA_CACHE = ROOT / "data" / "celeba_raw" / "celeba_original_resnet18.npz"
DATASETS = ("COMPAS", "Adult", "Bank", "CelebA")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def load_mixture(ckpt_dir: Path):
    """Base networks and mixture weights from the portable parameter export (no pickle)."""
    meta = json.loads((ckpt_dir / "00_train_expgrad.json").read_text())
    csv = ckpt_dir / meta["parameter_csv"]
    if sha256(csv) != meta["csv_sha256"]:
        raise ValueError(f"parameter export does not match its checkpoint metadata: {csv}")
    table = pd.read_csv(csv)
    params = {}
    for name, dtype, shape, values in table.itertuples(index=False):
        arr = np.array(str(values).split(";"), dtype=np.float64).astype(dtype)
        params[name] = arr.reshape(json.loads(shape))
    weights = np.asarray(params["model.weights"], dtype=float)
    nets = []
    for k in range(len(weights)):
        prefix = f"model.predictors.{k}._net."
        state = {key[len(prefix):]: torch.from_numpy(np.ascontiguousarray(v))
                 for key, v in params.items() if key.startswith(prefix)}
        net = M.build_backbone(state["feature.0.weight"].shape[1])
        net.load_state_dict(state, strict=True)
        nets.append(net.eval())
    return nets, weights, meta


@torch.no_grad()
def mixtures(nets, weights, X):
    """(hard, soft) P(U = 1 | x). hard follows the base estimator's predict(): argmax of the float32
    softmax with ties to class 0; zero-weight predictors are skipped, as in the stored policy."""
    Xt = torch.tensor(np.asarray(X, dtype=float), dtype=torch.float32, device=M.device)
    hard = np.zeros(len(Xt))
    soft = np.zeros(len(Xt))
    for w, net in zip(weights, nets):
        if w == 0:
            continue
        p = F.softmax(net(Xt)[0], dim=1).cpu().numpy()
        hard += w * np.argmax(p, axis=1)
        soft += w * p[:, 1].astype(np.float64)
    return hard, soft


def stored_policy(dataset, fold, split):
    """Hard-mixture PMF stored by the core run for the ExpGrad randomized row."""
    path = CORE / dataset / "runs" / SCHEMA / f"fold{fold}" / "expgrad__ExpGrad__none.csv"
    d = pd.read_csv(path)
    r = d[(d.policy == "randomized") & (d.split == split)].iloc[0]
    arch = Path(str(r.prediction_archive))
    if not arch.exists():   # absolute path written on another machine
        arch = ROOT / arch.as_posix().split("rebuttal_experiments/", 1)[-1]
    with load_prediction_archive(arch) as a:
        return a["pmf"][:, 1].astype(float), a["y"].astype(int).ravel(), a["z"].astype(int).ravel(), r


def run_fold(dataset, lists, fold, n_perm):
    ctx = B.make_ctx(dataset, lists, fold, C.ALL_CORRECTIONS, C.ALL_ADDITIONS,
                     n_perm=n_perm, probe_max_n=20000, probe=False)
    out_dir = OUT / dataset / f"fold{fold}"
    ctx.extra["predictions_dir"] = out_dir / "predictions"
    ckpt = CORE / dataset / "runs" / SCHEMA / f"fold{fold}" / "checkpoints" / "expgrad__ExpGrad__none"
    t0 = time.perf_counter()
    nets, weights, meta = load_mixture(ckpt)
    q, checks = {}, []
    for split in ("test", "val"):
        X, y, z = ctx.data(split)
        hard, soft = mixtures(nets, weights, X)
        q[split] = soft
        ref, ry, rz, row = stored_policy(dataset, fold, split)
        if not (np.array_equal(ry, np.asarray(y).ravel().astype(int)) and np.array_equal(rz, np.asarray(z).ravel().astype(int))):
            raise ValueError(f"{dataset} fold {fold} {split}: evaluation rows differ from the core run")
        diff = np.abs(hard - ref)
        mi_h = M.mutual_info_yhat_y_from_probs(np.c_[1 - hard, hard], y)
        checks.append({"dataset": dataset, "fold": fold, "split": split, "n": int(len(y)),
                       "n_predictors": int(len(weights)), "n_nonzero_weights": int((weights != 0).sum()),
                       "hard_mixture_max_abs_diff": float(diff.max()),
                       "hard_mixture_rows_differing": int((diff > 1e-6).sum()),
                       "mi_hard_recomputed": float(mi_h), "mi_hard_stored": float(row.mi_yhat_y),
                       "soft_minus_hard_mean_abs": float(np.abs(soft - hard).mean())})
    runtime = time.perf_counter() - t0
    rows = E.binary_score_rows(M, ctx, METHOD, np.nan, q["test"], q["val"], lam_det=0.0, runtime=runtime,
                               block="expgrad_soft",
                               note="soft mixture sum_k w_k p_k(y|x) of the saved ExpGrad base networks; no retraining")
    for r in rows:
        r.update({"label": "ExpGrad, soft mixture of its base networks' probabilities", "family": "ExpGrad",
                  "variant": "soft mixture of the saved Fairlearn base networks (randomized-panel point)",
                  "z_input": False, "checkpoint_manifest": rel(ckpt / "manifest.json"),
                  "mixture_weights": json.dumps([float(w) for w in weights]),
                  "prediction_archive": rel(r.get("prediction_archive", "")),
                  "policy_variant": ("posterior sampling from the soft mixture" if r["policy"] == "randomized"
                                     else "validation-thresholded soft-mixture score")})
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "expgrad_soft.csv", index=False)
    return rows, checks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--n-perm", type=int, default=30)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    for dataset in a.datasets:
        lists = B.load_lists(dataset, celeba_cache=str(CELEBA_CACHE) if dataset == "CelebA" else None)
        for fold in a.folds:
            t = time.perf_counter()
            _, checks = run_fold(dataset, lists, fold, a.n_perm)
            worst = max(c["hard_mixture_max_abs_diff"] for c in checks)
            print(f"[{dataset} fold {fold}] done in {time.perf_counter() - t:.1f}s; "
                  f"hard-mixture reproduction max |diff| = {worst:.2e}", flush=True)
            (OUT / dataset / f"fold{fold}" / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
        del lists
    # combine everything that exists
    rows = [pd.read_csv(f) for f in sorted(OUT.glob("*/fold*/expgrad_soft.csv"))]
    checks = [c for f in sorted(OUT.glob("*/fold*/verification.json")) for c in json.loads(f.read_text())]
    pd.concat(rows, ignore_index=True).to_csv(OUT / "expgrad_soft_mixture.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "verification.csv", index=False)
    (OUT / "run_info.json").write_text(json.dumps({
        "method": METHOD, "source": "results/rr9t_revision ExpGrad checkpoints (parameter exports)",
        "core_schema": SCHEMA, "n_perm": a.n_perm, "torch": torch.__version__, "pandas": pd.__version__,
        "device": str(M.device), "script_sha256": sha256(__file__)}, indent=2) + "\n")
    print("wrote", rel(OUT / "expgrad_soft_mixture.csv"), "and", rel(OUT / "verification.csv"))


if __name__ == "__main__":
    main()
