"""
Original data preparation, executed verbatim from the notebook cells stored in
_orig_data_cells.json (see tools/extract_original.py), with only the hard-coded local
paths replaced by the package's data/ folder.

Returned lists are exactly what the notebooks passed to the runners:
    X_train_list, Y_train_list, Z_train_list, X_test_list, Y_test_list, Z_test_list
Notes kept from the originals:
  * COMPAS: the original loader assigns its outputs in swapped order (train on the 1,056-row test files, evaluate
    on the 4,222-row train files); load_compas() undoes this by default (COMPAS_SPLIT = "standard"), and
    PAPERREPRO_COMPAS_SPLIT=original restores it.
  * Bank: `marital` (which defines Z) stays in X.
  * Adult: X = one-hot age decade and education years (d_X = 16).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PAPERREPRO_DATA", HERE.parent / "data"))   # <package>/data
CELLS = json.loads((HERE / "_orig_data_cells.json").read_text())


def _exec(key: str, replacements, extra=None) -> dict:
    src = CELLS[key]["source"]
    for old, new in replacements:
        n = src.count(old)
        if n != 1:
            raise RuntimeError(f"{key}: replacement target found {n} times: {old[:60]!r}")
        src = src.replace(old, new)
    from fairlearn.metrics import MetricFrame, false_positive_rate, true_positive_rate
    ns = {"np": np, "pd": pd, "Path": Path, "os": os, "math": math, "MetricFrame": MetricFrame,
          "false_positive_rate": false_positive_rate, "true_positive_rate": true_positive_rate}
    ns.update(extra or {})
    exec(compile(src, f"<original notebook cell: {CELLS[key]['notebook']} #{CELLS[key]['cell']}>", "exec"), ns)
    return ns


def _lists(ns):
    return tuple(ns[k] for k in ["X_train_list", "Y_train_list", "Z_train_list",
                                 "X_test_list", "Y_test_list", "Z_test_list"])


def load_adult():
    ns = _exec("adult", [('DATA_DIR   = Path("<DATA>/experiment_data_adult")',
                          f'DATA_DIR   = Path(r"{DATA / "experiment_data_adult"}")')])
    return _lists(ns)


# COMPAS split (decided 2026-10-31). "standard" (default) trains on the 4,222-row train_<k>.csv files and evaluates on
# the 1,056-row test_<k>.csv files, as the data files intend. "original" reproduces the submitted code, whose loader
# outputs are assigned in swapped order (train on the 1,056-row files, evaluate on the 4,222-row files).
COMPAS_SPLIT = os.environ.get("PAPERREPRO_COMPAS_SPLIT", "standard")


def load_compas(split: str | None = None):
    ns = _exec("compas", [('path = "<DATA>/experiment_data_compass/"',
                           f'path = r"{DATA / "experiment_data_compass"}/"')])
    lists = _lists(ns)
    split = COMPAS_SPLIT if split is None else split
    if split == "standard":
        lists = lists[3:] + lists[:3]
    elif split != "original":
        raise ValueError(f"PAPERREPRO_COMPAS_SPLIT must be 'standard' or 'original', not {split!r}")
    return lists


def load_bank():
    ns = _exec("bank", [('DATA_DIR = "<DATA>/experiment_data_bank/bank"',
                         f'DATA_DIR = r"{DATA / "experiment_data_bank" / "bank"}"')])
    return _lists(ns)


def load_celeba(celeba_root: str, cache_npz: str | None = None):
    """
    Original CelebA embedding (frozen ImageNet ResNet18) + 5-fold split.  The original recomputed
    the embeddings on every run; pass cache_npz to store/reuse the fold lists (same computation).
    A compact cache can store X/Y/Z once plus the original train/test indices;
    tools/prepare_celeba_original.py creates this format without duplicated embeddings.
    """
    if cache_npz and Path(cache_npz).exists():
        with np.load(cache_npz, allow_pickle=True) as d:
            if "cache_format" in d:
                if str(d["cache_format"].item()) != "celeba_original_compact_v1":
                    raise ValueError("Unknown CelebA cache format")
                X, Y, Z = d["X"], d["Y"], d["Z"]
                train = [d[f"train_{k}"] for k in range(5)]
                test = [d[f"test_{k}"] for k in range(5)]
                return tuple([a[idx] for idx in indices]
                             for indices in (train, test) for a in (X, Y, Z))
            return tuple(list(d[k]) for k in ["Xtr", "Ytr", "Ztr", "Xte", "Yte", "Zte"])
    import torch
    from tqdm import tqdm
    from torchvision import models, transforms
    from torchvision.datasets.folder import default_loader
    from sklearn.model_selection import StratifiedKFold
    img_dir = os.path.join(celeba_root, "celeba", "img_align_celeba")
    ns = _exec("celeba", [('    img_dir = "<CELEBA>/celeba/img_align_celeba"',
                           f'    img_dir = r"{img_dir}"')],
               {"torch": torch, "tqdm": tqdm, "models": models, "transforms": transforms,
                "default_loader": default_loader, "StratifiedKFold": StratifiedKFold})
    out = ns["prepare_celeba_image_folds"](celeba_root, target_attr="Smiling", sensitive_attr="Male",
                                           n_folds=5, seed=42, backbone="resnet18")
    if cache_npz:
        np.savez_compressed(cache_npz, Xtr=np.array(out[0], dtype=object), Ytr=np.array(out[1], dtype=object),
                            Ztr=np.array(out[2], dtype=object), Xte=np.array(out[3], dtype=object),
                            Yte=np.array(out[4], dtype=object), Zte=np.array(out[5], dtype=object))
    return out


def load(name: str, **kw):
    return {"Adult": load_adult, "COMPAS": load_compas, "Bank": load_bank,
            "CelebA": load_celeba}[name](**kw)
