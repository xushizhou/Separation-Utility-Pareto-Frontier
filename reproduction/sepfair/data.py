"""
Dataset loaders reproducing the paper's benchmarks, with explicit switches for the
issues found while auditing the original notebooks:

* COMPAS  : the original loader swapped the lists, training on the 1,056-row test files
            and evaluating on the 4,222-row train files.  `swap=True` keeps that
            protocol (paper setting, now stated explicitly); `swap=False` is standard.
* Bank    : the original X kept the `marital` columns, i.e. Z itself, so "ERM (X)" was
            not Z-free.  `drop_sensitive_source=True` removes them (default).
* ACS-small (complete-case) : every retained row is a 17-year-old, because ESP
            (parents' employment) is defined only for minors.  Kept as a disclosed
            small-sample stress test (`load_acs_small`).
* ACS-Large: 10 states, OCCP // 100, top-20 classes, all 9 RAC1P groups, missing
            covariates as explicit levels -> n = 575,989 (matches the paper).
All loaders return a `Dataset` with 5 folds; X is float32, y/z are int64.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Fold:
    Xtr: np.ndarray
    ytr: np.ndarray
    ztr: np.ndarray
    Xte: np.ndarray
    yte: np.ndarray
    zte: np.ndarray


@dataclass
class Dataset:
    name: str
    folds: list
    K: int
    G: int
    meta: dict = field(default_factory=dict)
    class_names: list | None = None
    group_names: list | None = None

    def summary(self) -> dict:
        f = self.folds[0]
        n = len(f.ytr) + len(f.yte)
        return {"dataset": self.name, "n_total": n, "d_X": f.Xtr.shape[1], "K": self.K,
                "G": self.G, "n_train_fold0": len(f.ytr), "n_test_fold0": len(f.yte), **{
                    k: v for k, v in self.meta.items() if isinstance(v, (int, float, str, bool))}}


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _i64(a):
    return np.asarray(a, dtype=np.int64).ravel()


def _standardize(Xtr, Xte, cols_numeric):
    if not cols_numeric:
        return Xtr, Xte
    mu = Xtr[:, cols_numeric].mean(0)
    sd = Xtr[:, cols_numeric].std(0) + 1e-8
    Xtr = Xtr.copy(); Xte = Xte.copy()
    Xtr[:, cols_numeric] = (Xtr[:, cols_numeric] - mu) / sd
    Xte[:, cols_numeric] = (Xte[:, cols_numeric] - mu) / sd
    return Xtr, Xte


def _strat_kfold(y, z, G, n_folds, seed):
    from sklearn.model_selection import StratifiedKFold
    yz = y * G + z
    _, cnt = np.unique(yz, return_counts=True)
    strat = yz if cnt.min() >= n_folds else y
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), strat)), bool(cnt.min() >= n_folds)


# ----------------------------------------------------------------------------
# Adult (pre-split folds; X = age decade + education years, one-hot)
# ----------------------------------------------------------------------------
def load_adult(data_dir: str, n_folds: int = 5) -> Dataset:
    X_FEATURES = ["Age (decade)", "Education Years"]
    folds = []
    for i in range(n_folds):
        tr = pd.read_csv(os.path.join(data_dir, f"train_{i}.csv"))
        te = pd.read_csv(os.path.join(data_dir, f"test_{i}.csv"))
        both = pd.concat([tr, te], keys=["tr", "te"])
        Xd = pd.get_dummies(both[X_FEATURES].astype(str)).astype(np.float32)
        z = both["Gender"].astype(str).str.strip().map({"Female": 0, "Male": 1}).to_numpy()
        y = both["Income Binary"].to_numpy()
        ntr = len(tr)
        folds.append(Fold(_f32(Xd.iloc[:ntr]), _i64(y[:ntr]), _i64(z[:ntr]),
                          _f32(Xd.iloc[ntr:]), _i64(y[ntr:]), _i64(z[ntr:])))
    return Dataset("Adult", folds, 2, 2, {"x_features": "age decade, education years (one-hot)"},
                   ["<=50K", ">50K"], ["Female", "Male"])


# ----------------------------------------------------------------------------
# COMPAS (pre-split folds)
# ----------------------------------------------------------------------------
def load_compas(data_dir: str, n_folds: int = 5, swap: bool = True) -> Dataset:
    """swap=True reproduces the paper (train on test_i, evaluate on train_i)."""
    X_FEATURES = ["age_cat", "c_charge_degree", "priors_count"]
    folds = []
    for i in range(n_folds):
        a = pd.read_csv(os.path.join(data_dir, f"train_{i}.csv"))
        b = pd.read_csv(os.path.join(data_dir, f"test_{i}.csv"))
        tr, te = (b, a) if swap else (a, b)
        both = pd.concat([tr, te], keys=["tr", "te"])
        Xd = pd.get_dummies(both[X_FEATURES].astype(str)).astype(np.float32)
        z = (both["race"].astype(str) == "Caucasian").astype(int).to_numpy()
        y = both["is_recid"].to_numpy()
        ntr = len(tr)
        folds.append(Fold(_f32(Xd.iloc[:ntr]), _i64(y[:ntr]), _i64(z[:ntr]),
                          _f32(Xd.iloc[ntr:]), _i64(y[ntr:]), _i64(z[ntr:])))
    return Dataset("COMPAS", folds, 2, 2,
                   {"swap_train_test": swap,
                    "protocol": "train on 1/5, test on 4/5 (paper)" if swap else "standard 4/5 train"},
                   ["no recid", "recid"], ["African-American", "Caucasian"])


# ----------------------------------------------------------------------------
# Bank marketing
# ----------------------------------------------------------------------------
def load_bank(data_dir: str, n_folds: int = 5, seed: int = 42,
              drop_sensitive_source: bool = True, standardize: bool = True) -> Dataset:
    f = os.path.join(data_dir, "bank-full.csv")
    df = pd.read_csv(f, sep=";")
    y = (df["y"].str.strip() == "yes").astype(int).to_numpy()
    z = df["marital"].str.strip().map({"single": 0, "married": 1, "divorced": 1}).to_numpy()
    drop = ["y"] + (["marital"] if drop_sensitive_source else [])
    Xdf = df.drop(columns=drop)
    # pandas >= 3 reads text as the "str" dtype (not object), so test for numeric explicitly
    num_cols = [c for c in Xdf.columns if pd.api.types.is_numeric_dtype(Xdf[c])]
    Xd = pd.get_dummies(Xdf).astype(np.float32)
    num_idx = [Xd.columns.get_loc(c) for c in num_cols]
    X = Xd.to_numpy()
    splits, joint = _strat_kfold(_i64(y), _i64(z), 2, n_folds, seed)
    folds = []
    for tr, te in splits:
        Xtr, Xte = X[tr], X[te]
        if standardize:
            Xtr, Xte = _standardize(Xtr, Xte, num_idx)
        folds.append(Fold(_f32(Xtr), _i64(y[tr]), _i64(z[tr]), _f32(Xte), _i64(y[te]), _i64(z[te])))
    return Dataset("Bank", folds, 2, 2, {"drop_sensitive_source": drop_sensitive_source,
                                         "standardize_numeric": standardize},
                   ["no", "yes"], ["single", "married/divorced"])


# ----------------------------------------------------------------------------
# CelebA (fixed ResNet18 embeddings, cached once)
# ----------------------------------------------------------------------------
def embed_celeba(root_dir: str, img_dir: str, out_npz: str, target_attr: str = "Smiling",
                 sensitive_attr: str = "Male", batch_size: int = 128, device: str | None = None):
    """Compute frozen ImageNet ResNet18 embeddings once and save X, y, z to `out_npz`."""
    import torch
    from torchvision import models, transforms
    from torchvision.datasets.folder import default_loader
    from .models import get_device
    dev = get_device(device)
    with open(os.path.join(root_dir, "list_attr_celeba.txt")) as fh:
        _ = fh.readline(); names = fh.readline().split()
        rows = [ln.split() for ln in fh]
    df = pd.DataFrame(rows, columns=["image"] + names)
    df[names] = (df[names].astype(int) + 1) // 2
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity(); net.to(dev).eval()
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    feats = np.zeros((len(df), 512), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(df), batch_size):
            batch = torch.stack([tf(default_loader(os.path.join(img_dir, p)))
                                 for p in df["image"][s:s + batch_size]]).to(dev)
            feats[s:s + batch_size] = net(batch).cpu().numpy()
    np.savez_compressed(out_npz, X=feats, y=df[target_attr].to_numpy(), z=df[sensitive_attr].to_numpy(),
                        image=df["image"].to_numpy())
    return out_npz


def load_celeba(npz_path: str, n_folds: int = 5, seed: int = 42) -> Dataset:
    d = np.load(npz_path, allow_pickle=True)
    X, y, z = _f32(d["X"]), _i64(d["y"]), _i64(d["z"])
    splits, _ = _strat_kfold(y, z, 2, n_folds, seed)
    folds = [Fold(X[tr], y[tr], z[tr], X[te], y[te], z[te]) for tr, te in splits]
    return Dataset("CelebA", folds, 2, 2, {"features": "frozen ImageNet ResNet18, 512-d"},
                   ["not smiling", "smiling"], ["female", "male"])


# ----------------------------------------------------------------------------
# ACS occupation (local PUMS csv files, no download)
# ----------------------------------------------------------------------------
ACS_FEATURES = ["AGEP", "SCHL", "MAR", "RELP", "DIS", "ESP", "CIT", "MIG",
                "MIL", "ANC", "NATIVITY", "DEAR", "DEYE", "DREM", "SEX"]
STATE_FIPS = {"CA": "06", "FL": "12", "GA": "13", "IL": "17", "MI": "26",
              "NY": "36", "NC": "37", "OH": "39", "PA": "42", "TX": "48"}
RAC1P_NAMES = {1: "White", 2: "Black", 3: "American Indian", 4: "Alaska Native",
               5: "AIAN tribes n.s.", 6: "Asian", 7: "NHPI", 8: "Other race", 9: "Two or more"}


def _read_pums(pums_dir, states, cols):
    dfs = []
    for st in states:
        f = os.path.join(pums_dir, f"psam_p{STATE_FIPS[st]}.csv")
        dfs.append(pd.read_csv(f, usecols=cols, dtype=float))
    return pd.concat(dfs, ignore_index=True)


def _acs_finish(name, df, occ_col, feats, n_folds, seed, max_n, meta):
    y_codes, y_uni = pd.factorize(df[occ_col], sort=True)
    z_codes, z_uni = pd.factorize(df["RAC1P"], sort=True)
    X = pd.get_dummies(df[feats].astype("category"), drop_first=False).to_numpy(dtype=np.float32)
    y, z = _i64(y_codes), _i64(z_codes)
    if max_n is not None and len(y) > max_n:
        sel = np.random.default_rng(seed).choice(len(y), size=max_n, replace=False)
        X, y, z = X[sel], y[sel], z[sel]
    K, G = len(y_uni), len(z_uni)
    splits, joint = _strat_kfold(y, z, G, n_folds, seed)
    folds = [Fold(X[tr], y[tr], z[tr], X[te], y[te], z[te]) for tr, te in splits]
    meta = dict(meta, n=int(len(y)), d_X=int(X.shape[1]), joint_stratification=joint)
    return Dataset(name, folds, K, G, meta, [str(int(c)) for c in y_uni],
                   [RAC1P_NAMES.get(int(g), str(g)) for g in z_uni])


def load_acs_large(pums_dir: str, states=tuple(STATE_FIPS), occ_divisor: int = 100,
                   top_k: int = 20, n_folds: int = 5, seed: int = 42, max_n: int | None = None,
                   missing_value: float = -1) -> Dataset:
    """Paper's ACSOccupation-Large: drops rows only for invalid OCCP / RAC1P / AGEP < 16."""
    cols = ACS_FEATURES + ["OCCP", "RAC1P"]
    raw = _read_pums(pums_dir, states, cols)
    df = raw[(raw["OCCP"] > 0) & raw["RAC1P"].notna() & (raw["AGEP"] >= 16)].copy()
    df["OCC_G"] = (df["OCCP"].astype(int) // occ_divisor).astype(int)
    vc = df["OCC_G"].value_counts()
    keep = vc[vc >= 50].head(top_k).index
    df = df[df["OCC_G"].isin(keep)].copy()
    df[ACS_FEATURES] = df[ACS_FEATURES].fillna(missing_value)
    return _acs_finish("ACS-Large", df, "OCC_G", ACS_FEATURES, n_folds, seed, max_n,
                       {"states": ",".join(states), "year": 2018, "occ_divisor": occ_divisor,
                        "top_k": top_k, "missing_as_category": True, "n_raw": int(len(raw))})


def load_acs_small(pums_dir: str, states=("CA", "NY", "TX"), top_k: int = 20, n_folds: int = 5,
                   seed: int = 42) -> Dataset:
    """
    Paper's main ACSOccupation (complete-case): drop any row with a missing covariate,
    keep AGEP >= 16, top-20 raw OCCP codes.  Because ESP is defined only for minors, all
    retained rows are 17-year-olds; use only as a small-sample stress test.
    """
    cols = ACS_FEATURES + ["OCCP", "RAC1P"]
    raw = _read_pums(pums_dir, states, cols)
    df = raw.replace({-1: np.nan}).dropna()
    df = df[df["AGEP"] >= 16].copy()
    keep = df["OCCP"].value_counts().head(top_k).index
    df = df[df["OCCP"].isin(keep)].copy()
    ages = df["AGEP"].value_counts().to_dict()
    return _acs_finish("ACS-small", df, "OCCP", ACS_FEATURES, n_folds, seed, None,
                       {"states": ",".join(states), "year": 2018, "complete_case": True,
                        "age_distribution": str(ages)})


# ----------------------------------------------------------------------------
# semi-synthetic sensitive attribute: Z~ ~ P(Z | Y), independent of X
# ----------------------------------------------------------------------------
def resample_sensitive(ds: Dataset, seed: int = 0) -> Dataset:
    """
    Replace Z by Z~ drawn from the training-fold P_hat(Z | Y), independently of X.
    Then X is independent of Z~ given Y exactly, overlap holds when P(Z|Y) has full
    support, and Z~ still carries information about Y beyond X (Theorem 2.8 test bed).
    """
    rng = np.random.default_rng(seed)
    folds = []
    for f in ds.folds:
        C = np.zeros((ds.K, ds.G))
        np.add.at(C, (f.ytr, f.ztr), 1.0)
        Pzy = (C + 1e-9) / (C + 1e-9).sum(1, keepdims=True)
        draw = lambda yy: np.array([rng.choice(ds.G, p=Pzy[c]) for c in yy], dtype=np.int64)
        folds.append(Fold(f.Xtr, f.ytr, draw(f.ytr), f.Xte, f.yte, draw(f.yte)))
    return Dataset(ds.name + "-dummyZ", folds, ds.K, ds.G,
                   dict(ds.meta, sensitive="Z~ ~ P(Z|Y), independent of X"),
                   ds.class_names, ds.group_names)


def train_val_split(Xtr, ytr, ztr, G: int, val_frac: float = 0.2, seed: int = 42):
    """Stratify on (Y,Z) when every cell has >= 2 samples, else on Y, else no stratification."""
    from sklearn.model_selection import StratifiedShuffleSplit, ShuffleSplit
    yz = ytr * G + ztr
    for strat in (yz, ytr):
        _, cnt = np.unique(strat, return_counts=True)
        if cnt.min() >= 2:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
            try:
                return next(sss.split(np.zeros(len(ytr)), strat))
            except ValueError:
                continue
    return next(ShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed).split(np.zeros(len(ytr))))
