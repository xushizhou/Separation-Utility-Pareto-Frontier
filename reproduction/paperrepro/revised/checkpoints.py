"""Persist fitted inference checkpoints and portable numeric parameter CSVs.

These are completed-fit checkpoints, not optimizer/epoch-resume snapshots. Only load
the pickle files created by this experiment: pickle is executable serialization.
No random numbers are consumed and no training/model parameters are changed here.
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
import functools
import hashlib
import json
from pathlib import Path

import cloudpickle
import numpy as np
import torch

INFERENCE_FIELDS = {
    "mdl", "net", "_net", "w", "base", "post", "base_pipe", "base_erm", "policy",
    "learner", "model", "scaler",
    "predictors", "weights", "interpolated_thresholder_", "interpolation_dict",
    "interpolation_dict_", "estimator", "estimator_", "steps", "multipliers",
    "Py", "Pyg", "Pg_y", "nu", "mask", "coef_", "intercept_", "mean_", "scale_", "var_",
    "classes_", "threshold", "_threshold", "_operator", "operator", "p0", "p1", "p_ignore",
    "prediction_constant", "operation0", "operation1", "T", "alpha", "K", "G", "concatZ", "use_z",
    "predict_method", "_predict_method", "prefit", "n_features_in_", "with_mean", "with_std",
    "solver", "multi_class", "fit_intercept", "penalty", "class_weight", "device",
}


class ExpGradInference:
    """The fitted Fairlearn mixture without its large training-data/moment cache."""
    def __init__(self, fitted):
        self.predictors = list(fitted.eg.predictors_)
        self.weights = np.asarray(fitted.eg.weights_, dtype=float)
        self.base_erm = fitted.base_erm
        self.classes_ = fitted.classes_

    def policy_pmf(self, X, Z=None):
        p = sum(w * np.asarray(m.predict(X), dtype=float)
                for w, m in zip(self.weights, self.predictors) if w != 0)
        return np.column_stack([1-p, p])

    def posterior_score(self, X):
        return self.base_erm.predict_proba(X)[:, 1]


def _inference_state(obj, prefix="model", seen=None):
    """Export every inference path; only ancestors participate in cycle detection.

    A global identity set incorrectly drops interned/repeated scalars and aliases
    at different parameter paths (e.g. a shared threshold constant for two groups).
    Training-data caches are intentionally excluded by the attribute allowlist.
    """
    seen = set() if seen is None else seen
    if isinstance(obj, torch.device):
        yield prefix, str(obj)
        return
    if isinstance(obj, (str, type(None))):
        yield prefix, obj
        return
    if isinstance(obj, (float, int, bool, np.number)):
        yield prefix, np.asarray(obj)
        return
    if id(obj) in seen:
        return
    seen = seen | {id(obj)}
    if isinstance(obj, torch.nn.Module):
        for name, value in obj.state_dict().items():
            yield prefix + "." + name, value.detach().cpu().numpy()
    elif isinstance(obj, (np.ndarray, torch.Tensor)):
        a = obj.detach().cpu().numpy() if isinstance(obj, torch.Tensor) else obj
        if a.dtype.kind in "biuf":
            yield prefix, a
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from _inference_state(value, prefix + "." + str(key), seen)
    elif isinstance(obj, (tuple, list)):
        for i, value in enumerate(obj):
            yield from _inference_state(value, prefix + f".{i}", seen)
    elif hasattr(obj, "__dict__"):
        for name, value in vars(obj).items():
            if name in INFERENCE_FIELDS:
                yield from _inference_state(value, prefix + "." + name, seen)


def _numeric_state(obj, prefix="model", seen=None):
    for key, value in _inference_state(obj, prefix, seen):
        if isinstance(value, np.ndarray):
            yield key, value


def save_checkpoint(model, folder, name, metadata):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "eg") and hasattr(model.eg, "predictors_"):
        model = ExpGradInference(model)
    dest = folder / (name + ".pkl")
    temp = dest.with_suffix(".pkl.tmp")
    with temp.open("wb") as f:
        cloudpickle.dump(model, f, protocol=5)
    temp.replace(dest)
    return export_checkpoint(model, dest, metadata)


def export_checkpoint(model, pickle_path, metadata):
    """Refresh CSV/JSON from an existing fitted model without changing its pickle."""
    dest = Path(pickle_path)
    folder, name = dest.parent, dest.stem
    csv_path = folder / (name + "_parameters.csv")
    csv_tmp = csv_path.with_suffix(".csv.tmp")
    count = 0
    with csv_tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter", "dtype", "shape", "values_semicolon_separated"])
        for key, a in _numeric_state(model):
            a = np.asarray(a)
            precision = ".9g" if a.dtype.itemsize <= 4 else ".17g"
            values = ";".join(str(int(v)) if a.dtype.kind in "biu" else format(float(v), precision)
                              for v in a.ravel())
            writer.writerow([key, str(a.dtype), json.dumps(list(a.shape)), values])
            count += a.size
    csv_tmp.replace(csv_path)
    categorical = {key: value for key, value in _inference_state(model)
                   if isinstance(value, (str, type(None)))}
    payload = {**metadata, "checkpoint_kind": "completed-fit inference model",
               "export_schema": "inference-parameters-v2", "categorical_inference_state": categorical,
               "model_class": type(model).__module__ + "." + type(model).__qualname__,
               "pickle": dest.name, "parameter_csv": csv_path.name, "numeric_values": int(count),
               "pickle_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
               "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest()}
    metadata_path = folder / (name + ".json")
    metadata_tmp = metadata_path.with_suffix(".json.tmp")
    metadata_tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    metadata_tmp.replace(metadata_path)
    return payload


@contextmanager
def capture_models(folder, metadata, *modules):
    """Record returned fitted models, keeping the original trainer bodies intact."""
    originals, saved = [], []
    if folder is None:
        yield saved
        return
    def wrap(fn, name):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            result = fn(*args, **kwargs)
            model = result[0] if isinstance(result, tuple) else result
            if any(hasattr(model, key) for key in ("predict_proba", "policy_pmf", "posterior_score")):
                simple = {k: v for k, v in kwargs.items()
                          if v is None or isinstance(v, (str, int, float, bool))}
                saved.append(save_checkpoint(model, folder, f"{len(saved):02d}_{name}",
                                              {**metadata, "trainer": fn.__module__ + "." + name,
                                               "explicit_scalar_settings": simple}))
            return result
        return wrapped
    try:
        for module in modules:
            for name in dir(module):
                fn = getattr(module, name)
                if callable(fn) and (name.startswith("train_") or name in ("fit_fairprojection", "run_fidelity_model")):
                    originals.append((module, name, fn))
                    setattr(module, name, wrap(fn, name))
        yield saved
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / "manifest.json").write_text(json.dumps({**metadata, "models": saved}, indent=2, default=str) + "\n")
    finally:
        for module, name, fn in reversed(originals):
            setattr(module, name, fn)


def load_checkpoint(path):
    """Load this experiment's own model; caller restores the matching dataset globals."""
    path = Path(path)
    metadata_path = path.with_suffix(".json")
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("model_class") == "sepfair.official._OfficialPredictor":
            from sepfair.official import _paths
            _paths()
        if str(metadata.get("dataset", "")).startswith("ACS"):
            from paperrepro import _orig_acs
            _orig_acs.N_CLASSES, _orig_acs.N_GROUPS = metadata["K"], metadata["G"]
    with path.open("rb") as f:
        return cloudpickle.load(f)


def refresh_checkpoint_exports(root):
    """Repair portable exports for complete checkpoints; never refit or rewrite a pickle."""
    manifests = sorted(Path(root).glob("*/runs/*/fold*/checkpoints/*/manifest.json"))
    summary = {"manifests": 0, "models": 0, "unchanged_pickles": 0,
               "export_schema": "inference-parameters-v2"}
    for manifest in manifests:
        payload = json.loads(manifest.read_text())
        refreshed = []
        for metadata in payload.get("models", []):
            path = manifest.parent / metadata["pickle"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != metadata["pickle_sha256"]:
                raise ValueError(f"Checkpoint hash mismatch: {path}")
            updated = export_checkpoint(load_checkpoint(path), path, metadata)
            if updated["pickle_sha256"] != digest:
                raise RuntimeError(f"Export unexpectedly changed checkpoint: {path}")
            refreshed.append(updated)
            summary["models"] += 1
            summary["unchanged_pickles"] += 1
        payload["models"] = refreshed
        payload["parameter_export_schema"] = summary["export_schema"]
        temp = manifest.with_suffix(".json.tmp")
        temp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
        temp.replace(manifest)
        summary["manifests"] += 1
    return summary
