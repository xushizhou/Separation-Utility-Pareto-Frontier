"""Export actual author-comparison runner settings without fitting any model.

The tables describe configured fits, not execution completion. Method grids,
function defaults, and labels are read from the active code. Seeds follow
author_comparisons.run; a per-dataset/fold/grid table makes them explicit.
"""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
from pathlib import Path

from . import config as C, author_baselines as AB
from .author_comparisons import specs, SCHEMA


DATASETS = ("COMPAS", "Adult", "Bank", "CelebA", "ACS", "ACS-large")


def author_settings_rows(smoke=False):
    rows = []
    epochs = 2 if smoke else 60
    for setting, dataset, batch in (("binary", "COMPAS", 256), ("ACS", "ACS", 2048)):
        for mi, (method, values, fn, kwargs) in enumerate(specs(AB, dataset)):
            grid = list(map(float, values))
            if smoke:
                grid = [grid[0], grid[len(grid)//2], grid[-1]]
            defaults = {key: p.default for key, p in inspect.signature(fn).parameters.items()
                        if p.default is not inspect.Parameter.empty}
            effective = {**defaults, **kwargs, "epochs": epochs, "lr": .001,
                         "batch_size": batch}
            is_fd = "FairDummy" in method
            is_dro = "FairDRO" in method
            seed = "42" if setting == "binary" else f"42 + 1000*fold + {300 + 100*mi} + grid_index"
            effective["seed"] = seed
            backbone = ([64] if is_fd else [128, 128])
            dropout = .5 if is_fd else .2
            hidden = json.dumps(backbone)
            z_input = "X only; author StandardScaler; Z used for dummy generation" if is_fd else (
                "[scalar Z | X]" if setting == "binary" else "[onehot(Z) | X]")
            knob = "mu" if is_fd else "rho" if is_dro else "beta"
            repo = "yromano/fair_dummies" if is_fd else "sangwon-jung94/FairDRO" if is_dro else "jiank2/InfoFair"
            pin = AB.FAIRDUMMY_COMMIT if is_fd else AB.FAIRDRO_COMMIT if is_dro else AB.INFOFAIR_COMMIT
            policy = "posterior-sampled; validation-selected global threshold" if setting == "binary" else "posterior-sampled; argmax"
            n = "n_train"
            b = f"floor({n}/{batch})"
            if is_fd:
                joint = max(epochs-1, 0)
                pretrain = effective["pretrain"]
                objective = "(1-mu)*CE + mu*flipped-label BCE + mu*second_scale*covariance difference"
                auxiliary = "author discriminator [32,32,32], ReLU; scalar Y and Z with logits; conditional dummy sampling"
                update = f"{pretrain} full-loader pretraining passes per player; {joint} joint iterations; one predictor minibatch per joint iteration"
                pred_steps = f"{pretrain}*{b}+{joint}"
                disc_steps = f"({pretrain}+{joint})*{b}"
                notes = ("Actual released learner, not shared backbone; drop_last=True; release range(1,epochs) and predictor break retained; "
                         "inference model.eval() disables author dropout; no claim of equal full-pass training budget")
                weight_decay = 0.0
            elif is_dro:
                objective = "(1/K_observed)*sum_y sum_g q[y,g]*mean_cell_CE; signed chi-square q"
                auxiliary = "q uniform on observed training groups within each class; full-training 0/1 losses, train-mode dropout, q_batch_size=128"
                update = "each epoch: classifier minibatches then full-training q pass; q <- q+(1-epoch/epochs)*(q_best-q)"
                pred_steps = f"{epochs}*ceil({n}/{batch})"
                disc_steps = "0"
                notes = ("Uniform class/group weights; rho0 is balanced ERM; no softmax/EMA/gradient normalization; "
                         "absent full-training cells excluded from class support; fixed Adam replaces author AdamW/scheduler")
                weight_decay = effective["weight_decay"]
            else:
                objective = "CE_y-beta*NLL_Z+beta*mean(pos_logits+neg_logits)/2"
                auxiliary = "bias-free hidden-to-G sensitive head; bias-free hidden-to1 and G-to1 density heads; soft Gumbel"
                if effective.get("conditional"):
                    auxiliary += "; separate heads per Y; empirical P(Y)-weighted mean"
                update = "joint Adam minimization over backbone and all nuisance heads each minibatch; temperature=2**(-floor(epoch/50))"
                pred_steps = f"{epochs}*ceil({n}/{batch})"
                disc_steps = "same joint optimizer steps as predictor; no separate discriminator optimizer"
                notes = ("Released linear density term and joint minimization preserved; no separately fitted logistic density ratio; "
                         "fixed shared budget replaces author early stopping; EO target explicitly adapted")
                weight_decay = effective["weight_decay"]
            effective.update(hidden=backbone, dropout=dropout, optimizer="Adam", weight_decay=weight_decay,
                             class_input_uses_z=not is_fd, prediction_needs_y=False,
                             hidden_gradient_normalization=False, early_stopping=False)
            rows.append({"setting": setting, "method": method, "label": C.label(method),
                "function": f"{fn.__module__}.{fn.__name__}", "tradeoff_knob": knob,
                "grid": json.dumps(grid), "grid_size": len(grid), "method_index": mi,
                "parameter_interpretation": ("bounded task/adversary mixture mu in [0,1]" if is_fd else
                                             "chi-square uncertainty radius rho" if is_dro else
                                             "direct penalty multiplier beta") + "; no alpha/(1-alpha) transformation",
                "target": "classwise DCA surrogate" if is_dro else "EO" if is_fd or effective.get("conditional") else "SP",
                "optimizer": "Adam", "lr": .001, "weight_decay": weight_decay,
                "epochs_argument": epochs, "batch_size": batch,
                "hidden_widths": hidden, "dropout": dropout, "activation": "ReLU",
                "backbone": f"MLP hidden widths {hidden}, ReLU, dropout {dropout}",
                "z_input": z_input, "classifier_uses_z": not is_fd, "test_labels_required": False,
                "seed": seed, "objective": objective, "auxiliary": auxiliary, "updates": update,
                "predictor_optimizer_steps_formula": pred_steps,
                "discriminator_optimizer_steps_formula": disc_steps,
                "training": f"Adam lr=.001, batch={batch}, epochs argument={epochs}; {update}",
                "effective_settings_json": json.dumps(effective, sort_keys=True),
                "other_defaults": "; ".join(f"{k}={v}" for k,v in effective.items()),
                "policy": policy, "notes": notes, "variant": C.VARIANT.get(method, "author comparison"),
                "source_repository": f"https://github.com/{repo}", "source_commit": pin,
                "scope": "configured separate author comparison; execution completion is audited separately"})
    return rows


def export_author_settings(out, smoke=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = author_settings_rows(smoke)
    path = out / "author_settings.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (out / "author_settings.json").write_text(json.dumps(rows, indent=2)+"\n")
    grid_rows = []
    for dataset in DATASETS:
        setting = "ACS" if dataset.startswith("ACS") else "binary"
        for fold in range(5):
            for row in rows:
                if row["setting"] != setting:
                    continue
                for gi, value in enumerate(json.loads(row["grid"])):
                    seed = C.SEED if setting == "binary" else C.SEED + 1000*fold + 300 + 100*row["method_index"] + gi
                    grid_rows.append({"dataset": dataset, "fold": fold, "method": row["method"],
                        "label": row["label"], "tradeoff_knob": row["tradeoff_knob"], "value": value,
                        "grid_index": gi, "seed": seed, "epochs_argument": row["epochs_argument"],
                        "batch_size": row["batch_size"], "lr": row["lr"],
                        "weight_decay": row["weight_decay"], "hidden_widths": row["hidden_widths"],
                        "dropout": row["dropout"], "classifier_uses_z": row["classifier_uses_z"]})
    grid_path = out / "author_training_grid.csv"
    with grid_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid_rows[0]))
        writer.writeheader(); writer.writerows(grid_rows)
    files = [Path(AB.__file__), Path(__file__), Path(C.__file__),
             Path(__file__).with_name("author_comparisons.py")]
    info = {"scope": "configured fits, not proof of execution", "smoke": bool(smoke),
            "cache_schema": SCHEMA, "method_settings_rows": len(rows),
            "configured_dataset_fold_grid_fits": len(grid_rows),
            "settings_csv": path.name, "settings_json": "author_settings.json",
            "grid_csv": grid_path.name,
            "source_sha256": {str(p.name): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "output_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [path, out/"author_settings.json", grid_path]},
            "regeneration": "python -m paperrepro.revised.author_settings --out <metadata directory>"}
    (out / "author_settings_manifest.json").write_text(json.dumps(info, indent=2)+"\n")
    return rows, info


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    _, info = export_author_settings(args.out, args.smoke)
    print(json.dumps(info, indent=2))
