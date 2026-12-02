"""Export the saved results used by the interactive paper companion."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reproduction/expected/results/manuscript_figures"
TABLES = RESULTS / "tables"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def celeba_decision_rules():
    """All deterministic CMI candidates from the first validation split in Figure 2."""
    path = ROOT / "reproduction/results/rr9t_revision/CelebA/results.csv"
    rules = []
    for row in read_rows(path):
        if (row["fold"], row["split"], row["policy"]) != ("0", "val", "deterministic"):
            continue
        if row["method"] == "ERM-Deep ([Z|X])":
            # The paper uses this common unpenalized rule at lambda = 0.
            penalty = 0.0
        elif row["method"] == "CMI" and float(row["lambda"]) > 0:
            penalty = round(float(row["lambda"]), 8)
        else:
            continue
        rules.append({
            "penalty": penalty, "threshold": float(row["threshold"]),
            "cmi": float(row["cmi_yhat_z_given_y"]), "mi": float(row["mi_yhat_y"]),
        })
    return sorted(rules, key=lambda rule: rule["cmi"])


def estimation_bias():
    grouped = defaultdict(list)
    path = ROOT / "reproduction/results/rr9t_cmi_batch_ablation/summary/penalty_bias.csv"
    for row in read_rows(path):
        grouped[row["method"], int(row["m"])].append(row)
    estimates = {}
    for (method, size), folds in sorted(grouped.items()):
        estimates.setdefault(method, []).append([
            size, mean(float(row["bias"]) for row in folds),
            mean(float(row["b_over_m"]) for row in folds),
        ])
    return estimates


def multiclass_budgets():
    path = RESULTS.parent / "rr9t_baseline_batch_ablation/summary/validation_selected.csv"
    schemes = {}
    for row in read_rows(path):
        if row["policy"] != "randomized" or row["method"] not in {"CMI", "Adversarial", "FR-Train"}:
            continue
        methods = schemes.setdefault(row["scheme"], {})
        utility = float(row["test_MI"]) if row["test_MI"] else None
        methods.setdefault(row["method"], []).append([
            float(row["budget"]), utility, int(row["feasible_folds"])
        ])
    return schemes


def build():
    tasks = {}
    for row in read_rows(TABLES / "validation_closure_vertices.csv"):
        task = tasks.setdefault(row["dataset"], {})
        policy = task.setdefault(row["policy"], {})
        method = policy.setdefault(row["method"], {"folds": [], "candidates": []})
        folds = method["folds"]
        fold = int(row["fold"])
        if fold == len(folds):
            folds.append([])
        if int(row["vertex"]) != len(folds[fold]):
            raise ValueError(f"Unexpected vertex order in {row}")
        fields = ("lambda", "val_cmi", "val_mi", "test_cmi", "test_mi")
        folds[fold].append([float(row[key]) for key in fields])

    operational = {}
    adult_baselines = {}
    for path in sorted(TABLES.glob("*_plot_points.csv")):
        for row in read_rows(path):
            if row["panel"] != "descriptive":
                continue
            dataset, policy, name = row["dataset"], row["policy"], row["method"]
            metric = row["y_metric"]
            xy = [float(row["x_mean"]), float(row["y_mean"])]
            if dataset == "Adult" and policy == "randomized" and metric == "mi_yhat_y" and name.startswith("ERM-Deep"):
                adult_baselines[name] = xy
            if policy == "randomized" and row["x_metric"] == "eo_gap" and metric in {"acc", "auroc"}:
                if name in {"CMI", "FairDRO", "FairProjection"}:
                    methods = operational.setdefault(dataset, {}).setdefault(metric, {})
                    methods.setdefault(name, []).append([*xy, float(row["lambda"])])
            if metric != "mi_yhat_y" or row["x_metric"] != "cmi_yhat_z_given_y":
                continue
            method = tasks[dataset][policy].get(name)
            if method is not None:
                # Each dot is a trained parameter setting, averaged over five splits.
                method["candidates"].append([*xy, float(row["lambda"])])

    scores = {}
    for row in read_rows(RESULTS / "rr9t3_paper_cmi/score_distribution_check.csv"):
        # The paper's score table displays the swept methods and the soft ExpGrad mixture.
        if row["policy"] != "randomized" or row["method"].startswith("ERM-"):
            continue
        scores.setdefault(row["dataset"], {})[row["method"]] = [
            float(row[key]) / 1000 for key in ("soft_cmi", "binned_cmi_corrected")
        ]
    return {
        "tasks": tasks, "scores": scores, "operational": operational,
        "adultBaselines": adult_baselines, "bias": estimation_bias(), "budgets": multiclass_budgets(),
        "celebaRules": celeba_decision_rules(),
    }


if __name__ == "__main__":
    destination = ROOT / "docs/results.json"
    destination.write_text(json.dumps(build(), separators=(",", ":"), allow_nan=False) + "\n")
