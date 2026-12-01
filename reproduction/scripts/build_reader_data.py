"""Export the saved results used by the interactive paper companion."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reproduction/expected/results/manuscript_figures"
TABLES = RESULTS / "tables"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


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

    for path in sorted(TABLES.glob("*_plot_points.csv")):
        for row in read_rows(path):
            if (row["panel"], row["x_metric"], row["y_metric"]) != (
                "descriptive", "cmi_yhat_z_given_y", "mi_yhat_y"
            ):
                continue
            method = tasks[row["dataset"]][row["policy"]].get(row["method"])
            if method is not None:
                # Each dot is a trained parameter setting, averaged over five splits.
                method["candidates"].append([float(row[key]) for key in ("x_mean", "y_mean", "lambda")])

    scores = {}
    for row in read_rows(RESULTS / "rr9t3_paper_cmi/score_distribution_check.csv"):
        # The paper's score table displays the swept methods and the soft ExpGrad mixture.
        if row["policy"] != "randomized" or row["method"].startswith("ERM-"):
            continue
        scores.setdefault(row["dataset"], {})[row["method"]] = [
            float(row[key]) / 1000 for key in ("soft_cmi", "binned_cmi_corrected")
        ]
    return {"tasks": tasks, "scores": scores}


if __name__ == "__main__":
    destination = ROOT / "docs/results.json"
    destination.write_text(json.dumps(build(), separators=(",", ":"), allow_nan=False) + "\n")
