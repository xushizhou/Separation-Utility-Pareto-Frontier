"""Rerun the complete-case ACS gradient-normalization experiment from Appendix D.6."""

from pathlib import Path

from paperrepro import _orig_acs as experiment
from paperrepro._orig_acs_loader_small import build_acs_occ_folds


def main():
    *folds, metadata = build_acs_occ_folds()
    experiment.N_CLASSES = metadata["n_classes"]
    experiment.N_GROUPS = metadata["n_groups"]
    results = experiment.run_cmi_loss_ablation(
        *folds, LAMDAS=(0.0, 0.25, 0.5, 0.75, 1.0), seed=42,
        epochs=60, batch_size=2048, lr=1e-3, cmi_scale_raw=1.0,
    )

    output = Path(__file__).resolve().parents[2] / "results" / "gradient_normalization"
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "fold_results.csv", index=False)
    for metric, name, title in (
        ("mi_yhat_y", "ACS_mi_gradnorm.pdf", "CMI loss ablation: raw vs gradient-normalized"),
        ("auroc", "ACS_roc_gradnorm.pdf", r"CMI loss ablation: AUROC vs $I(U;Z\mid Y)$"),
    ):
        experiment.plot_pareto_gridlines(
            results, x_col="cmi_yhat_z_given_y", y_col=metric, title=title, save_path=output / name,
        )
    print(f"Wrote fold results and both panels to {output}")


if __name__ == "__main__":
    main()
