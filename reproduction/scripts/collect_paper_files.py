#!/usr/bin/env python3
"""Copy the generated figures and tables into paper_files/ under the file names the manuscript includes.

    python scripts/collect_paper_files.py

paper_files/revisions/<Dataset>_{mi_rand,mi_det,sel_rand,sel_det,acc_rand,roc_rand,shared_legend}.pdf
                                              Figures 1-5 (Bank, CelebA, Adult, COMPAS, ACSOccupation-Large) and the
                                              complete-case ACSOccupation figure in Appendix D.5
paper_files/revisions/<Dataset>_selected.tex  compact operating-point tables (Appendix D.4)
paper_files/revisions/selected_bias.tex       leading-bias diagnostics (Appendix D.4)
paper_files/revisions/rate_check.tex          resampling check of Proposition 3.1 (Appendix D.4)
paper_files/revisions/penalty_bias_table.tex  error of the CMI penalty at the training batch size (Appendix D.6)
paper_files/revisions/all_methods_sampling_*  sampling ablation figure and table (Appendix D.6)
paper_files/appendix/                         adaptation vs closer-to-original versions (Appendix D.7)
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MF = ROOT / "results" / "manuscript_figures"
OUT = ROOT / "paper_files"
DATASETS = ["Adult", "COMPAS", "Bank", "CelebA", "ACS", "ACS_large"]
PANELS = ["mi_rand", "mi_det", "sel_rand", "sel_det", "acc_rand", "roc_rand", "shared_legend"]

pairs = []
for d in DATASETS:
    pairs += [(MF / "main" / f"{d}_{p}.pdf", OUT / "revisions" / f"{d}_{p}.pdf") for p in PANELS]
    pairs.append((MF / "rr9t3_paper_cmi" / "main_tables" / f"{d}_selected.tex", OUT / "revisions" / f"{d}_selected.tex"))
pairs += [
    (MF / "rr9t3_paper_cmi" / "selected_bias.tex", OUT / "revisions" / "selected_bias.tex"),
    (MF / "rr9t3_paper_cmi" / "rate_check" / "rate_check.tex", OUT / "revisions" / "rate_check.tex"),
    (ROOT / "results/rr9t_cmi_batch_ablation/summary/penalty_bias_table.tex", OUT / "revisions" / "penalty_bias_table.tex"),
    (ROOT / "results/rr9t_baseline_batch_ablation/summary/all_methods_sampling_table.tex",
     OUT / "revisions" / "all_methods_sampling_table.tex"),
    (ROOT / "results/rr9t_baseline_batch_ablation/summary/all_methods_sampling_frontiers.pdf",
     OUT / "revisions" / "all_methods_sampling_frontiers.pdf"),
    (MF / "latex" / "version_choice_table.tex", OUT / "appendix" / "version_choice_table.tex"),
]
pairs += [(p, OUT / "appendix" / p.name) for p in sorted((MF / "appendix").glob("*_versions_mi_*.pdf"))]
missing = [str(s.relative_to(ROOT)) for s, _ in pairs if not s.exists()]
for s, d in pairs:
    if s.exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
print(f"copied {len(pairs) - len(missing)} files to {OUT.relative_to(ROOT)}/")
if missing:
    raise SystemExit("Missing manuscript files:\n  " + "\n  ".join(missing))
