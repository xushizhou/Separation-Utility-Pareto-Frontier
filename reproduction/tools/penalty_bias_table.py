"""LaTeX table from results/rr9t_cmi_batch_ablation/summary/penalty_bias.csv (tools/check_penalty_bias.py)."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "results" / "rr9t_cmi_batch_ablation" / "summary"
d = pd.read_csv(S / "penalty_bias.csv")
d["lambda"] = d["lambda"].fillna(-1)
t = d.groupby(["method", "lambda", "m"])[["I_pop", "b", "b_over_m", "bias", "exp_empty_cells"]].mean().reset_index()
names = [("ERM-Deep ([Z|X])", -1, r"ERM ($(X,Z)$), $\lambda=0$ (start of every run)"),
         ("CMI [minibatch 2,048, paper]", 0.3, r"CMI, 2{,}048-row penalty, $\lambda=0.3$"),
         ("CMI [penalty on 32,768 rows, rescaled]", 0.45, r"CMI, 32{,}768-row penalty, $\lambda=0.45$ (selected)"),
         ("FR-Train", 0.9, r"FR-Train-style, $\lambda=0.9$")]
lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{$m=2{,}048$} & \multicolumn{2}{c}{$m=32{,}768$} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Frozen candidate & $I$ ($10^{-3}$) & $b$ & bias ($10^{-3}$) & bias$/(b/m)$ & bias ($10^{-3}$) & bias$/(b/m)$ \\",
         r"\midrule"]
for m, lam, lab in names:
    r2 = t[(t.method == m) & (abs(t["lambda"] - lam) < 1e-9) & (t.m == 2048)].iloc[0]
    r3 = t[(t.method == m) & (abs(t["lambda"] - lam) < 1e-9) & (t.m == 32768)].iloc[0]
    lines.append(f"{lab} & {1e3*r2.I_pop:.2f} & {r2.b:.1f} & {1e3*r2.bias:.2f} & {r2.bias/r2.b_over_m:.2f} & "
                 f"{1e3*r3.bias:.2f} & {r3.bias/r3.b_over_m:.2f} \\\\")
e2 = t[t.m == 2048].exp_empty_cells.mean(); e3 = t[t.m == 32768].exp_empty_cells.mean()
lines += [r"\midrule", f"Expected empty label--group cells per batch & & & \\multicolumn{{2}}{{c}}{{{e2:.0f} of 163}} & "
          f"\\multicolumn{{2}}{{c}}{{{e3:.0f} of 163}} \\\\", r"\bottomrule", r"\end{tabular}", ""]
(S / "penalty_bias_table.tex").write_text("\n".join(lines))
print("\n".join(lines))
