"""Fig. S2 panels A-F from the raw data (no model predictions): calcium-FR correlation vs event rates (A-C) and event rates vs mean FR (D-F).
Pyr cells, v9 spike detection (the same 51 cells/values as Fig. 6). Correlation = calcium vs true FR with the cell's own optimal lag
(pearson_corr_calcium_vs_true_fr, as in the 'calcium lag only' panels). One row per cell from the v9 model-compare table (model-independent columns).
Read-only on data. Output: SST_Pyr_comparison_outputs/sigmaCal0.05_sigmaFR0.05/figS2_fr_sd_vs_mean/ (one SVG per panel)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import linregress
SRC = Path(r"z:\Adam-Lab-Shared\Data\Michal_Rubin\code\cal_vol_soma\SST_Pyr_comparison_outputs\sigmaCal0.05_sigmaFR0.05")
OUT = SRC / "figS2_fr_sd_vs_mean"; OUT.mkdir(exist_ok=True)
b = pd.read_csv(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\model_compare\allC\v9\model_compare\bias_metrics_model_compare.csv")
d = b[b.model == "suite2p"].drop_duplicates("cell_path")          # the 51 Fig. 6 cells; these columns do not depend on the model
F = pd.read_csv(SRC / "all_cell_metrics.csv"); F = F[F.cell_type == "Pyr"]
n = lambda s: s.astype(str).str.replace("/", "\\").str.rstrip("\\").str.lower()
assert set(n(d.cell_path)) == set(n(F.folder)), "cell sets differ"
COLOR = "#d62728"   # pyramidal colour (as in Fig. 6)
SPEC = [("A", "corr_vs_complex_event_rate", "complex_event_rate_hz", "Complex event rate (Hz)", "pearson_corr_calcium_vs_true_fr", "Correlation (r)"),
        ("B", "corr_vs_simple_burst_event_rate", "simple_burst_event_rate_hz", "Simple burst event rate (Hz)", "pearson_corr_calcium_vs_true_fr", "Correlation (r)"),
        ("C", "corr_vs_single_spike_simple_event_rate", "simple_single_event_rate_hz", "Single-spike simple event rate (Hz)", "pearson_corr_calcium_vs_true_fr", "Correlation (r)"),
        ("D", "complex_event_rate_vs_mean_fr", "mean_true_fr_hz", "Mean FR (Hz)", "complex_event_rate_hz", "Complex event rate (Hz)"),
        ("E", "simple_burst_event_rate_vs_mean_fr", "mean_true_fr_hz", "Mean FR (Hz)", "simple_burst_event_rate_hz", "Simple burst event rate (Hz)"),
        ("F", "single_spike_event_rate_vs_mean_fr", "mean_true_fr_hz", "Mean FR (Hz)", "simple_single_event_rate_hz", "Single-spike event rate (Hz)")]
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "svg.fonttype": "none", "pdf.fonttype": 42})
PX = 227.0   # 6 x 6 cm, same layout as the Fig. 6 panels
rows = []
for L, name, xc, xl, yc, yl in SPEC:
    s = d[[xc, yc]].dropna(); f = linregress(s[xc], s[yc])
    rows.append({"panel": L, "x": xc, "y": yc, "n_cells": len(s), "pearson_r": f.rvalue, "pearson_p": f.pvalue, "slope": f.slope, "intercept": f.intercept})
    fig = plt.figure(figsize=(6 / 2.54, 6 / 2.54)); ax = fig.add_axes([34 / PX, 30 / PX, 1 - 39 / PX, 1 - 34 / PX])
    ax.scatter(s[xc], s[yc], s=5, color=COLOR, lw=0, alpha=.8)
    xx = np.array([s[xc].min(), s[xc].max()]); ax.plot(xx, f.intercept + f.slope * xx, color=COLOR, lw=0.6)
    up_right = f.slope < 0
    ax.text(0.97 if up_right else 0.03, 0.97, f"r = {f.rvalue:.2f}\np = {f.pvalue:.2g}", transform=ax.transAxes, va="top", ha="right" if up_right else "left", fontsize=6)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    for e in ("svg", "pdf", "png"): fig.savefig(OUT / f"figS2_{L}_{name}.{e}", dpi=600)
    plt.close(fig)
pd.DataFrame(rows).to_csv(OUT / "figS2_panels_AF_stats.csv", index=False)
d[["cell_path", "pearson_corr_calcium_vs_true_fr", "mean_true_fr_hz", "complex_event_rate_hz", "simple_burst_event_rate_hz", "simple_single_event_rate_hz"]].to_csv(OUT / "figS2_panels_AF_points.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
