"""Fig. S2: FR SD vs mean FR, pyramidal cells (same 51 cells / same values as Fig. 6A,B: all_cell_metrics.csv). Read-only on data.
Output: SST_Pyr_comparison_outputs/sigmaCal0.05_sigmaFR0.05/figS2_fr_sd_vs_mean/"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import linregress, spearmanr
SRC = Path(r"z:\Adam-Lab-Shared\Data\Michal_Rubin\code\cal_vol_soma\SST_Pyr_comparison_outputs\sigmaCal0.05_sigmaFR0.05")
OUT = SRC / "figS2_fr_sd_vs_mean"; OUT.mkdir(exist_ok=True)
d = pd.read_csv(SRC / "all_cell_metrics.csv"); d = d[d.cell_type == "Pyr"]
f = linregress(d.mean_fr, d.std_fr); rho = spearmanr(d.mean_fr, d.std_fr)[0]
pd.DataFrame([{"n_cells": len(d), "pearson_r": f.rvalue, "pearson_p": f.pvalue, "spearman_rho": rho, "slope": f.slope, "intercept": f.intercept}]
             ).to_csv(OUT / "pyr_fr_sd_vs_mean_stats.csv", index=False)
d[["folder", "mean_fr", "std_fr"]].to_csv(OUT / "pyr_fr_sd_vs_mean_points.csv", index=False)
RED = "#d62728"
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "svg.fonttype": "none", "pdf.fonttype": 42})
PX = 227.0   # same 6 x 6 cm layout as the Fig. 6 panels
fig = plt.figure(figsize=(6 / 2.54, 6 / 2.54)); ax = fig.add_axes([34 / PX, 30 / PX, 1 - 39 / PX, 1 - 34 / PX])
ax.scatter(d.mean_fr, d.std_fr, s=5, color=RED, lw=0, alpha=.8)
xx = np.array([d.mean_fr.min(), d.mean_fr.max()]); ax.plot(xx, f.intercept + f.slope * xx, color=RED, lw=0.6)
ax.text(0.03, 0.97, f"r = {f.rvalue:.2f}, p = {f.pvalue:.1e}\nn = {len(d)} cells", transform=ax.transAxes, va="top", fontsize=6)
ax.set_xlabel("Mean FR (Hz)"); ax.set_ylabel("FR SD (Hz)")
for e in ("svg", "pdf", "png"): fig.savefig(OUT / f"figS2_pyr_fr_sd_vs_mean.{e}", dpi=600)
print(len(d), f.rvalue, f.pvalue, rho)
