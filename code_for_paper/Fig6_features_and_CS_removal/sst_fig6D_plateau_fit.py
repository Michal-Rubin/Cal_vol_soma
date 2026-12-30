"""Fig 6D: calcium-FR correlation vs CV ISI. SST: linear vs saturating (plateau) fit. Read-only on data.
Data: all_cell_metrics.csv (82 SST cells; 51 Pyr cells (all cells, as the original panel), shown for reference, not fitted here).
Models (SST only): linear a+bx ; exponential plateau y0+A(1-exp(-(x-xmin)/tau)) ; Michaelis-Menten y0+A*x/(K+x) (3 params each).
Comparison: AIC (Gaussian LS), leave-one-out CV RMSE, bootstrap over cells of dAIC (linear - plateau); sensitivity without CV ISI>4.
Output: SST_Pyr_comparison_outputs/sigmaCal0.05_sigmaFR0.05/fig6D_plateau_fit/"""
from pathlib import Path
import warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
warnings.filterwarnings("ignore")
SRC = Path(r"z:\Adam-Lab-Shared\Data\Michal_Rubin\code\cal_vol_soma\SST_Pyr_comparison_outputs\sigmaCal0.05_sigmaFR0.05")
OUT = SRC / "fig6D_plateau_fit"; OUT.mkdir(exist_ok=True)
d = pd.read_csv(SRC / "all_cell_metrics.csv")
sst, pyr = d[d.cell_type == "SST"], d[d.cell_type == "Pyr"]
x0 = sst.cv_isi.min()

lin = lambda x, a, b: a + b * x
expo = lambda x, y0, A, tau: y0 + A * (1 - np.exp(-(x - x0) / tau))
mm = lambda x, y0, A, K: y0 + A * x / (K + x)
FUN = {"linear": (lin, [0, 0], None), "exp_plateau": (expo, [0.2, 0.6, 1.0], ([-2, 0, 0.05], [2, 3, 20])),
       "michaelis_menten": (mm, [0.0, 1.0, 1.0], ([-2, 0, 0.01], [2, 5, 50]))}

def fit(name, x, y):
    f, p0, bd = FUN[name]
    try:
        p, _ = curve_fit(f, x, y, p0=p0, bounds=bd if bd else (-np.inf, np.inf), maxfev=20000)
        return p
    except Exception:
        return None

def aic(name, x, y, p):
    rss = np.sum((y - FUN[name][0](x, *p)) ** 2); n = len(y)
    return n * np.log(rss / n) + 2 * (len(p) + 1)

def loo(name, x, y):
    err = []
    for i in range(len(x)):
        m = np.arange(len(x)) != i; p = fit(name, x[m], y[m])
        err.append(np.nan if p is None else y[i] - FUN[name][0](x[i], *p))
    return np.sqrt(np.nanmean(np.square(err)))

def table(x, y, label):
    rows = []
    for nm in FUN:
        p = fit(nm, x, y); r2 = 1 - np.sum((y - FUN[nm][0](x, *p)) ** 2) / np.sum((y - y.mean()) ** 2)
        rows.append({"subset": label, "model": nm, "n": len(x), "k_params": len(p), "R2": r2, "AIC": aic(nm, x, y, p),
                     "LOO_RMSE": loo(nm, x, y), "params": np.round(p, 3).tolist()})
    t = pd.DataFrame(rows); t["dAIC_vs_linear"] = t.AIC - t.loc[t.model == "linear", "AIC"].iloc[0]; return t

x, y = sst.cv_isi.to_numpy(), sst.correlation.to_numpy()
res = pd.concat([table(x, y, "all SST"), table(x[x <= 4], y[x <= 4], "SST, CV ISI <= 4")])
# bootstrap over cells: dAIC (linear - plateau) and plateau level
rng = np.random.default_rng(0); db, plat = {k: [] for k in ("exp_plateau", "michaelis_menten")}, []
for _ in range(2000):
    i = rng.integers(0, len(x), len(x)); xb, yb = x[i], y[i]; pl = fit("linear", xb, yb)
    for nm in db:
        p = fit(nm, xb, yb)
        db[nm].append(np.nan if (p is None or pl is None) else aic("linear", xb, yb, pl) - aic(nm, xb, yb, p))
    pe = fit("exp_plateau", xb, yb); plat.append(np.nan if pe is None else pe[0] + pe[1])
boot = {nm: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5), np.nanmean(np.array(v) > 0)) for nm, v in db.items()}
pe = fit("exp_plateau", x, y)
res.to_csv(OUT / "fit_comparison.csv", index=False)
pd.DataFrame([{"model": nm, "dAIC_linear_minus_model_CI_lo": lo, "CI_hi": hi, "frac_boot_model_better": fr} for nm, (lo, hi, fr) in boot.items()]
             ).assign(exp_plateau_level=pe[0] + pe[1], plateau_CI_lo=np.nanpercentile(plat, 2.5), plateau_CI_hi=np.nanpercentile(plat, 97.5),
                      tau=pe[2]).to_csv(OUT / "bootstrap_summary.csv", index=False)
pd.set_option("display.width", 250); print(res.round(3).to_string(index=False)); print(boot, pe, np.nanpercentile(plat, [2.5, 97.5]))

# ---- figure: same layout as the original 6 cm x 6 cm subplot (plotly): margins t4 b30 l34 r5 px of 227, y -0.45..0.9 dtick 0.2,
# marker 3 px opacity .8, fit lines 0.8 px, colours #1f77b4 / #d62728, no legend/title; Pyr (red) linear fit as in the original ----
from scipy.stats import linregress
BLUE, RED, INK = "#1f77b4", "#d62728", "#222222"
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "svg.fonttype": "none", "pdf.fonttype": 42})
PX = 227.0
fig = plt.figure(figsize=(6 / 2.54, 6 / 2.54))
ax = fig.add_axes([34 / PX, 30 / PX, 1 - 39 / PX, 1 - 34 / PX])
for dd, c, z in ((sst, BLUE, 2), (pyr, RED, 3)):   # Pyr drawn above SST
    ax.scatter(dd.cv_isi, dd.correlation, s=5, color=c, lw=0, alpha=.8, zorder=z)
for dd, c, z in ((sst, BLUE, 2.5), (pyr, RED, 3.5)):
    f = linregress(dd.cv_isi, dd.correlation); xx = np.array([dd.cv_isi.min(), dd.cv_isi.max()])
    ax.plot(xx, f.intercept + f.slope * xx, color=c, lw=0.6, zorder=z)
xs = np.linspace(x.min(), x.max(), 200)
ax.plot(xs, expo(xs, *pe), color=BLUE, lw=0.8, ls=(0, (3, 2)), zorder=2.5)   # NEW: SST saturating (plateau) fit, dashed blue
ax.set_xlim(0.5, 5.0); ax.set_ylim(-0.45, 0.9); ax.set_xticks([1, 2, 3, 4, 5]); ax.set_yticks(np.arange(-0.4, 0.81, 0.2))
ax.set_xlabel("CV ISI")
for e in ("svg", "pdf", "png"): fig.savefig(OUT / f"fig6D_cvisi_plateau.{e}", dpi=600)
