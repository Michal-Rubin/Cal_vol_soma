"""New panel: floor vs CS rate by state (S5 D) restricted to the same 44 recordings as S5 B/C. Read-only inputs; writes new files only."""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BASE = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_z_relaxed"
OUT = BASE + "/claims_figure_v3/review_stats"; os.makedirs(OUT, exist_ok=True)
INK, MUTED = "#222222", "#8c8c8c"; SC = {"anst": "#0072B2", "awake": "#009E73", "motor": "#E69F00"}
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "svg.fonttype": "none", "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK})
win = pd.read_csv(BASE + "/part1_CS_rate_for_sustained_calcium/1C_4s_windows.csv"); win["rec"] = win.cid + "|" + win.cell_state
def nn(t0):
    n, last = 0, -np.inf
    for t in np.sort(np.asarray(t0)):
        if t >= last + 4.0: n += 1; last = t
    return n
low = win[win.cs_rate < 0.5].groupby("rec").t0.apply(nn); keep = set(low[low >= 2].index)
B = set(pd.read_csv(BASE + "/sustain_regime/per_CS_detectability.csv").rec)
use = keep & B; print("recordings:", len(keep), "->", len(use))
w = win[win.rec.isin(use)].copy(); EDGES = [0, .25, .5, 1, 1.5, 20]; w["bin"] = pd.cut(w.cs_rate, EDGES, include_lowest=True)
g = w.groupby(["rec", "cell_state", "bin"], observed=True).agg(r=("cs_rate", "mean"), f=("floor_z", "mean")).reset_index()
mm = 1 / 25.4; fig = plt.figure(figsize=(54 * mm, 50 * mm)); ax = fig.add_axes([15 / 54, 1 - 40 / 50, 30 / 54, 30 / 50])
rows = []
for st in ["anst", "awake", "motor"]:
    xs, ys, es = [], [], []
    for b, gg in g[g.cell_state == st].groupby("bin", observed=True):
        if len(gg) >= 3: xs.append(gg.r.mean()); ys.append(gg.f.mean()); es.append(gg.f.sem()); rows.append(dict(state=st, bin=str(b), n_rec=len(gg), rate=xs[-1], floor=ys[-1], sem=es[-1]))
    ax.errorbar(xs, ys, es, color=SC[st], marker="o", ms=2, lw=0.8, capsize=1, label=st)
nb = g.groupby("bin", observed=True).rec.nunique()
ax.set_xlabel("CS rate (Hz, 4-s windows)"); ax.set_ylabel("Calcium floor (z)"); ax.set_title("Floor vs CS rate")
ax.text(0.97, 0.04, "recordings per bin\n" + "/".join(str(v) for v in nb.values), transform=ax.transAxes, ha="right", va="bottom", linespacing=1.1)
ax.legend(frameon=False, handletextpad=0.1, borderpad=0.1, loc="upper left")
fig.savefig(OUT + "/S5_D_floor_vs_CSrate_same44.svg"); pd.DataFrame(rows).to_csv(OUT + "/S5_D_same44_points.csv", index=False)
print("bins:", nb.tolist(), "n =", w.rec.nunique(), "-> ", OUT)
