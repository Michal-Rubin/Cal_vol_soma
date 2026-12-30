# Cleaned export of CS_claims_figure_v3.ipynb (code cells [0, 1, 2, 3, 4, 5]; outputs stripped). Original notebook unchanged.
# FigS5_CS_rate_and_calcium

# %% ---- CS_claims_figure_v3 cell 0 ----
import os, sys, pickle, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
warnings.filterwarnings("ignore")

ROOT = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr"
BASE = ROOT + "/cs_calcium_sustain_z_relaxed"            # relaxed kernel rule, pyr_event_cal3 z
P1 = BASE + "/part1_CS_rate_for_sustained_calcium"; P2 = BASE + "/part2_motor_rest_transitions"
SRC = BASE + "/claims_figure"                          # saved analysis from the first version
V2 = BASE + "/claims_figure_v2"; SR = BASE + "/sustain_regime"
OUT = BASE + "/claims_figure_v3"; os.makedirs(OUT + "/panels", exist_ok=True)
LL = pickle.load(open(V2 + '/leadlag.pkl', 'rb'))
SIGC = pd.read_csv(SR + '/curves_sigma.csv'); RQ = pd.read_csv(SR + '/required_rates_sigma.csv').set_index('criterion').rate_hz
JM = pd.read_csv(SR + '/joint_model_per_recording.csv'); MS = pd.read_csv(SR + '/matched_strata_per_recording.csv')
EXAMPLE = ("rugc42__fov7__cell0", "motor")            # change here; see candidates_example_cells.png
LOW_MAX, MIN_LOW, WIN_S = 0.5, 2, 4.0                    # recordings need >= 2 NON-overlapping windows with CS rate < 0.5 Hz

CS_COL, SS_COL = "#d62728", "#222222"
STATE_COL = {"anst": "#0072B2", "awake": "#009E73", "motor": "#E69F00"}
TCOL = {"offset": "#009E73", "onset": "#E69F00"}
INK, MUTED, GRID_C = "#222222", "#8c8c8c", "#bdbdbd"
STYLE = dict({
    "font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "svg.fonttype": "none", "pdf.fonttype": 42, "lines.linewidth": 0.9, "axes.edgecolor": INK, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
plt.rcParams.update(STYLE)
mm = 1 / 25.4

# %% ---- CS_claims_figure_v3 cell 1 ----
win = pd.read_csv(P1 + "/1C_4s_windows.csv"); win["rec"] = win.cid + "|" + win.cell_state
kern = pd.read_csv(P1 + "/1B_kernel_per_cell.csv")
modelwin = pd.read_csv(P1 + "/1B_model_vs_observed_windows.csv")
trans = pd.read_csv(P2 + "/2_transitions.csv"); mlm = pd.read_csv(P2 + "/2_prepost_mixedlm.csv"); ctrl = pd.read_csv(P2 + "/2_random_control.csv")
WIL = {}   # Wilcoxon signed-rank on the per-recording mean change (post - pre), one value per recording, per transition kind
for _kd in ("offset", "onset"):
    for _c in ("cs", "floor", "ss"):
        _x = trans[trans.kind == _kd].groupby("cid")[_c + "_delta"].mean().dropna(); WIL[f"{_kd}_{_c}"] = (stats.wilcoxon(_x).pvalue, len(_x), float(_x.mean()), int((_x > 0).sum()))
Dd = pickle.load(open(SRC + "/claims_data.pkl", "rb"))
EX, STORE, GRID, BIN, PRE, POST = Dd["examples"], Dd["store"], Dd["GRID"], Dd["BIN"], Dd["PRE_WIN"], Dd["POST_WIN"]
MOT = pickle.load(open(SRC + "/motor_cells/motor_cells_data.pkl", "rb"))     # all 8 motor recordings, masked identically
kc = np.load(BASE + "/summary_figure/kernel_traces_cache_z_relaxed.npz", allow_pickle=True); K_TT, K_STA = kc["tt"][0], kc["sta"]
PERM = pickle.load(open(SRC + "/transition_permutation.pkl", "rb")); PSALL = PERM["summary"]
PS = PSALL[PSALL.scheme == "by_animal"].set_index("statistic"); PNULL = PERM["nulls"]["by_animal"]   # label-shift permutation test, one shift per animal (main)
def fmtp(p): return "p < 0.0001" if p < 1e-4 else (f"p = {p:.4f}" if p < 0.001 else f"p = {p:.3f}")

def n_nonoverlap(t0):
    n, last = 0, -np.inf
    for t in np.sort(np.asarray(t0)):
        if t >= last + WIN_S: n += 1; last = t
    return n
_n = win[win.cs_rate < LOW_MAX].groupby("rec").t0.apply(n_nonoverlap)
KEEP = set(_n[_n >= MIN_LOW].index); N_ALL = win.rec.nunique()
win = win[win.rec.isin(KEEP)].copy()
print(f"{len(KEEP)} of {N_ALL} recordings kept; transitions {len(trans)}; kernel cells {len(K_STA)}")

# %% ---- CS_claims_figure_v3 cell 2 ----
# ---------------- panel functions ----------------
def high_intervals(cs_t, T, win_s=4.0, step=0.5, thr=1.5):
    ts = np.arange(0, T - win_s + 1e-9, step)
    raw = [(t, t + win_s) for t in ts if np.sum((cs_t >= t) & (cs_t < t + win_s)) / win_s >= thr]
    iv = []
    for a0, a1 in raw:                      # union of overlapping windows
        if iv and a0 <= iv[-1][1]: iv[-1] = (iv[-1][0], max(iv[-1][1], a1))
        else: iv.append((a0, a1))
    return iv

def trace_panel(ax, e, legend=True):
    """A: z-calcium + floor + CS ticks + motor bar for one recording (parent axes is only a frame)."""
    ax.axis("off")
    cal = ax.inset_axes([0, 0.42, 1, 0.58]); cs = ax.inset_axes([0, 0.26, 1, 0.12], sharex=cal); mo = ax.inset_axes([0, 0.15, 1, 0.06], sharex=cal)
    t = np.arange(e["cal_z"].size) / e["cal_sr"]; T = e["T"]
    for a0, a1 in high_intervals(e["cs_t"], T): cal.axvspan(a0, a1, color=CS_COL, alpha=0.10, lw=0)
    cal.plot(t, e["cal_z"], color="#9a9a9a", lw=0.4, label="calcium"); cal.plot(t, e["floor_z"], color=INK, lw=1.0, label="floor")
    cal.axhline(0, color=MUTED, lw=0.4, ls=":"); cal.set_ylabel("Calcium (z)"); cal.set_xlim(0, T)
    lo, hi = np.nanpercentile(e["cal_z"], [0.5, 99.8]); cal.set_ylim(lo, hi + 0.30 * (hi - lo)); cal.tick_params(labelbottom=False)
    if legend: cal.legend(loc="upper left", ncol=2, frameon=False, handlelength=1.2, columnspacing=1.0, borderpad=0.1)
    cs.vlines(e["cs_t"], 0, 1, color=CS_COL, lw=0.5); cs.set_ylim(0, 1); cs.set_yticks([]); cs.tick_params(labelbottom=False, length=0)
    for s in ("left", "bottom"): cs.spines[s].set_visible(False)
    cs.text(-0.012, 0.5, "CS", transform=cs.transAxes, ha="right", va="center", color=CS_COL)
    mb = e.get("motor_masked", e["motor_bin"])
    if mb is not None and np.size(mb) > 0:
        tv = np.arange(np.size(mb)) / e["vol_sr"]; mo.fill_between(tv, 0, 1, where=np.nan_to_num(np.asarray(mb, float)) > 0, color="#E69F00", lw=0, step="mid")
    if "vol_valid" in e:       # masked stretches (voltage mask = calcium mask): hatched in every row; trace and motor bar are blank there
        vv = np.asarray(e["vol_valid"], bool); d_ = np.diff(np.r_[0, (~vv).astype(int), 0])
        for a0, a1 in zip(np.flatnonzero(d_ == 1), np.flatnonzero(d_ == -1)):
            for a_ in (cal, cs, mo): a_.axvspan(a0 / e["vol_sr"], a1 / e["vol_sr"], facecolor="#cfcfcf", edgecolor="#8c8c8c", hatch="////", lw=0, alpha=0.6, zorder=0.5)
    mo.set_ylim(0, 1); mo.set_yticks([]); mo.spines["left"].set_visible(False); mo.set_xlabel("Time (s)")
    mo.text(-0.012, 0.5, "motor", transform=mo.transAxes, ha="right", va="center", color="#E69F00")
    return cal

def pA(ax): trace_panel(ax, MOT[EXAMPLE[0]])

def pB(ax):   # single-CS kernel
    for s in K_STA: ax.plot(K_TT, s, color=GRID_C, lw=0.4)
    mu, se = np.nanmean(K_STA, 0), np.nanstd(K_STA, 0) / np.sqrt(len(K_STA))
    ax.fill_between(K_TT, mu - se, mu + se, color=CS_COL, alpha=0.25, lw=0); ax.plot(K_TT, mu, color=CS_COL, lw=1.0)
    ax.axhline(0, color=MUTED, lw=0.4, ls=":"); ax.axvline(0, color=MUTED, lw=0.4, ls=":")
    ax.set_xlabel("Time from isolated CS (s)"); ax.set_ylabel("Calcium (z)"); ax.set_title("Single-CS kernel")
    ax.text(0.97, 0.95, f"n = {len(K_STA)} cells", transform=ax.transAxes, ha="right", va="top")

EDGES = [0, .25, .5, 1, 1.5, 20]
def pEstate(ax):   # floor vs CS rate by state (unit = recording)
    w = win.copy(); w["bin"] = pd.cut(w.cs_rate, EDGES, include_lowest=True)
    g = w.groupby(["rec", "cell_state", "bin"], observed=True).agg(r=("cs_rate", "mean"), f=("floor_z", "mean")).reset_index()
    for st in ["anst", "awake", "motor"]:
        xs, ys, es = [], [], []
        for b, gg in g[g.cell_state == st].groupby("bin", observed=True):
            if len(gg) >= 3: xs.append(gg.r.mean()); ys.append(gg.f.mean()); es.append(gg.f.sem())
        ax.errorbar(xs, ys, es, color=STATE_COL[st], marker="o", ms=2, lw=0.8, capsize=1, label=st)
    nb = g.groupby("bin", observed=True).rec.nunique()
    ax.set_xlabel("CS rate (Hz, 4-s windows)"); ax.set_ylabel("Calcium floor (z)"); ax.set_title("Floor vs CS rate")
    ax.text(0.97, 0.04, "recordings per bin\n" + "/".join(str(v) for v in nb.values), transform=ax.transAxes, ha="right", va="bottom", linespacing=1.1)
    ax.legend(frameon=False, handletextpad=0.1, borderpad=0.1, loc="upper left")

def _quintiles(col, other):
    out = []
    for rec, g in win.groupby("rec"):
        if g[col].nunique() < 3 or g[other].nunique() < 3: continue
        A = np.c_[np.ones(len(g)), g[other].values]
        res = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
        x = pd.Series(res(g[col].values.astype(float)), index=g.index); y = pd.Series(res(g.floor_z.values), index=g.index)
        q = np.minimum(np.ceil(x.rank(method="average", pct=True) * 5) - 1, 4).astype(int)
        out.append(y.groupby(q).mean().reindex(range(5)).rename(rec))
    return pd.concat(out, axis=1).T

def pD(ax):   # within-cell, each rate with the other one removed
    for col, other, c, lab, dx in [("cs_rate", "ss_rate", CS_COL, "CS", -0.05), ("ss_rate", "cs_rate", SS_COL, "simple spikes", 0.05)]:
        Q = _quintiles(col, other); ax.errorbar(np.arange(1, 6) + dx, Q.mean(), Q.sem(), color=c, marker="o", ms=2.5, lw=0.9, capsize=1.2, label=lab)
    ax.axhline(0, color=MUTED, lw=0.4, ls=":"); ax.set_xticks(range(1, 6))
    ax.set_xlabel("Rate quintile within the cell (5 = highest)"); ax.set_ylabel("Floor, other rate removed (z)")
    ax.set_title("CS vs simple spikes"); ax.legend(frameon=False, handletextpad=0.3, borderpad=0.1, loc="upper left")

MED = [-0.001, .25, .5, .75, 1, 3]
def _model_centered():
    m = modelwin.copy()
    for c in ["obs_z", "pred_z", "cs_rate"]: m[c + "_c"] = m[c] - m.groupby("cid")[c].transform("mean")
    return m
def pHsum(ax):   # observed vs linear-summation prediction (change relative to each cell's mean)
    m = _model_centered(); m["bin"] = pd.cut(m.cs_rate, MED)
    g = m.groupby(["cid", "bin"], observed=True).agg(x=("cs_rate", "mean"), o=("obs_z_c", "mean"), p=("pred_z_c", "mean")).reset_index()
    so, sp = stats.linregress(m.cs_rate_c, m.obs_z_c).slope, stats.linregress(m.cs_rate_c, m.pred_z_c).slope
    a = g.groupby("bin", observed=True)
    x = a.x.mean(); ax.errorbar(x, a.o.mean(), a.o.sem(), color=CS_COL, marker="o", ms=2.5, lw=0.9, capsize=1.2, label="observed")
    ax.errorbar(x, a.p.mean(), a.p.sem(), color=MUTED, marker="s", ms=2.2, lw=0.9, capsize=1.2, ls="--", label="linear-sum model")
    ax.axhline(0, color=MUTED, lw=0.4, ls=":"); ax.set_xlabel("CS rate (Hz, 4-s windows)"); ax.set_ylabel("Floor vs cell mean (z)")
    ax.set_title("Summation test"); ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.3); ax.legend(frameon=False, handletextpad=0.3, borderpad=0.1, loc="upper left")
    ax.text(0.97, 0.05, f"slope: {so:.2f} vs {sp:.2f} z/Hz", transform=ax.transAxes, ha="right", va="bottom")

def _kind_arrays(kind):
    by = {}
    for s in STORE:
        if s["kind"] == kind: by.setdefault(s["cid"], []).append(s)
    return {k: np.array([np.nanmean(np.vstack([s[k] for s in v]), 0) for v in by.values()]) for k in ("cs", "floor")}, len(by)

def _avg_panel(ax, kind, title):
    A, ncell = _kind_arrays(kind); tc = GRID + BIN / 2
    ax.axis("off"); top = ax.inset_axes([0, 0.58, 1, 0.42]); bot = ax.inset_axes([0, 0.0, 1, 0.42], sharex=top)
    for a, key, c, lab in [(top, "cs", CS_COL, "CS rate (Hz)"), (bot, "floor", INK, "Floor (z)")]:
        X = A[key]; mu, se = np.nanmean(X, 0), np.nanstd(X, 0) / np.sqrt(np.sum(np.isfinite(X), 0).clip(1))
        for w_ in (PRE, POST): a.axvspan(w_[0], w_[1], color=MUTED, alpha=0.12, lw=0)
        a.fill_between(tc, mu - se, mu + se, color=c, alpha=0.25, lw=0); a.plot(tc, mu, color=c, lw=1.0)
        a.axvline(0, color=MUTED, lw=0.5, ls="--"); a.set_ylabel(lab); a.set_xlim(tc[0], tc[-1])
        ps = WIL[f"{kind}_{key}"][0]
        if kind == "offset": a.text(0.97, 0.05, fmtp(ps), transform=a.transAxes, ha="right", va="bottom", color=c)
        else: a.text(0.97, 0.95, fmtp(ps), transform=a.transAxes, ha="right", va="top", color=c)
    top.tick_params(labelbottom=False); bot.set_xlabel("Time from transition (s)"); top.set_title(title, pad=9)
    top.text(0.5, 1.03, f"{ncell} cells, {int((trans.kind == kind).sum())} transitions", transform=top.transAxes, ha="center", va="bottom")
def pG2(ax): _avg_panel(ax, "offset", "Motor → rest")
def pG3(ax): _avg_panel(ax, "onset", "Rest → motor")

XS = {"offset": (0, 1), "onset": (2.6, 3.6)}
def pH(ax):   # floor pre vs post
    for kd in ["offset", "onset"]:
        d = trans[trans.kind == kd]; a, b = XS[kd]
        for _, r in d.iterrows(): ax.plot([a, b], [r.floor_pre, r.floor_post], color=GRID_C, lw=0.4)
        ax.plot([a, b], [d.floor_pre.mean(), d.floor_post.mean()], color=TCOL[kd], marker="o", ms=3, lw=1.2)
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.15); top = ax.get_ylim()[1]
    for kd in ["offset", "onset"]:
        ps = WIL[f"{kd}_floor"][0]
        ax.text(np.mean(XS[kd]), top, fmtp(ps), ha="center", va="top", color=TCOL[kd])
    ax.set_xticks([0, 1, 2.6, 3.6]); ax.set_xticklabels(["pre", "post", "pre", "post"]); ax.set_xlim(-.5, 4.1)
    ax.text(0.5, -0.27, "motor→rest", transform=ax.get_xaxis_transform(), ha="center", color=TCOL["offset"])
    ax.text(3.1, -0.27, "rest→motor", transform=ax.get_xaxis_transform(), ha="center", color=TCOL["onset"])
    ax.set_ylabel("Calcium floor (z)"); ax.set_title("Floor pre vs post")

def pI(ax):   # change at the transitions (descriptive; significance is in panel J)
    for kd in ["offset", "onset"]:
        d = trans[trans.kind == kd].dropna(subset=["cs_delta", "floor_delta"])
        ax.scatter(d.cs_delta, d.floor_delta, s=7, color=TCOL[kd], lw=0, label=f"{'motor→rest' if kd == 'offset' else 'rest→motor'}, r = {stats.pearsonr(d.cs_delta, d.floor_delta)[0]:.2f}")
    ax.axhline(0, color=MUTED, lw=0.4, ls=":"); ax.axvline(0, color=MUTED, lw=0.4, ls=":")
    ax.set_xlabel("Δ CS rate (Hz)"); ax.set_ylabel("Δ calcium floor (z)"); ax.set_title("Change at transitions")
    ax.legend(frameon=False, handletextpad=0.1, borderpad=0.1, loc="lower right")

def pJ(ax):   # permutation test: observed value (line) vs distribution from shifted motor/rest labels (grey)
    ax.axis("off")
    items = [("signed_cs", "CS rate", "signed Δ CS rate (Hz)", CS_COL), ("signed_floor", "Calcium floor", "signed Δ floor (z)", INK),
             ("signed_ss", "Simple spikes (control)", "signed Δ simple-spike rate (Hz)", SS_COL), ("r", "Coupling", "Pearson r (Δ floor vs Δ CS)", "#0072B2")]
    for i, (col, ttl, xl, c) in enumerate(items):
        a = ax.inset_axes([i * 41 / 153, 0, 30 / 153, 1]); x = PNULL[col].dropna().values
        a.hist(x, bins=40, color="#d9d9d9", edgecolor="none"); a.axvline(PS.loc[col, "observed"], color=c, lw=1.2)
        a.set_xlabel(xl); a.set_title(ttl); a.set_yticks([]); a.spines["left"].set_visible(False)
        left = PS.loc[col, "observed"] > np.median(x)          # put the p-value on the side away from the observed line
        a.text(0.03 if left else 0.97, 0.95, fmtp(PS.loc[col, "p_two_sided"]), transform=a.transAxes, ha="left" if left else "right", va="top", color=c)
        if i == 0: a.set_ylabel("shifted labels")


def pIorder(ax):   # onset-aligned floor and CS rate (order in time)
    REL = LL["REL"]; ax.axis("off"); top = ax.inset_axes([0, 0.58, 1, 0.42]); bot = ax.inset_axes([0, 0.0, 1, 0.42], sharex=top)
    for a, key, c, lab in [(top, "cs", CS_COL, "CS rate (Hz)"), (bot, "floor", INK, "Floor change (z)")]:
        X = np.array([e[key] for e in LL["events"]["onset"]]); mu, se = np.nanmean(X, 0), np.nanstd(X, 0) / np.sqrt(len(X))
        a.fill_between(REL, mu - se, mu + se, color=c, alpha=0.25, lw=0); a.plot(REL, mu, color=c, lw=1.0)
        a.axvline(0, color=MUTED, lw=0.5, ls="--"); a.axhline(0, color=MUTED, lw=0.4, ls=":"); a.set_ylabel(lab); a.set_xlim(REL[0], REL[-1])
    top.tick_params(labelbottom=False); bot.set_xlabel("Time from CS-rate rise (s)"); top.set_title("Order in time", pad=9)
    top.text(0.5, 1.03, f"{len(LL['events']['onset'])} recordings, {sum(e['n'] for e in LL['events']['onset'])} events", transform=top.transAxes, ha="center", va="bottom")

def _prepost(ax, col, ylab, title, key):
    for kd in ["offset", "onset"]:
        d = trans[trans.kind == kd]; a, b = XS[kd]
        for _, r in d.iterrows(): ax.plot([a, b], [r[col + "_pre"], r[col + "_post"]], color=GRID_C, lw=0.4)
        ax.plot([a, b], [d[col + "_pre"].mean(), d[col + "_post"].mean()], color=TCOL[kd], marker="o", ms=3, lw=1.2)
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.15); top = ax.get_ylim()[1]
    for kd in ["offset", "onset"]: ax.text(np.mean(XS[kd]), top, fmtp(WIL[f"{kd}_{key}"][0]), ha="center", va="top", color=TCOL[kd])
    ax.set_xticks([0, 1, 2.6, 3.6]); ax.set_xticklabels(["pre", "post", "pre", "post"]); ax.set_xlim(-.5, 4.1)
    ax.text(0.5, -0.27, "motor→rest", transform=ax.get_xaxis_transform(), ha="center", color=TCOL["offset"])
    ax.text(3.1, -0.27, "rest→motor", transform=ax.get_xaxis_transform(), ha="center", color=TCOL["onset"])
    ax.set_ylabel(ylab); ax.set_title(title)

def pC(ax):   # amplitude of each CS (sigma) vs preceding rate
    S_ = SIGC
    ax.errorbar(S_.rate, S_.a, S_.a_sem, color=CS_COL, marker="o", ms=2.5, lw=0.9, capsize=1, label="CS increment")
    ax.plot(S_.rate, S_.c, color=MUTED, marker="s", ms=2.2, lw=0.9, ls="--", label="chance")
    ax.axhline(3, color=INK, lw=0.5, ls=":"); ax.axvline(RQ["amp_below_3sigma"], color=CS_COL, lw=0.5, ls=":")
    ax.text(0.03, 3.15, "3 σ", transform=ax.get_yaxis_transform(), ha="left", va="bottom")
    for _, r in S_.iterrows(): ax.text(r.rate, r.a + r.a_sem + 0.35, f"{int(r.n_rec)}", ha="center", va="bottom", color=MUTED, fontsize=5)
    ax.set_ylim(-0.3, ax.get_ylim()[1] * 1.08); ax.set_xlabel("Preceding CS rate (Hz, 2 s)"); ax.set_ylabel("Calcium added by a CS (σ)"); ax.set_title("Amplitude of later CSs")
    ax.legend(frameon=False, loc="upper right", handletextpad=0.3, borderpad=0.1)

def pD(ax):   # trough between CSs vs preceding rate
    S_ = SIGC
    ax.errorbar(S_.rate, S_.el, S_.el_sem, color=INK, marker="o", ms=2.5, lw=0.9, capsize=1)
    for X, ls in ((1, ":"), (2, "--"), (3, "-.")): ax.axhline(X, color=MUTED, lw=0.5, ls=ls)
    ax.text(0.03, 0.95, f"+1 σ at {RQ['trough_1']:.1f} Hz\n+2 σ at {RQ['trough_2']:.1f} Hz\n+3 σ at {RQ['trough_3']:.1f} Hz", transform=ax.transAxes, ha="left", va="top")
    ax.set_xlabel("Preceding CS rate (Hz, 2 s)"); ax.set_ylabel("Trough between CSs, above\nlow-rate level (σ)"); ax.set_title("Sustained level")

def _dots(ax, cols, labels, colors, ylab, title):
    for i, (c_, col) in enumerate(zip(cols, colors)):
        v = c_.dropna().values; ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=5, color=col, lw=0, alpha=0.7)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=col, lw=1.5)
    ax.axhline(0, color=MUTED, lw=0.4, ls=":"); ax.set_xticks(range(len(cols))); ax.set_xticklabels(labels); ax.set_ylabel(ylab); ax.set_title(title)

def pF(ax):   # joint model
    _dots(ax, [JM.beta_cs, JM.beta_ss], ["CS rate", "simple-spike\nrate"], [CS_COL, SS_COL], "Standardized coefficient (floor)", "CS vs simple spikes")
    ax.set_xlabel(f"n = {len(JM)} recordings", color=MUTED)

def pG(ax):   # matched strata
    _dots(ax, [MS.cs_effect, MS.ss_effect], ["high vs low CS,\nSS matched", "high vs low SS,\nCS matched"], [CS_COL, SS_COL], "Floor difference (z)", "Matched windows")
    ax.set_xlabel(f"n = {len(MS)} recordings", color=MUTED)

def pI(ax): _prepost(ax, "cs", "CS rate (Hz)", "CS rate pre vs post", "cs")
def pH(ax): _prepost(ax, "floor", "Calcium floor (z)", "Floor pre vs post", "floor")

def pJ(ax):   # permutation test, three statistics
    ax.axis("off")
    items = [("signed_cs", "CS rate", "signed Δ CS rate (Hz)", CS_COL), ("signed_floor", "Calcium floor", "signed Δ floor (z)", INK),
             ("signed_ss", "Simple spikes (control)", "signed Δ simple-spike rate (Hz)", SS_COL)]
    for i, (col, ttl, xl, c) in enumerate(items):
        a = ax.inset_axes([i * 56 / 153, 0, 40 / 153, 1]); x = PNULL[col].dropna().values
        a.hist(x, bins=40, color="#d9d9d9", edgecolor="none"); a.axvline(PS.loc[col, "observed"], color=c, lw=1.2)
        a.set_xlabel(xl); a.set_title(ttl); a.set_yticks([]); a.spines["left"].set_visible(False)
        left = PS.loc[col, "observed"] > np.median(x)
        a.text(0.03 if left else 0.97, 0.95, fmtp(PS.loc[col, "p_two_sided"]), transform=a.transAxes, ha="left" if left else "right", va="top", color=c)
        if i == 0: a.set_ylabel("shifted labels")

# letter, function, x (mm), y_top (mm), width, height
PANELS = [("A", pA, 12, 9, 153, 36),
          ("B", pB, 12, 64, 30, 30), ("C", pC, 53, 64, 30, 30), ("D", pD, 94, 64, 30, 30), ("E", pEstate, 135, 64, 30, 30),
          ("F", pF, 12, 118, 30, 30), ("G", pG, 53, 118, 30, 30), ("H", pHsum, 94, 118, 30, 30), ("I", pIorder, 135, 118, 30, 30),
          ("J", pG2, 12, 172, 30, 30), ("K", pG3, 53, 172, 30, 30), ("L", pI, 94, 172, 30, 30), ("M", pH, 135, 172, 30, 30)]
HEADERS = [(2, 53, "Claim 1: a CS rate of about 1.5-2 Hz makes calcium sustained, and it follows CS rate, not simple-spike rate"),
           (2, 108, "Claim 1 (cont.)"), (2, 162, "Claim 2: motor / rest transitions shift the CS rate, and the floor moves the same way")]
FIG_W, FIG_H = 175.0, 172 + 30 + 17

# %% ---- CS_claims_figure_v3 cell 3 ----
plt.rcParams.update(STYLE)
def new_ax(fig, W, H, x, y_top, w, h): return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])

# ---- whole figure ----
fig = plt.figure(figsize=(FIG_W * mm, FIG_H * mm))
for letter, fn, x, y, w, h in PANELS:
    ax = new_ax(fig, FIG_W, FIG_H, x, y, w, h); fn(ax)
    fig.text((x - 10.5) / FIG_W, 1 - (y - 2.2) / FIG_H, letter, fontsize=8, fontweight="bold", ha="left", va="center")
for hx, hy, ht in HEADERS: fig.text(hx / FIG_W, 1 - hy / FIG_H, ht, fontsize=8, fontweight="bold", ha="left", va="center")
fig.text(0.99, 0.004, "relaxed kernel rule; z = pyr_event_cal3 normalisation", ha="right", va="bottom", fontsize=6, color=MUTED)
for ext in ("svg", "pdf"): fig.savefig(OUT + f"/CS_claims_figure.{ext}")
fig.savefig(OUT + "/CS_claims_figure.png", dpi=300); plt.show()

# ---- one SVG per panel ----
for letter, fn, x, y, w, h in PANELS:
    W, H = w + 24, h + 20
    f = plt.figure(figsize=(W * mm, H * mm)); ax = new_ax(f, W, H, 15, 10, w, h); fn(ax)
    f.savefig(OUT + f"/panels/panel_{letter}.svg"); plt.close(f)

# ---- supplement: permutation test ----
f = plt.figure(figsize=(175 * mm, 44 * mm)); ax = new_ax(f, 175, 44, 12, 6, 153, 30); pJ(ax)
f.savefig(OUT + "/supp_permutation.svg"); f.savefig(OUT + "/supp_permutation.png", dpi=300); f.savefig(OUT + "/supp_permutation.pdf"); plt.close(f)

# ---- candidate example cells ----
keys = list(EX)
fig2 = plt.figure(figsize=(175 * mm, (46 * len(keys) + 8) * mm))
for i, k in enumerate(keys):
    ax = fig2.add_axes([14 / 175, 1 - (8 + 46 * i + 36) / (46 * len(keys) + 8), 153 / 175, 36 / (46 * len(keys) + 8)])
    cal = trace_panel(ax, EX[k], legend=(i == 0))
    g = win[win.rec == k[0] + "|" + k[1]]; lo, hi = g[g.cs_rate < 0.5].floor_z.mean(), g[g.cs_rate >= 1.5].floor_z.mean()
    cal.set_title(f"{'*' if k == EXAMPLE else ''}{k[0]} ({k[1]}); floor {lo:.1f} z at CS < 0.5 Hz vs {hi:.1f} z at CS >= 1.5 Hz; noise {EX[k]['noise']:.2f} dF/F", fontsize=6, loc="left")
fig2.savefig(OUT + "/candidates_example_cells.png", dpi=200); fig2.savefig(OUT + "/candidates_example_cells.svg"); plt.close(fig2)
print("saved to", OUT)

# %% ---- CS_claims_figure_v3 cell 4 ----
EXPLAIN_MD = r'''
## What this figure shows (v3, one figure)
**Claim 1. A CS rate of about 1.5-2 Hz makes calcium sustained: later CSs add less, calcium stays elevated between CSs, and this follows the CS rate and not the simple-spike rate.** Panels A-I.
**Claim 2. Motor to rest transitions are accompanied by a higher CS rate (rest to motor by a lower one) and the floor moves the same way.** Panels J-M (descriptive; the label-shift permutation test is in the supplement, supp_permutation, and the p-values printed on J-M are Wilcoxon signed-rank tests on the per-recording mean change (n = 8 recordings; smallest possible two-sided p = 0.0078); the floor change is shown as consistent with claim 1, not as quantitatively explained by it).

Panels: A example motor recording. B isolated-CS kernel (about 4 z, gone within 1 s). C amplitude of each CS (calcium it adds above the level it starts from) vs the CS rate of the preceding 2 s, in units of the recording's frame noise sigma; grey = chance level from matched control times; dotted vertical line = rate where the increment falls below 3 sigma (1.9 Hz); small numbers = recordings per point. D trough between consecutive CSs above the low-rate level (sigma) vs preceding CS rate. E floor (20th percentile of 4-s windows, z) vs CS rate by brain state. F joint model floor ~ CS rate + simple-spike rate per recording (standardized coefficients). G matched strata per recording: floor effect of high vs low CS rate at equal simple-spike rate, and of high vs low simple-spike rate at equal CS rate. H observed floor vs linear summation of single-CS kernels. I onset-aligned CS rate and floor (order in time). J, K average CS rate and floor at motor to rest / rest to motor. L CS rate pre vs post, M floor pre vs post. Supplement: label-shift permutation test (CS rate, floor, simple-spike control).

Units: sigma (C, D) = frame noise of the recording = 1.4826 x MAD(frame-to-frame differences of the z trace) / sqrt(2), median 0.59 z (1 sigma is about 0.6 z); every amplitude is divided by its own recording's sigma before averaging. z (all other panels) = pyr_event_cal3 normalisation, (dF/F - 20th percentile of the cell's trace) / SD of the 0.5 Hz high-passed trace. Floor = 20th percentile of calcium in a window (4 s in E-H, 1-s bins in I, rolling 2 s in A, J, K). Kernel isolation rule: no spike in -0.5...+1 s ("relaxed"). Rate definitions: C, D use the CS rate in the preceding 2 s; E-H use the CS rate inside the 4-s window.

**Limits to state with the figure.** Correlation, not proof that CSs cause the floor; I shows order in time only. Rates above 2.75 Hz (last point of C, D) come from 5 recordings. In CS-free windows a small relation of floor to simple-spike rate remains (+0.13 z for top vs bottom third, about 15 times smaller than the CS effect). Claim 2 rests on 8 recordings from 3 animals sharing one motor schedule; within motor windows the floor-CS relation is weaker (rho 0.21) than in rest (0.73).
'''

# %% ---- CS_claims_figure_v3 cell 5 ----
def q(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return "n/a" if v.size == 0 else f"{np.median(v):.2f} (IQR {np.percentile(v, 25):.2f}-{np.percentile(v, 75):.2f}), n={v.size}"
n = {}
g = win[win.rec == EXAMPLE[0] + "|" + EXAMPLE[1]]; e = MOT[EXAMPLE[0]]
n["A"] = (f"example {EXAMPLE[0]} ({EXAMPLE[1]}): {e['cs_t'].size} CSs in {e['T']:.0f} s; mean floor {g[g.cs_rate < 0.5].floor_z.mean():.2f} z in {int((g.cs_rate < 0.5).sum())} windows with CS < 0.5 Hz vs "
          f"{g[g.cs_rate >= 1.5].floor_z.mean():.2f} z in {int((g.cs_rate >= 1.5).sum())} windows with CS >= 1.5 Hz; Spearman(floor, CS rate) = {stats.spearmanr(g.cs_rate, g.floor_z)[0]:.2f}")
n["B"] = f"{len(K_STA)} cells with a kernel; mean kernel peaks at {np.nanmax(np.nanmean(K_STA, 0)):.2f} z at {K_TT[np.nanargmax(np.nanmean(K_STA, 0))]:.2f} s"
rho = {st: stats.spearmanr(x.cs_rate, x.floor_z)[0] for st, x in win.groupby("cell_state")}
w2 = win.copy(); w2["bin"] = pd.cut(w2.cs_rate, EDGES, include_lowest=True)
n["C"] = f"{len(KEEP)} of {N_ALL} recordings kept ({win.rec.nunique()} with windows), {len(win)} windows; Spearman rho (floor, CS rate) by state: " + ", ".join(f"{k} {v:.2f}" for k, v in rho.items()) + \
         "; recordings per bin: " + ", ".join(str(v) for v in w2.groupby("bin", observed=True).rec.nunique().values)
_qc, _qs = _quintiles("cs_rate", "ss_rate"), _quintiles("ss_rate", "cs_rate")
_dc, _ds = (_qc[4] - _qc[0]).dropna(), (_qs[4] - _qs[0]).dropna(); _b = _dc.index.intersection(_ds.index)
_rho = win.groupby("rec").apply(lambda x: stats.spearmanr(x.cs_rate, x.ss_rate)[0] if x.cs_rate.nunique() > 2 and x.ss_rate.nunique() > 2 else np.nan).dropna()
n["D"] = (f"{len(_dc)} recordings; within a recording CS and simple-spike rate correlate with median rho = {_rho.median():.2f} (range {_rho.min():.2f} to {_rho.max():.2f}). Floor in the highest minus lowest CS-rate fifth: "
          f"median {_dc.median():.2f} z, higher in {int((_dc > 0).sum())} of {len(_dc)}; same for simple spikes: median {_ds.median():.2f} z, higher in {int((_ds > 0).sum())} of {len(_ds)}; "
          f"CS effect larger in {int((_dc[_b] > _ds[_b]).sum())} of {len(_b)} (Wilcoxon p = {stats.wilcoxon(_dc[_b], _ds[_b])[1]:.2g})")
m = _model_centered(); so, sp = stats.linregress(m.cs_rate_c, m.obs_z_c), stats.linregress(m.cs_rate_c, m.pred_z_c)
cs_ = [(stats.linregress(x.cs_rate, x.obs_z).slope, stats.linregress(x.cs_rate, x.pred_z).slope) for _, x in modelwin.groupby("cid") if x.cs_rate.nunique() >= 3]
cs_ = np.array(cs_)
n["E"] = (f"{modelwin.cid.nunique()} cells, {len(modelwin)} windows, CS rate up to {modelwin.cs_rate.max():.2f} Hz; within-cell slope of floor vs CS rate: observed {so.slope:.2f} z/Hz vs linear-summation model {sp.slope:.2f} z/Hz; "
          f"per cell median {np.median(cs_[:, 0]):.2f} vs {np.median(cs_[:, 1]):.2f}; observed > model in {int((cs_[:, 0] > cs_[:, 1]).sum())} of {len(cs_)} cells")
def mrow(kd, mm_):
    r = mlm[(mlm.kind == kd) & (mlm.measure == mm_)]
    return "n/a" if r.empty else f"{r.pre_mean.iloc[0]:.2f} -> {r.post_mean.iloc[0]:.2f} (beta={r.beta_post.iloc[0]:.2f}, p={r.p_post.iloc[0]:.2g}; {int(r.n_trans.iloc[0])} transitions, {int(r.n_cells.iloc[0])} cells)"
n["G"] = "motor->rest: CS rate " + mrow("offset", "cs") + "; floor " + mrow("offset", "floor") + "; simple spikes " + mrow("offset", "ss")
n["H"] = "rest->motor: CS rate " + mrow("onset", "cs") + "; floor " + mrow("onset", "floor") + "; simple spikes " + mrow("onset", "ss")
n["J"] = "floor pre -> post: motor->rest " + mrow("offset", "floor") + "; rest->motor " + mrow("onset", "floor")
parts = []
for kd in ["offset", "onset"]:
    t = trans[trans.kind == kd].dropna(subset=["cs_delta", "floor_delta"]); r, p = stats.pearsonr(t.cs_delta, t.floor_delta)
    parts.append(f"{kd}: r = {r:.2f} (n = {len(t)} transitions), slope {stats.linregress(t.cs_delta, t.floor_delta).slope:.2f} z/Hz; mean dCS {t.cs_delta.mean():.2f} Hz, mean dfloor {t.floor_delta.mean():.2f} z")
n["supp_coupling"] = " | ".join(parts)
n["supp_wilcoxon"] = "Wilcoxon signed-rank on the per-recording mean change (post - pre), recordings as unit: " + "; ".join(f"{k}: n = {v[1]} recordings, mean change {v[2]:.2f}, positive in {v[3]}, p = {v[0]:.4f}" for k, v in WIL.items())
def prow(k): r = PS.loc[k]; return f"{k}: observed {r.observed:.2f}, null mean {r.null_mean:.2f} (95% {r.null_lo95:.2f} to {r.null_hi95:.2f}), p = {r.p_two_sided:.4f}"
def prow(sch, k):
    r = PSALL[(PSALL.scheme == sch) & (PSALL.statistic == k)].iloc[0]; return f"{k}: observed {r.observed:.2f}, null {r.null_mean:.2f} (95% {r.null_lo95:.2f} to {r.null_hi95:.2f}), p = {r.p_two_sided:.4f}"
KEYS = ["signed_cs", "offset_cs", "onset_cs", "signed_floor", "offset_floor", "onset_floor", "signed_ss", "r", "slope"]
n["K"] = ("label-shift permutation test. MAIN (by animal, 20000 draws): " + "; ".join(prow("by_animal", k) for k in KEYS) +
          " || p-values with every cell shifted independently (20000 draws): " + ", ".join(f"{k} {PSALL[(PSALL.scheme == 'independent_cells') & (PSALL.statistic == k)].p_two_sided.iloc[0]:.4f}" for k in KEYS) +
          " || p-values with one common shift (208 shifts): " + ", ".join(f"{k} {PSALL[(PSALL.scheme == 'common_shift') & (PSALL.statistic == k)].p_two_sided.iloc[0]:.4f}" for k in KEYS))
# ---- is the floor change at transitions explained by the CS-rate change? (windows entirely inside one state) ----
_rows = []
for cid, e_ in MOT.items():
    g_ = win[(win.cid == cid) & (win.cell_state == "motor")].copy()
    mb_ = np.nan_to_num(np.asarray(e_["motor_bin"], float)); vs_ = e_["vol_sr"]
    g_["mf"] = [mb_[int(t * vs_):int((t + 4) * vs_)].mean() for t in g_.t0]
    g_["st"] = np.where(g_.mf >= 0.95, "motor", np.where(g_.mf <= 0.05, "rest", "mixed")); g_["rec"] = cid; _rows.append(g_)
Wm = pd.concat(_rows); Pm = Wm[Wm.st != "mixed"].copy()
ws = []
for (cid, st_), g_ in Pm.groupby(["rec", "st"]):
    if g_.cs_rate.nunique() >= 3 and len(g_) >= 8: ws.append(dict(rec=cid, st=st_, rho=stats.spearmanr(g_.cs_rate, g_.floor_z)[0], slope=stats.linregress(g_.cs_rate, g_.floor_z).slope))
ws = pd.DataFrame(ws)
co = []
for cid, g_ in Pm.groupby("rec"):
    if g_.st.nunique() == 2:
        X_ = np.c_[np.ones(len(g_)), g_.cs_rate, (g_.st == "motor").astype(float)]; b_ = np.linalg.lstsq(X_, g_.floor_z.values, rcond=None)[0]; co.append((b_[1], b_[2]))
co = np.array(co)
Pc = Pm.copy(); Pc["f"] = Pc.floor_z - Pc.groupby(["rec", "st"]).floor_z.transform("mean"); Pc["r"] = Pc.cs_rate - Pc.groupby(["rec", "st"]).cs_rate.transform("mean")
slw = stats.linregress(Pc.r, Pc.f).slope
tt = trans.dropna(subset=["cs_delta", "floor_delta"]).copy(); tt["pred"] = slw * tt.cs_delta
pk = {k: (g_.floor_delta.mean(), g_.pred.mean()) for k, g_ in tt.groupby("kind")}
sg = np.where(tt.kind == "offset", 1, -1)
n["supp_within_state"] = (f"is the floor change at transitions explained by the CS-rate change? {len(Pm)} windows lying entirely in motor or rest ({int((Wm.st == 'mixed').sum())} windows crossing a transition excluded). "
          f"Within rest only: median rho(floor, CS rate) {ws[ws.st == 'rest'].rho.median():.2f}, slope {ws[ws.st == 'rest'].slope.median():.2f} z/Hz ({int((ws.st == 'rest').sum())} recordings); "
          f"within motor only: rho {ws[ws.st == 'motor'].rho.median():.2f}, slope {ws[ws.st == 'motor'].slope.median():.2f} z/Hz ({int((ws.st == 'motor').sum())} recordings). "
          f"Regression floor ~ CS rate + motor state per recording: CS-rate coefficient median {np.median(co[:, 0]):.2f} z/Hz (positive in {int((co[:, 0] > 0).sum())} of {len(co)}), motor-state coefficient median {np.median(co[:, 1]):.2f} z (Wilcoxon p = {stats.wilcoxon(co[:, 1])[1]:.3f}). "
          f"Pooled within-state slope {slw:.2f} z/Hz x change in CS rate predicts the floor change at transitions: motor->rest observed {pk['offset'][0]:.2f} vs predicted {pk['offset'][1]:.2f} z; rest->motor observed {pk['onset'][0]:.2f} vs predicted {pk['onset'][1]:.2f} z; "
          f"fraction of the signed floor change explained {100 * (sg * tt.pred).mean() / (sg * tt.floor_delta).mean():.0f}%.")
ws.to_csv(OUT + "/within_state_relation_per_recording.csv", index=False)
_F = np.array([e["floor"] for e in LL["events"]["onset"]]); _R = LL["REL"]; _xc = LL["xcorr"]
n["F"] = (f"{len(_F)} recordings, {sum(e['n'] for e in LL['events']['onset'])} events where CS rate rises from <= 0.5 to >= 1.5 Hz: floor change (z, relative to bins -5..-3) at -2..-1 s: {np.nanmean(_F[:, (_R >= -2) & (_R <= -1)]):.2f}; at +2..+4 s: {np.nanmean(_F[:, (_R >= 2) & (_R <= 4)]):.2f}. "
          f"Cross-correlation of CS rate and floor (1-s bins, {len(_xc)} recordings): peak at lag {np.median(LL['LAGS'][np.nanargmax(_xc, 1)]):.1f} s (floor after CS), mean r {np.nanmean(_xc[:, LL['LAGS'] == 0]):.2f} at lag 0 and {np.nanmean(np.nanmax(_xc, 1)):.2f} at the peak; mean r at -3 s {np.nanmean(_xc[:, LL['LAGS'] == -3]):.2f}, at +1 s {np.nanmean(_xc[:, LL['LAGS'] == 1]):.2f}")
n["I"] = "CS rate pre -> post: motor->rest " + mrow("offset", "cs") + "; rest->motor " + mrow("onset", "cs")
_old = dict(n); n.clear()
RENAME = {'C': 'E', 'D': 'supp_quintiles_CS_vs_SS', 'E': 'H', 'F': 'I', 'G': 'J', 'H': 'K', 'I': 'L', 'J': 'M', 'K': 'N'}
for k_, v_ in _old.items(): n[RENAME.get(k_, k_)] = v_

_S = SIGC; _r = lambda k: RQ[k]
n["C"] = ("amplitude of each CS in units of the recording's frame noise sigma (median sigma 0.59 z), by CS rate in the preceding 2 s (recordings per bin " + "/".join(str(int(v)) for v in _S.n_rec) + "): "
          + ", ".join(f"{r.rate:.1f} Hz {r.a:.1f} sigma (chance {r.c:.1f})" for r in _S.itertuples()) + f". Increment drops below 3 sigma at {_r('amp_below_3sigma'):.2f} Hz; above-chance increment halves at {_r('excess_halved'):.2f} Hz.")
n["D"] = "trough between consecutive CSs above the low-rate level: " + ", ".join(f"{r.rate:.1f} Hz {r.el:.2f} sigma" for r in _S.itertuples()) + f". Elevated by 1 / 2 / 3 sigma at {_r('trough_1'):.2f} / {_r('trough_2'):.2f} / {_r('trough_3'):.2f} Hz (bootstrap CIs in sustain_regime/required_rates_sigma.csv)."
n["F"] = (f"joint model floor ~ CS rate + simple-spike rate, standardized within recording, {len(JM)} recordings: beta CS median {JM.beta_cs.median():.2f} (positive in {int((JM.beta_cs > 0).sum())}), beta simple spikes median {JM.beta_ss.median():.2f} (positive in {int((JM.beta_ss > 0).sum())}; vs 0 Wilcoxon p = {stats.wilcoxon(JM.beta_ss)[1]:.2f}); "
          f"unique variance CS {JM.unique_cs.median():.3f} vs simple spikes {JM.unique_ss.median():.3f}; CS > simple spikes in {int((JM.beta_cs > JM.beta_ss).sum())} of {len(JM)}")
n["G"] = (f"matched strata ({len(MS)} recordings having all strata): high (>=1.5 Hz) vs low (<0.5 Hz) CS at equal simple-spike tertile: median {MS.cs_effect.median():.2f} z (higher in {int((MS.cs_effect > 0).sum())}, p = {stats.wilcoxon(MS.cs_effect)[1]:.2g}); "
          f"top vs bottom simple-spike tertile at equal CS bin: median {MS.ss_effect.median():.2f} z (p = {stats.wilcoxon(MS.ss_effect)[1]:.2g}). CS-free windows and isolated-spike kernels (CS 4.20 z, simple spike 0.58 z): see sustain_regime/sustain_regime_methods_and_results.txt")
n = dict(sorted(n.items(), key=lambda kv: (len(kv[0]) > 1, kv[0])))
md_ = "# Numbers\n\n" + "\n".join(f"- **{k}.** {v}" for k, v in n.items()) + "\n"
open(OUT + "/figure_summary_claims.md", "w", encoding="utf-8").write("# Claims figure - summary\n\n" + md_ + "\n" + EXPLAIN_MD)
from IPython.display import Markdown, display
display(Markdown(md_)); print("written", OUT + "/figure_summary_claims.md")
