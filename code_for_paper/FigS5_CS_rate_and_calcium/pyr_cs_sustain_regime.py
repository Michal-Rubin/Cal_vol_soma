"""CS rate needed for a SUSTAINED calcium level at which single CS events are no longer identifiable, and CS vs simple-spike dependence.
READ-ONLY on the data. Output: <relaxed folder>/sustain_regime/

Per recording (the 45 recordings of the claims figure), calcium in z (pyr_event_cal3), 3-sample smoothed:
 AMPLITUDE of every CS (replaces a detection threshold, which a raised baseline does not defeat): amp = max(z in [t, t+pw]) - mean(z in [t-0.1, t]),
   pw = min(0.3 s, interval to the next CS), i.e. the calcium INCREMENT a CS adds on top of the level it starts from. Under linear summation
   the increment stays equal to the isolated-CS amplitude whatever the rate; a falling increment means the single events are no longer
   resolvable. Chance level: a matched control time (no CS in -1...+0.3 s, unmasked) gets the same statistic (positive bias of a maximum);
   amplitude EXCESS = amp(CS) - mean amp(control) of the same recording. Regime variable = rate of the PRECEDING 2 s (CSs in [t-2, t)) / 2 s,
   so the amplitude is not contaminated by later CSs. Also reported relative to the recording's low-rate amplitude (< 0.5 Hz bins).
 SUSTAINED level: trough between two consecutive CSs (ISI 0.15-4 s) = min z in [t_i+0.15, t_i+1]; elevation = trough minus the recording's median
   trough in intervals with local CS rate < 0.5 Hz (same statistic, so the noise bias of a minimum cancels).
 Local rate of a CS = number of CSs in the preceding 2 s / 2 s.
 Curves (amplitude, trough) are per recording, then mean +- SEM over recordings (>= 3 recordings per bin). Required rate = rate at which the curve crosses the
   criterion (linear interpolation between bin centres); 95 % CI by bootstrap over recordings.
 CS vs SIMPLE SPIKES (4-s windows of the claims analysis, 1C_4s_windows.csv): joint model, 2-D grid, matched strata, CS-free windows, isolated-spike kernels.
"""
import os, sys, pickle
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.environ["CS_ISO"] = "relaxed"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyr_cs_calcium_sustain as m

ROOT = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_z_relaxed"
OUT = ROOT + "/sustain_regime"; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(3)
KS = (3.0,)
EDGES = np.array([0, 0.25, 0.5, 1.0, 1.5, 2.5, 100.0])
win = pd.read_csv(ROOT + "/part1_CS_rate_for_sustained_calcium/1C_4s_windows.csv"); win["rec"] = win.cid + "|" + win.cell_state


def n_nonoverlap(t0):
    n, last = 0, -np.inf
    for t in np.sort(np.asarray(t0)):
        if t >= last + 4.0: n += 1; last = t
    return n


_n = win[win.cs_rate < 0.5].groupby("rec").t0.apply(n_nonoverlap)
KEEP = set(_n[_n >= 2].index)
win = win[win.rec.isin(KEEP)].copy()
cells = [c for c in m.load_all() if c["cid"] + "|" + c["brain_state"] in KEEP]
print("recordings:", len(cells))


def smooth3(x): return pd.Series(x).rolling(3, center=True, min_periods=2).mean().to_numpy()


ev_rows, tr_rows, sskern, cskern = [], [], [], []
for c in cells:
    rec = c["cid"] + "|" + c["brain_state"]; sr = c["cal_sr"]; cs = np.sort(c["cs_t"]); ss = np.sort(c["ss_t"])
    z = (c["cal"] - c["base"]) / c["noise"]; zs = smooth3(z); n = z.size
    d = np.diff(z); d = d[np.isfinite(d)]; sig = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    if cs.size < 8 or not np.isfinite(sig) or sig <= 0: continue
    vv = np.asarray(c["vol_valid"], bool); vsr = c["vol_sr"]
    idx = lambda t: int(round(t * sr))

    def amp_at(t, pw):
        i0, i1, j0 = idx(t), idx(t + pw), idx(t - 0.1)
        if j0 < 0 or i1 >= n: return np.nan
        a, b = zs[i0:i1 + 1], z[j0:i0]
        if np.isfinite(a).sum() < 2 or np.isfinite(b).sum() < 2: return np.nan
        return np.nanmax(a) - np.nanmean(b)

    def valid(t0, t1): return vv[int(max(t0, 0) * vsr):int(t1 * vsr) + 1].mean() > 0.9 if int(t1 * vsr) < vv.size else False

    lr = np.array([np.sum((cs >= t - 2.0) & (cs < t)) / 2.0 for t in cs])
    isi_next = np.r_[np.diff(cs), np.inf]
    T = c["T"]
    ctrl_amps = []
    for _ in range(300):
        tc = rng.uniform(1.5, T - 1.0)
        if np.any((cs > tc - 1.0) & (cs < tc + 0.3)) or not valid(tc - 0.1, tc + 0.3): continue
        v = amp_at(tc, 0.3)
        if np.isfinite(v): ctrl_amps.append(v)
    ctrl = float(np.mean(ctrl_amps)) if len(ctrl_amps) >= 20 else np.nan
    for k, t in enumerate(cs):
        pw = float(np.clip(min(0.3, isi_next[k] - 0.01), 0.05, 0.3))
        ev_rows.append(dict(rec=rec, t=t, lr=lr[k], amp=amp_at(t, pw), ctrl=ctrl, sig=sig))
    for k in range(cs.size - 1):
        isi = cs[k + 1] - cs[k]
        if 0.15 <= isi <= 4.0:
            i0, i1 = idx(cs[k] + 0.15), idx(cs[k + 1])
            seg = zs[i0:i1 + 1]
            if i1 < n and np.isfinite(seg).sum() >= 2: tr_rows.append(dict(rec=rec, lr=lr[k], trough=np.nanmin(seg), isi=isi))

    def trig(times, other):
        """mean calcium (z) triggered on isolated events: peak in 0..0.5 s minus baseline -0.5..-0.1 s; isolated = no spike of any type in -0.5...+1 s"""
        allsp = np.sort(np.r_[cs, ss]); vals = []
        for t in times:
            if np.sum((allsp > t - 0.5) & (allsp < t + 1.0)) != 1: continue
            i0 = idx(t)
            if i0 - idx(0.5) < 0 or i0 + idx(1.0) >= n: continue
            base = np.nanmean(z[i0 - idx(0.5):i0 - idx(0.1)]); pk = np.nanmax(zs[i0:i0 + idx(0.5) + 1])
            if np.isfinite(base) and np.isfinite(pk): vals.append(pk - base)
        return (np.mean(vals), len(vals)) if len(vals) >= 5 else (np.nan, len(vals))
    a, na = trig(cs, ss); b, nb = trig(ss, cs)
    cskern.append(dict(rec=rec, amp=a, n=na)); sskern.append(dict(rec=rec, amp=b, n=nb))

EV = pd.DataFrame(ev_rows).dropna(subset=["amp", "ctrl"]); TR = pd.DataFrame(tr_rows)
EV["bin"] = pd.cut(EV.lr, EDGES, right=False, include_lowest=True, labels=False)
TR["bin"] = pd.cut(TR.lr, EDGES, right=False, include_lowest=True, labels=False)
ref = TR[TR.lr < 0.5].groupby("rec").trough.median(); TR["elev"] = TR.trough - TR.rec.map(ref); TR = TR.dropna(subset=["elev"])
EV["exc"] = EV.amp - EV.ctrl
EV.to_csv(OUT + "/per_CS_detectability.csv", index=False); TR.to_csv(OUT + "/per_interval_troughs.csv", index=False)
print("CSs:", len(EV), "intervals:", len(TR), "recordings:", EV.rec.nunique())


def curves(EVs, TRs, K=None):
    g1 = EVs.groupby(["rec", "bin"]).agg(rate=("lr", "mean"), amp=("amp", "mean"), exc=("exc", "mean"), n=("lr", "size")).reset_index()
    g2 = TRs.groupby(["rec", "bin"]).agg(elev=("elev", "median"), nt=("lr", "size")).reset_index()
    return g1.merge(g2, on=["rec", "bin"], how="outer")


def summarize(g):
    rows = []
    for b, x in g.groupby("bin"):
        if x.rec.nunique() < 3: continue
        rows.append(dict(bin=b, rate=x.rate.mean(), n_rec=x.rec.nunique(), amp=x.amp.mean(), exc=x.exc.mean(), elev=x.elev.mean(),
                         amp_sem=x.amp.sem(), exc_sem=x.exc.sem(), elev_sem=x.elev.sem()))
    return pd.DataFrame(rows).sort_values("bin")


def crossing(rate, y, thr, direction):
    """first rate at which y crosses thr (direction 'down' or 'up'), linear interpolation; nan if never"""
    for i in range(1, len(y)):
        a, b = y[i - 1], y[i]
        if np.isnan(a) or np.isnan(b): continue
        if (direction == "down" and a > thr >= b) or (direction == "up" and a < thr <= b):
            return rate[i - 1] + (thr - a) * (rate[i] - rate[i - 1]) / (b - a)
    return np.nan


def required(g, K, X):
    # rate at which the amplitude EXCESS falls to 50 % of its lowest-bin value, and the rate at which the trough is elevated by X z
    S = summarize(g); r = S.rate.values
    exc0 = S.exc.values[0]; amp0 = S.amp.values[0]
    return dict(rate_lost=crossing(r, S.exc.values, 0.5 * exc0, "down"), rate_sustained=crossing(r, S.elev.values, X, "up"), exc0=exc0, amp0=amp0)


recs = sorted(EV.rec.unique())
res_tab = []
for K in KS:
    G = curves(EV, TR, K); S = summarize(G); S.to_csv(OUT + f"/curves_K{K:g}.csv", index=False)
    for X in (0.5, 1.0, 2.0):
        pt = required(G, K, X); bs = []
        for _ in range(1000):
            sel = list(rng.choice(recs, len(recs)))
            Eb = pd.concat([EV[EV.rec == r].assign(rec=f"{r}#{i}") for i, r in enumerate(sel)]); Tb = pd.concat([TR[TR.rec == r].assign(rec=f"{r}#{i}") for i, r in enumerate(sel)])
            try: bs.append(required(curves(Eb, Tb, K), K, X))
            except Exception: pass
        B = pd.DataFrame(bs)
        ci = lambda col: np.nanpercentile(B[col], [2.5, 97.5]) if B[col].notna().sum() > 50 else [np.nan, np.nan]
        res_tab.append(dict(K=K, floor_criterion_z=X, rate_amplitude_halved=pt["rate_lost"], half_lo=ci("rate_lost")[0], half_hi=ci("rate_lost")[1],
                            rate_trough_elevated=pt["rate_sustained"], sust_lo=ci("rate_sustained")[0], sust_hi=ci("rate_sustained")[1], excess_amp_lowest_bin_z=pt["exc0"], amp_lowest_bin_z=pt["amp0"]))
RT = pd.DataFrame(res_tab); RT.to_csv(OUT + "/required_rates.csv", index=False)
pd.set_option("display.width", 250); print(RT.round(2).to_string(index=False))
S3 = pd.read_csv(OUT + "/curves_K3.csv"); print(S3.round(2).to_string(index=False))

# ---------------- CS vs simple spikes ----------------
W = win.copy()
rows, co = [], []
for rec, g in W.groupby("rec"):
    if g.cs_rate.nunique() < 4 or g.ss_rate.nunique() < 4 or len(g) < 12: continue
    zc, zs_ = (g.cs_rate - g.cs_rate.mean()) / g.cs_rate.std(), (g.ss_rate - g.ss_rate.mean()) / g.ss_rate.std()
    y = (g.floor_z - g.floor_z.mean()) / g.floor_z.std()
    X = np.c_[np.ones(len(g)), zc, zs_]; b = np.linalg.lstsq(X, y, rcond=None)[0]
    ss_tot = ((y - y.mean()) ** 2).sum()
    def r2(cols): Xc = X[:, [0] + cols]; bb = np.linalg.lstsq(Xc, y, rcond=None)[0]; return 1 - ((y - Xc @ bb) ** 2).sum() / ss_tot
    full, only_cs, only_ss = r2([1, 2]), r2([1]), r2([2])
    co.append(dict(rec=rec, beta_cs=b[1], beta_ss=b[2], unique_cs=full - only_ss, unique_ss=full - only_cs, r2=full, ss_range=g.ss_rate.max() - g.ss_rate.min(), cs_ss_rho=stats.spearmanr(g.cs_rate, g.ss_rate)[0]))
CO = pd.DataFrame(co); CO.to_csv(OUT + "/joint_model_per_recording.csv", index=False)
print("\nJOINT MODEL (floor ~ CS + SS, standardized within recording), n =", len(CO))
print(f"  beta CS median {CO.beta_cs.median():.2f} (positive in {int((CO.beta_cs > 0).sum())}), beta SS median {CO.beta_ss.median():.2f} (positive in {int((CO.beta_ss > 0).sum())}); "
      f"CS > SS in {int((CO.beta_cs > CO.beta_ss).sum())}; Wilcoxon CS vs SS p = {stats.wilcoxon(CO.beta_cs, CO.beta_ss)[1]:.2g}; beta SS vs 0 p = {stats.wilcoxon(CO.beta_ss)[1]:.2g}")
print(f"  unique variance: CS median {CO.unique_cs.median():.3f}, SS median {CO.unique_ss.median():.3f}; SS rate range median {CO.ss_range.median():.1f} Hz; within-recording CS-SS rho median {CO.cs_ss_rho.median():.2f}")

# 2-D: floor vs CS rate within SS tertiles, and vs SS tertile within CS bins
CSB = [-0.001, 0.5, 1.5, 100]; CSL = ["<0.5", "0.5-1.5", ">=1.5"]
W["ss_t"] = W.groupby("rec").ss_rate.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
W["cs_b"] = pd.cut(W.cs_rate, CSB, labels=False)
grid = W.groupby(["rec", "ss_t", "cs_b"]).floor_z.mean().reset_index()
G2 = grid.groupby(["ss_t", "cs_b"]).floor_z.agg(["mean", "sem", "count"]).reset_index()
print("\n2-D GRID (mean over recordings; rows SS tertile 0=low..2=high, cols CS bin):"); print(G2.pivot(index="ss_t", columns="cs_b", values="mean").round(2).to_string())
print(G2.pivot(index="ss_t", columns="cs_b", values="count").to_string())
# matched strata effects per recording
eff = []
for rec, g in W.groupby("rec"):
    e_cs = [g[(g.ss_t == t) & (g.cs_b == 2)].floor_z.mean() - g[(g.ss_t == t) & (g.cs_b == 0)].floor_z.mean() for t in range(3)]
    e_ss = [g[(g.cs_b == b) & (g.ss_t == 2)].floor_z.mean() - g[(g.cs_b == b) & (g.ss_t == 0)].floor_z.mean() for b in range(3)]
    eff.append(dict(rec=rec, cs_effect=np.nanmean(e_cs), ss_effect=np.nanmean(e_ss), n_cs=int(np.isfinite(e_cs).sum()), n_ss=int(np.isfinite(e_ss).sum())))
EF = pd.DataFrame(eff).dropna(); EF.to_csv(OUT + "/matched_strata_per_recording.csv", index=False)
print(f"\nMATCHED STRATA (n = {len(EF)} recordings): floor effect of high (>=1.5 Hz) vs low (<0.5 Hz) CS at equal SS tertile: median {EF.cs_effect.median():.2f} z (higher in {int((EF.cs_effect > 0).sum())}, Wilcoxon p = {stats.wilcoxon(EF.cs_effect)[1]:.2g});"
      f" effect of top vs bottom SS tertile at equal CS bin: median {EF.ss_effect.median():.2f} z (higher in {int((EF.ss_effect > 0).sum())}, p = {stats.wilcoxon(EF.ss_effect)[1]:.2g})")
# CS-free windows: high vs low SS
nofree = []
for rec, g in W.groupby("rec"):
    z0 = g[g.cs_rate == 0]
    if len(z0) >= 8 and z0.ss_rate.nunique() >= 3:
        hi, lo = z0[z0.ss_rate >= z0.ss_rate.quantile(2 / 3)].floor_z.mean(), z0[z0.ss_rate <= z0.ss_rate.quantile(1 / 3)].floor_z.mean()
        nofree.append(dict(rec=rec, n=len(z0), diff=hi - lo, rho=stats.spearmanr(z0.ss_rate, z0.floor_z)[0]))
NF = pd.DataFrame(nofree); NF.to_csv(OUT + "/cs_free_windows_per_recording.csv", index=False)
print(f"CS-FREE WINDOWS (CS rate = 0; n = {len(NF)} recordings with >= 8 such windows): floor in top vs bottom SS third: median {NF['diff'].median():.2f} z (higher in {int((NF['diff'] > 0).sum())}, p = {stats.wilcoxon(NF['diff'])[1]:.2g}); Spearman(SS rate, floor) median {NF.rho.median():.2f}")
CK, SK = pd.DataFrame(cskern).dropna(), pd.DataFrame(sskern).dropna()
print(f"ISOLATED-SPIKE KERNELS (peak 0-0.5 s minus baseline, z): CS median {CK.amp.median():.2f} (n = {len(CK)} recordings), simple spike median {SK.amp.median():.2f} (n = {len(SK)}); ratio {SK.amp.median() / CK.amp.median():.2f}")
pd.DataFrame(dict(cs=CK.set_index('rec').amp, ss=SK.set_index('rec').amp)).to_csv(OUT + "/isolated_spike_kernels.csv")

# ---------------- figure ----------------
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42})
RED, INK, MUTED = "#d62728", "#222222", "#8c8c8c"
fig, ax = plt.subplots(2, 3, figsize=(175 / 25.4, 100 / 25.4), gridspec_kw=dict(wspace=0.5, hspace=0.6))
a = ax[0, 0]
a.errorbar(S3.rate, S3.amp, S3.amp_sem, color=RED, marker="o", ms=2.5, lw=0.9, capsize=1, label="CS increment")
a.axhline(float(S3.amp.iloc[0]), color=MUTED, lw=0.5, ls=":"); a.axhline(0, color=MUTED, lw=0.4)
a.set_xlabel("Preceding CS rate (Hz, 2 s)"); a.set_ylabel("Calcium added by a CS (z)"); a.set_title("Amplitude of later CSs")
a = ax[0, 1]
a.errorbar(S3.rate, S3.elev, S3.elev_sem, color=INK, marker="o", ms=2.5, lw=0.9, capsize=1)
for X, ls in ((0.5, ":"), (1, "--"), (2, "-.")): a.axhline(X, color=MUTED, lw=0.5, ls=ls)
a.set_xlabel("Preceding CS rate (Hz, 2 s)"); a.set_ylabel("Trough between CSs, above low-rate level (z)"); a.set_title("Sustained level")
a = ax[0, 2]
r1 = RT[(RT.K == 3) & (RT.floor_criterion_z == 1.0)].iloc[0]
a.axis("off"); a.text(0, 1, "Rate needed (95% CI)", va="top", fontsize=8)
lines = [f"CS increment falls to half:\n  {r1.rate_amplitude_halved:.2f} Hz  [{r1.half_lo:.2f}, {r1.half_hi:.2f}]"]
for X in (0.5, 1.0, 2.0):
    q = RT[(RT.K == 3) & (RT.floor_criterion_z == X)].iloc[0]; lines.append(f"trough elevated by {X:g} z:  {q.rate_trough_elevated:.2f} Hz  [{q.sust_lo:.2f}, {q.sust_hi:.2f}]")
a.text(0, 0.82, "\n".join(lines), va="top", linespacing=1.5)
a = ax[1, 0]
for t, col in zip(range(3), ("#9ecae1", "#4292c6", "#08306b")):
    q = G2[G2.ss_t == t]; a.errorbar(q.cs_b + (t - 1) * 0.06, q["mean"], q["sem"], color=col, marker="o", ms=2.5, lw=0.9, capsize=1, label=["SS low", "SS mid", "SS high"][t])
a.set_xticks(range(3)); a.set_xticklabels(CSL); a.set_xlabel("CS rate (Hz)"); a.set_ylabel("Floor (z)"); a.set_title("CS rate at fixed SS rate"); a.legend(frameon=False, loc="upper left")
a = ax[1, 1]
for b, col in zip(range(3), ("#fcbba1", "#fb6a4a", "#a50f15")):
    q = G2[G2.cs_b == b]; a.errorbar(q.ss_t + (b - 1) * 0.06, q["mean"], q["sem"], color=col, marker="o", ms=2.5, lw=0.9, capsize=1, label="CS " + CSL[b])
a.set_xticks(range(3)); a.set_xticklabels(["low", "mid", "high"]); a.set_xlabel("Simple-spike rate tertile (within recording)"); a.set_ylabel("Floor (z)"); a.set_title("SS rate at fixed CS rate"); a.legend(frameon=False, loc="upper left")
a = ax[1, 2]
for i, (col, c) in enumerate((("beta_cs", RED), ("beta_ss", INK))):
    v = CO[col].values; a.scatter(np.full(len(v), i) + rng.uniform(-0.12, 0.12, len(v)), v, s=6, color=c, lw=0, alpha=0.7); a.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=c, lw=1.5)
a.axhline(0, color=MUTED, lw=0.4, ls=":"); a.set_xticks([0, 1]); a.set_xticklabels(["CS rate", "simple-spike rate"]); a.set_ylabel("Standardized coefficient (floor)"); a.set_title("Joint model per recording")
for ext in ("svg", "png", "pdf"): fig.savefig(OUT + f"/sustain_regime.{ext}", dpi=200, bbox_inches="tight")
pickle.dump(dict(RT=RT, CO=CO, EF=EF, NF=NF, G2=G2, S3=S3), open(OUT + "/sustain_regime.pkl", "wb"))
print("saved to", OUT)
