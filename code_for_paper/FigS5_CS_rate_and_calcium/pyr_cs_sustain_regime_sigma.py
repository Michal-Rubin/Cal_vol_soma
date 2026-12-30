"""Sigma version of the sustained-calcium regime figure (panels 1-3 of sustain_regime). READ-ONLY; uses the tables written by pyr_cs_sustain_regime.py.
sigma = frame noise of the recording = 1.4826 x MAD(frame-to-frame differences of the z trace) / sqrt(2), in z units (stored as 'sig').
Every amplitude (CS increment, chance control, trough elevation) is divided by the recording's own sigma BEFORE averaging across recordings.
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_z_relaxed/sustain_regime"
rng = np.random.default_rng(5)
E = pd.read_csv(OUT + "/per_CS_detectability.csv"); T = pd.read_csv(OUT + "/per_interval_troughs.csv")
sig = E.groupby("rec").sig.first()
E["a"] = E.amp / E.sig; E["c"] = E.ctrl / E.sig; E["e"] = E.a - E.c
T["elev_s"] = T.elev / T.rec.map(sig); T = T.dropna(subset=["elev_s"])
EDGES = np.array([0, 0.01, 0.75, 1.25, 1.75, 2.25, 2.75, 100.0])
E["bin"] = pd.cut(E.lr, EDGES, right=False, include_lowest=True, labels=False); T["bin"] = pd.cut(T.lr, EDGES, right=False, include_lowest=True, labels=False)


def curves(E, T):
    g1 = E.groupby(["rec", "bin"]).agg(rate=("lr", "mean"), a=("a", "mean"), c=("c", "mean"), e=("e", "mean")).reset_index()
    g2 = T.groupby(["rec", "bin"]).agg(el=("elev_s", "median")).reset_index()
    g = g1.merge(g2, on=["rec", "bin"], how="outer"); rows = []
    for b, x in g.groupby("bin"):
        if x.rec.nunique() < 3: continue
        rows.append(dict(bin=b, n_rec=x.rec.nunique(), rate=x.rate.mean(), a=x.a.mean(), a_sem=x.a.sem(), c=x.c.mean(), e=x.e.mean(), e_sem=x.e.sem(), el=x.el.mean(), el_sem=x.el.sem()))
    return pd.DataFrame(rows).sort_values("bin")


def cross(r, y, thr, d):
    for i in range(1, len(y)):
        a, b = y[i - 1], y[i]
        if np.isnan(a) or np.isnan(b): continue
        if (d == "down" and a > thr >= b) or (d == "up" and a < thr <= b): return r[i - 1] + (thr - a) * (r[i] - r[i - 1]) / (b - a)
    return np.nan


def needed(S):
    r = S.rate.values
    return dict(amp_below_3sigma=cross(r, S.a.values, 3.0, "down"), excess_halved=cross(r, S.e.values, 0.5 * S.e.values[0], "down"),
                trough_1=cross(r, S.el.values, 1.0, "up"), trough_2=cross(r, S.el.values, 2.0, "up"), trough_3=cross(r, S.el.values, 3.0, "up"))


S = curves(E, T); S.to_csv(OUT + "/curves_sigma.csv", index=False); pt = needed(S)
recs = sorted(E.rec.unique()); bs = []
for _ in range(1000):
    sel = list(rng.choice(recs, len(recs)))
    Eb = pd.concat([E[E.rec == r].assign(rec=f"{r}#{i}") for i, r in enumerate(sel)]); Tb = pd.concat([T[T.rec == r].assign(rec=f"{r}#{i}") for i, r in enumerate(sel)])
    try: bs.append(needed(curves(Eb, Tb)))
    except Exception: pass
B = pd.DataFrame(bs); ci = {k: np.nanpercentile(B[k], [2.5, 97.5]) if B[k].notna().sum() > 50 else [np.nan, np.nan] for k in pt}
RT = pd.DataFrame([dict(criterion=k, rate_hz=v, lo=ci[k][0], hi=ci[k][1]) for k, v in pt.items()]); RT.to_csv(OUT + "/required_rates_sigma.csv", index=False)
pd.set_option("display.width", 200); print(S.round(2).to_string(index=False)); print(RT.round(2).to_string(index=False))
print("sigma (z units): median %.2f, IQR %s over %d recordings" % (sig.median(), sig.quantile([.25, .75]).round(2).tolist(), len(sig)))

plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42})
RED, INK, MUTED = "#d62728", "#222222", "#8c8c8c"
f, ax = plt.subplots(1, 3, figsize=(175 / 25.4, 52 / 25.4), gridspec_kw=dict(wspace=0.5))
a = ax[0]
a.errorbar(S.rate, S.a, S.a_sem, color=RED, marker="o", ms=2.5, lw=0.9, capsize=1, label="CS increment")
a.plot(S.rate, S.c, color=MUTED, marker="s", ms=2.2, lw=0.9, ls="--", label="chance (control time)")
a.axhline(3, color=INK, lw=0.5, ls=":"); a.text(a.get_xlim()[1], 3.1, "3 σ", ha="right", va="bottom")
for _, r in S.iterrows(): a.text(r.rate, -0.30, f"{int(r.n_rec)}", transform=a.get_xaxis_transform(), ha="center", va="top", color=MUTED, fontsize=5)
a.text(-0.03, -0.30, "n rec.", transform=a.transAxes, ha="right", va="top", color=MUTED, fontsize=5)
a.set_ylim(-0.5, None); a.set_xlabel("Preceding CS rate (Hz, 2 s)"); a.set_ylabel("Calcium added by a CS (σ)"); a.set_title("Amplitude of later CSs"); a.legend(frameon=False, loc="upper right")
a = ax[1]
a.errorbar(S.rate, S.el, S.el_sem, color=INK, marker="o", ms=2.5, lw=0.9, capsize=1)
for X, ls in ((1, ":"), (2, "--"), (3, "-.")): a.axhline(X, color=MUTED, lw=0.5, ls=ls)
a.set_xlabel("Preceding CS rate (Hz, 2 s)"); a.set_ylabel("Trough between CSs above low-rate level (σ)"); a.set_title("Sustained level")
a = ax[2]; a.axis("off"); a.text(0, 1, "Rate needed (95% CI)", va="top", fontsize=8)
nm = {"amp_below_3sigma": "CS increment drops below 3 σ", "excess_halved": "CS increment above chance halves", "trough_1": "trough elevated by 1 σ", "trough_2": "trough elevated by 2 σ", "trough_3": "trough elevated by 3 σ"}
a.text(0, 0.86, "\n".join(f"{nm[r.criterion]}:\n   {r.rate_hz:.2f} Hz  [{r.lo:.2f}, {r.hi:.2f}]" for r in RT.itertuples()), va="top", linespacing=1.4)
for ext in ("svg", "png", "pdf"): f.savefig(OUT + f"/sustain_regime_sigma.{ext}", dpi=200, bbox_inches="tight")
print("saved")
