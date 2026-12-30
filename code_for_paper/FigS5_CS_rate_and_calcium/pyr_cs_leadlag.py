"""Order-in-time check: does the calcium floor rise AFTER a rise in CS rate (and not before)? READ-ONLY on the data.
Per recording: 1-s bins; CS count per bin; floor = 20th percentile of the z-calcium inside each 1-s bin (no smoothing across bins).
Events: onset of a high-rate stretch (mean CS rate of the next 3 bins >= 1.5 Hz AND of the previous 3 bins <= 0.5 Hz; events >= 8 s apart)
        and the mirror offset (previous 3 bins >= 1.5 Hz, next 3 bins <= 0.5 Hz). Bins with > 50 % masked voltage samples are invalid.
Traces are aligned on the event bin, baseline = mean of bins -5..-3 (before the rate change), averaged within a recording, then across
recordings (unit = recording). Cross-correlation: per recording, Pearson r between CS rate (3-bin mean) and floor at lags -6..+8 s.
Output: <relaxed folder>/claims_figure_v2/leadlag.pkl
"""
import os, sys, pickle
import numpy as np, pandas as pd
os.environ["CS_ISO"] = "relaxed"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyr_cs_calcium_sustain as m

ROOT = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_z_relaxed"
OUT = ROOT + "/claims_figure_v2"; os.makedirs(OUT, exist_ok=True)
win = pd.read_csv(ROOT + "/part1_CS_rate_for_sustained_calcium/1C_4s_windows.csv"); win["rec"] = win.cid + "|" + win.cell_state


def n_nonoverlap(t0):
    n, last = 0, -np.inf
    for t in np.sort(np.asarray(t0)):
        if t >= last + 4.0: n += 1; last = t
    return n


_n = win[win.cs_rate < 0.5].groupby("rec").t0.apply(n_nonoverlap)
KEEP = set(_n[_n >= 2].index)                                   # same recording filter as the claims figure
LAGS = np.arange(-6, 9)
REL = np.arange(-6, 9)                                           # bins relative to the event bin
cells = [c for c in m.load_all() if c["cid"] + "|" + c["brain_state"] in KEEP]
print("recordings:", len(cells))
ev = {"onset": [], "offset": []}; xc = []
for c in cells:
    sr, vsr = c["cal_sr"], c["vol_sr"]; T = int(np.floor(c["T"]))
    z = (c["cal"] - c["base"]) / c["noise"]
    cnt = np.histogram(c["cs_t"], bins=np.arange(0, T + 1))[0].astype(float)
    fl = np.full(T, np.nan); ok = np.zeros(T, bool); vv = np.asarray(c["vol_valid"], bool)
    for b in range(T):
        seg = z[int(b * sr):int((b + 1) * sr)]
        if np.isfinite(seg).sum() >= 0.5 * sr: fl[b] = np.nanpercentile(seg, m.FLOOR_PCT)
        v = vv[int(b * vsr):int((b + 1) * vsr)]; ok[b] = v.size > 0 and v.mean() > 0.5
    cnt[~ok] = np.nan; fl[~ok] = np.nan
    pre = lambda i: np.nanmean(cnt[i - 3:i]); nxt = lambda i: np.nanmean(cnt[i:i + 3])
    for kind in ("onset", "offset"):
        idx, last = [], -99
        for i in range(8, T - 9):
            a, b = (pre(i), nxt(i)) if kind == "onset" else (nxt(i), pre(i))      # a = low side, b = high side
            if np.isfinite(a) and np.isfinite(b) and a <= 0.5 and b >= 1.5 and i - last >= 8:
                idx.append(i); last = i
        trs = []
        for i in idx:
            f_, c_ = fl[i + REL], cnt[i + REL]
            if np.isfinite(f_).sum() >= 12 and np.isfinite(c_).sum() >= 12:
                base_i = (REL >= -5) & (REL <= -3)
                trs.append((f_ - np.nanmean(f_[base_i]), c_ - np.nanmean(c_[base_i])))
        if trs:
            ev[kind].append(dict(rec=c["cid"] + "|" + c["brain_state"], n=len(trs), floor=np.nanmean([t[0] for t in trs], 0), cs=np.nanmean([t[1] for t in trs], 0)))
    cs3 = pd.Series(cnt).rolling(3, center=True, min_periods=2).mean().to_numpy()
    row = []
    for L in LAGS:
        a = cs3[max(0, -L):T - max(0, L)]; b = fl[max(0, L):T - max(0, -L)]       # floor at t+L vs CS rate at t
        k = np.isfinite(a) & np.isfinite(b)
        row.append(np.corrcoef(a[k], b[k])[0, 1] if k.sum() > 20 and a[k].std() > 0 and b[k].std() > 0 else np.nan)
    xc.append(row)
xc = np.array(xc)
res = dict(REL=REL, LAGS=LAGS, events=ev, xcorr=xc, recs=[c["cid"] + "|" + c["brain_state"] for c in cells])
pickle.dump(res, open(OUT + "/leadlag.pkl", "wb"))
for k in ev:
    F = np.array([e["floor"] for e in ev[k]]); C = np.array([e["cs"] for e in ev[k]])
    print(k, "recordings:", len(F), "events:", sum(e["n"] for e in ev[k]))
    print("  mean floor change by bin (z):", dict(zip(REL.tolist(), np.nanmean(F, 0).round(2).tolist())))
bestlag = LAGS[np.nanargmax(xc, 1)]
print("xcorr peak lag per recording: median %.1f s, IQR %s; mean r at lag 0 %.2f, peak %.2f" % (np.median(bestlag), np.percentile(bestlag, [25, 75]), np.nanmean(xc[:, LAGS == 0]), np.nanmean(np.nanmax(xc, 1))))
print("mean r by lag:", dict(zip(LAGS.tolist(), np.nanmean(xc, 0).round(2).tolist())))
