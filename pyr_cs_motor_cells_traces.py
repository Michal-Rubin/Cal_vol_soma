"""Plot EVERY motor recording (one subplot/file each) for choosing the example cell. READ-ONLY on the data.
Calcium trace, CS ticks and the motor/rest bar all use the same mask (voltage mask = calcium mask, verified): masked frames are NaN
in the calcium trace and floor, the motor bar is blanked there, and masked stretches are shaded grey in every row.
Also checks that MotorId.csv has the same length as the voltage trace (it is truncated / padded in the analysis if not).
Output: <relaxed folder>/claims_figure/motor_cells/
"""
import os, sys, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.environ["CS_ISO"] = "relaxed"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyr_cs_calcium_sustain as m

OUT = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_z_relaxed/claims_figure/motor_cells"
os.makedirs(OUT, exist_ok=True)
WIN_TBL = pd.read_csv("Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_z_relaxed/part1_CS_rate_for_sustained_calcium/1C_4s_windows.csv")
CS_COL, INK, MUTED, MOTOR = "#d62728", "#222222", "#8c8c8c", "#E69F00"
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42})

cells = [c for c in m.load_all() if c["is_motor"] and c["motor_bin"] is not None]
print("motor recordings:", len(cells))


def runs(mask):
    """(start, end) in samples of the True runs of a boolean array"""
    d = np.diff(np.r_[0, mask.astype(int), 0]); return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def high_intervals(cs_t, T, win_s=4.0, step=0.5, thr=1.5):
    ts = np.arange(0, T - win_s + 1e-9, step)
    raw = [(t, t + win_s) for t in ts if np.sum((cs_t >= t) & (cs_t < t + win_s)) / win_s >= thr]
    iv = []
    for a0, a1 in raw:
        if iv and a0 <= iv[-1][1]: iv[-1] = (iv[-1][0], max(iv[-1][1], a1))
        else: iv.append((a0, a1))
    return iv


data, rows = {}, []
for c in cells:
    sr, vsr = c["cal_sr"], c["vol_sr"]
    z = (c["cal"] - c["base"]) / c["noise"]
    floor = (pd.Series(c["cal"]).rolling(int(2 * sr), center=True, min_periods=int(sr)).quantile(m.FLOOR_PCT / 100).to_numpy() - c["base"]) / c["noise"]
    vvalid = np.asarray(c["vol_valid"], bool)                       # voltage mask (True = valid) used for the spikes
    cvalid = np.isfinite(c["cal"])                                    # calcium mask (NaN = masked)
    mb = np.asarray(c["motor_bin"], float)
    n = min(mb.size, vvalid.size); mb = mb[:n]; vv = vvalid[:n]
    mb_masked = np.where(vv, mb, np.nan)                              # motor labels blanked exactly where the voltage mask is False
    # agreement of the two masks on a common time axis
    ci = np.clip((np.arange(vvalid.size) / vsr * sr).astype(int), 0, cvalid.size - 1)
    agree = float(np.mean(vvalid == cvalid[ci]))
    mid = os.path.join(os.path.dirname(c["folder"]), "Sync", "MotorId.csv")
    mraw = pd.read_csv(mid, header=None).shape[0] if os.path.isfile(mid) else -1
    g = WIN_TBL[(WIN_TBL.cid == c["cid"]) & (WIN_TBL.cell_state == c["brain_state"])]
    lo, hi = g[g.cs_rate < 0.5].floor_z, g[g.cs_rate >= 1.5].floor_z
    rows.append(dict(cid=c["cid"], state=c["brain_state"], T_s=c["T"], n_cs=c["cs_t"].size, vol_len=vvalid.size, motorid_len=mraw, vol_masked_pct=100 * (1 - vv.mean()),
                     cal_masked_pct=100 * (1 - cvalid.mean()), mask_agreement_pct=100 * agree, floor_lowCS=lo.mean(), n_lo=len(lo), floor_highCS=hi.mean(), n_hi=len(hi),
                     rho=(g.cs_rate.corr(g.floor_z, method="spearman") if len(g) > 5 else np.nan), path=c["folder"]))
    data[c["cid"]] = dict(cal_z=z, floor_z=floor, cs_t=c["cs_t"], ss_t=c["ss_t"], vol_valid=vvalid, cal_valid=cvalid, motor_bin=mb, motor_masked=mb_masked,
                          cal_sr=sr, vol_sr=vsr, T=c["T"], noise=c["noise"], path=c["folder"])
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, "motor_recordings_table.csv"), index=False)
pickle.dump(data, open(os.path.join(OUT, "motor_cells_data.pkl"), "wb"))
print(tab.drop(columns="path").round(2).to_string(index=False))


def draw(fig, rect, e, title):
    ax = fig.add_axes(rect); ax.axis("off")
    cal = ax.inset_axes([0, 0.42, 1, 0.50]); cs = ax.inset_axes([0, 0.26, 1, 0.12], sharex=cal); mo = ax.inset_axes([0, 0.14, 1, 0.07], sharex=cal)
    t = np.arange(e["cal_z"].size) / e["cal_sr"]; T = e["T"]
    mrun = [(a / e["vol_sr"], b / e["vol_sr"]) for a, b in runs(~e["vol_valid"])]          # masked stretches (voltage mask; identical to calcium mask)
    for a0, a1 in high_intervals(e["cs_t"], T): cal.axvspan(a0, a1, color=CS_COL, alpha=0.10, lw=0)
    for a in (cal, cs, mo):
        for a0, a1 in mrun: a.axvspan(a0, a1, facecolor="#cfcfcf", edgecolor="#8c8c8c", hatch="////", lw=0, alpha=0.6, zorder=0.5)
    cal.plot(t, e["cal_z"], color="#9a9a9a", lw=0.4); cal.plot(t, e["floor_z"], color=INK, lw=1.0)
    cal.axhline(0, color=MUTED, lw=0.4, ls=":"); cal.set_ylabel("Calcium (z)"); cal.set_xlim(0, T); cal.tick_params(labelbottom=False)
    lo, hi = np.nanpercentile(e["cal_z"], [0.5, 99.8]); cal.set_ylim(lo, hi + 0.15 * (hi - lo))
    cs.vlines(e["cs_t"], 0, 1, color=CS_COL, lw=0.5); cs.set_ylim(0, 1); cs.set_yticks([]); cs.tick_params(labelbottom=False, length=0)
    for s in ("left", "bottom"): cs.spines[s].set_visible(False)
    cs.text(-0.012, 0.5, "CS", transform=cs.transAxes, ha="right", va="center", color=CS_COL)
    tv = np.arange(e["motor_masked"].size) / e["vol_sr"]
    mo.fill_between(tv, 0, 1, where=np.nan_to_num(e["motor_masked"]) > 0, color=MOTOR, lw=0, step="mid")
    mo.set_ylim(0, 1); mo.set_yticks([]); mo.spines["left"].set_visible(False); mo.set_xlabel("Time (s)")
    mo.text(-0.012, 0.5, "motor", transform=mo.transAxes, ha="right", va="center", color=MOTOR)
    cal.set_title(title, fontsize=6, loc="left")


# one file per recording + one overview
for i, r in tab.iterrows():
    e = data[r.cid]
    ttl = f"{r.cid} ({r.state}) | {r.n_cs} CSs | floor {r.floor_lowCS:.1f} z at CS<0.5 Hz (n={r.n_lo}) vs {r.floor_highCS:.1f} z at CS>=1.5 Hz (n={r.n_hi}) | rho {r.rho:.2f} | masked {r.vol_masked_pct:.0f}%"
    f = plt.figure(figsize=(175 / 25.4, 50 / 25.4)); draw(f, [14 / 175, 4 / 50, 153 / 175, 40 / 50], e, ttl)
    for ext in ("svg", "png"): f.savefig(os.path.join(OUT, f"motor_cell_{i + 1}_{r.cid}.{ext}"), dpi=200)
    plt.close(f)
H = 52 * len(tab) + 4
f = plt.figure(figsize=(175 / 25.4, H / 25.4))
for i, r in tab.iterrows():
    e = data[r.cid]
    ttl = f"[{i + 1}] {r.cid} ({r.state}) | {r.n_cs} CSs | floor {r.floor_lowCS:.1f} z at CS<0.5 Hz vs {r.floor_highCS:.1f} z at CS>=1.5 Hz | rho {r.rho:.2f} | masked {r.vol_masked_pct:.0f}%"
    draw(f, [14 / 175, 1 - (4 + 52 * i + 42) / H, 153 / 175, 42 / H], e, ttl)
for ext in ("svg", "png"): f.savefig(os.path.join(OUT, f"all_motor_cells_overview.{ext}"), dpi=150)
print("saved to", OUT)
