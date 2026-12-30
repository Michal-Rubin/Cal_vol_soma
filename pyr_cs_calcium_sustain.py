"""Complex-spike (CS) rate vs sustained calcium, and motor->rest transitions (pyramidal cells).

READ-ONLY on the data: PyrAll.csv and the v9 spike pkls are only read (same loader as
pyr_brainS_charectrizaion.ipynb). All outputs go to OUT_DIR (a new folder).

Part 1A  residual calcium vs inter-CS interval + summation within CS trains
Part 1B  single-CS calcium kernel (isolated CSs) -> linear model -> required CS rate
Part 1C  4-s windows (2-s step): calcium floor vs CS rate (Hill fit, threshold, logistic)
Part 2   motor->rest (and rest->motor) transitions: CS rate, SS rate, calcium, floor,
         tau / t1/2 / lag, random-time control, kernel-model check, state-space loop
"""
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter1d
from scipy import stats

warnings.filterwarnings("ignore")

REPO_DIR = r"z:\Adam-Lab-Shared\Data\Michal_Rubin\code\cal_vol_soma"
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
import pyr_suite2p_based as psb  # noqa: E402
import pyr_event_cal3_pipeline as pe3  # noqa: E402

PYRALL_CSV = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv"
OUT_DIR = os.environ.get("CS_OUT_DIR", "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain")

# ---------------- parameters ----------------
WIN_S, STEP_S = 4.0, 2.0          # Part 1C window
FLOOR_PCT = 20                    # percentile used as "calcium floor"
Z_THR = float(os.environ.get("CS_ZTHR", "2.0"))   # cutoff in z: "raised floor" = floor > floor0 + Z_THR; critical ISI = residual falls below Z_THR; required-rate criterion
ISO_PRE, ISO_POST = 2.0, 3.0      # isolated CS: no other CS in [-2, +3] s
SS_ISO = None                     # (pre, post) s: also require no simple spike in [-pre, +post]; None = off
_RULE = os.environ.get("CS_ISO", "old")   # old | relaxed | strict  (set before running to change the kernel isolation rule)
if _RULE == "relaxed":
    ISO_PRE, ISO_POST, SS_ISO = 0.5, 1.0, (0.5, 1.0)
elif _RULE == "strict":
    ISO_PRE, ISO_POST, SS_ISO = 1.0, 2.0, (1.0, 2.0)
TRAIN_GAP = 2.0                   # CS train breaks at ISI > 2 s
GRID = np.arange(-5.0, 10.0 + 1e-9, 0.25)  # Part 2 bin starts
BIN = 0.25
PRE_WIN, POST_WIN, LATE_WIN = (-3.0, -0.5), (2.0, 6.0), (6.0, 10.0)
MIN_PRE_STATE, MIN_POST_STATE = 3.0, 5.0
N_CTRL_PER_TRANS = 20
RNG = np.random.default_rng(0)

STATE_COLORS = {"anst": "#0072B2", "awake": "#009E73", "motor": "#E69F00", "rest": "#56B4E9"}
CS_COLOR = "#d62728"
SS_COLOR = "#000000"
CAL_COLOR = getattr(pe3, "CALCIUM_TRACE_COLOR", "#7b3294")
GREY = "#9a9a9a"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.0, "svg.fonttype": "none", "pdf.fonttype": 42,
})


def savefig(fig, sub, name):
    d = os.path.join(OUT_DIR, sub)
    os.makedirs(d, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(d, name + ".svg"))
    fig.savefig(os.path.join(d, name + ".png"), dpi=300)
    plt.close(fig)


def sem(x, axis=0):
    x = np.asarray(x, float)
    n = np.sum(np.isfinite(x), axis=axis)
    return np.nanstd(x, axis=axis, ddof=1) / np.sqrt(np.maximum(n, 1))


# ---------------- helpers copied from pyr_brainS_charectrizaion.ipynb ----------------
def canonical_lookup(pyrall_csv):
    db = pd.read_csv(pyrall_csv).dropna(subset=["Link"])
    out = {}
    for _, row in db.iterrows():
        link = str(row["Link"]).strip()
        if not link:
            continue
        mice = str(row.get("Mice", "")).strip().lower()
        fm = re.search(r"fov[\s_-]*(\d+)", link, flags=re.I)
        cm = re.search(r"cell[\s_-]*(\d+)", link, flags=re.I)
        out[link.lower()] = f"{mice}__{'fov' + fm.group(1) if fm else 'fov?'}__{'cell' + cm.group(1) if cm else 'cell?'}"
    return out


def load_motor_id_binary(cell_folder, vol_len):
    p = os.path.join(os.path.dirname(cell_folder), "Sync", "MotorId.csv")
    if not os.path.isfile(p):
        return None
    raw = pd.read_csv(p, header=None).iloc[:, 0].to_numpy(dtype=float)
    b = (raw >= 0.5).astype(int)
    n = int(vol_len)
    if b.size >= n:
        return b[:n]
    out = np.zeros(n, dtype=int)
    out[: b.size] = b
    out[b.size:] = b[-1] if b.size else 0
    return out


def merge_short(bounds, min_frames):
    if not bounds:
        return bounds
    merged = [list(bounds[0])]
    for v0, v1 in bounds[1:]:
        if (v1 - v0 + 1) < min_frames and merged:
            merged[-1][1] = v1
        else:
            merged.append([v0, v1])
    if len(merged) > 1 and (merged[0][1] - merged[0][0] + 1) < min_frames:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    return [tuple(x) for x in merged]


def build_state_chunks(cell, vol_len, vol_sr):
    bs = str(cell.get("brain_state", "")).strip().lower()
    vol_len = int(vol_len)
    if not cell.get("is_motor", False):
        return [{"brain_state": bs, "v0": 0, "v1": vol_len - 1}], None
    mb = load_motor_id_binary(cell["cell_path"], vol_len)
    if mb is not None:
        ch = np.flatnonzero(np.diff(mb) != 0) + 1
        bounds, start = [], 0
        for ci in ch:
            bounds.append((start, int(ci) - 1))
            start = int(ci)
        bounds.append((start, vol_len - 1))
        bounds = merge_short(bounds, int(round(vol_sr)))
        chunks = [{"brain_state": "motor" if np.mean(mb[a:b + 1]) >= 0.5 else "rest", "v0": a, "v1": b}
                  for a, b in bounds if b >= a]
        if chunks:
            return chunks, mb
    cp, _ = psb._extract_changepoints(cell["cell_path"])
    vb = psb._segment_bounds_from_changepoints(vol_len, cp) if cp else []
    if not vb:
        return [{"brain_state": "motor", "v0": 0, "v1": vol_len - 1}], None
    sfx = psb._state_suffix_order(len(vb))
    chunks = [{"brain_state": "motor" if s.startswith("m") else "rest", "v0": int(a), "v1": int(b)}
              for (a, b), s in zip(vb, sfx)]
    mb = np.zeros(vol_len, dtype=int)
    for c in chunks:
        if c["brain_state"] == "motor":
            mb[c["v0"]:c["v1"] + 1] = 1
    return chunks, mb


# ---------------- load ----------------
def load_all():
    canon = canonical_lookup(PYRALL_CSV)
    cells = psb.load_cells_with_spike_pkls(db_path=PYRALL_CSV, motor_mode="full", spike_source="v9")
    out = []
    for cell in cells:
        if not cell.get("loaded", False) or not cell.get("states"):
            continue
        st = cell["states"][0]
        d_raw = st.get("spike_pkl_data")
        if d_raw is None:
            continue
        tv = np.asarray(d_raw.get("trace_vol", []), float).ravel()
        if tv.size == 0:
            continue
        folder = cell["cell_path"]
        vmask = pe3._read_bool_mask_csv(os.path.join(folder, "volMask.csv"), len(tv))
        tvm = pe3._apply_mask_to_trace(tv, vmask)
        d = pe3._filter_payload_spikes_by_mask(d_raw, vmask)
        cal = np.asarray(st["calDffMasked"], float).ravel()
        vol_sr, cal_sr = float(cell["vol_sr_hz"]), float(cell["cal_sr_hz"])
        events = pe3.build_events_no_plateau(d)
        cs_t, ss_t = [], []
        for ev in events:
            fs = int(ev.first_spike)
            if fs < 0 or fs >= tvm.size or not np.isfinite(tvm[fs]):
                continue
            (cs_t if ev.event_type == "complex" else ss_t).append(fs / vol_sr)
        chunks, mb = build_state_chunks(cell, tvm.size, vol_sr)
        ok = cal[np.isfinite(cal)]
        if ok.size < 100:
            continue
        dif = np.diff(ok)
        noise = 1.4826 * np.median(np.abs(dif - np.median(dif))) / np.sqrt(2)
        if os.environ.get("CS_ZMODE", "pipeline") == "legacy":      # old units: 10th percentile / frame-to-frame noise
            zc, zs = float(np.nanpercentile(cal, 10)), float(noise)
        else:                                                         # same z as pyr_event_cal3: (x - P20) / SD(0.5 Hz high-passed trace)
            _zst = pe3._global_ztrace_p8(cal, cal_sr, return_stats=True)[1]
            zc, zs = float(_zst["center"]), float(_zst["sigma"])
        out.append(dict(
            folder=folder, label=os.path.basename(folder.rstrip("\\/")),
            cid=canon.get(folder.lower(), folder),
            brain_state=str(cell.get("brain_state", "")).strip().lower(),
            is_motor=bool(cell.get("is_motor", False)),
            vol_sr=vol_sr, cal_sr=cal_sr, cal=cal, vol_valid=np.isfinite(tvm),
            cs_t=np.sort(np.asarray(cs_t)), ss_t=np.sort(np.asarray(ss_t)),
            chunks=chunks, motor_bin=mb,
            base=zc, noise=float(max(zs, 1e-6)),
            T=tvm.size / vol_sr,
        ))
    return out


def cal_mean(c, t0, t1):
    i0 = int(np.floor(t0 * c["cal_sr"]))
    i1 = int(np.ceil(t1 * c["cal_sr"]))
    i0, i1 = max(i0, 0), min(i1, c["cal"].size)
    if i1 <= i0:
        return np.nan
    seg = c["cal"][i0:i1]
    return float(np.nanmean(seg)) if np.isfinite(seg).any() else np.nan


def state_at(c, t):
    v = int(t * c["vol_sr"])
    for ch in c["chunks"]:
        if ch["v0"] <= v <= ch["v1"]:
            return ch["brain_state"]
    return c["brain_state"]


# ======================= PART 1B (first: kernel feeds the rest) =======================
def exp_decay(t, a, tau):
    return a * np.exp(-t / tau)


def part1b_kernels(cells):
    rows, stas = [], {}
    pre_n = None
    for c in cells:
        sr, cs = c["cal_sr"], c["cs_t"]
        iso = []
        for i, t in enumerate(cs):
            prev_ok = i == 0 or t - cs[i - 1] > ISO_PRE
            next_ok = i == len(cs) - 1 or cs[i + 1] - t > ISO_POST
            ss_ok = SS_ISO is None or not np.any((c["ss_t"] >= t - SS_ISO[0]) & (c["ss_t"] <= t + SS_ISO[1]))
            if prev_ok and next_ok and ss_ok:
                iso.append(t)
        n_pre, n_post = int(round(1.0 * sr)), int(round(3.0 * sr))
        segs = []
        for t in iso:
            i = int(round(t * sr))
            if i - n_pre < 0 or i + n_post > c["cal"].size:
                continue
            s = c["cal"][i - n_pre:i + n_post]
            if np.isfinite(s).mean() < 0.8:
                continue
            s = s - np.nanmean(s[n_pre - int(0.5 * sr):n_pre])
            segs.append(s)
        r = dict(cid=c["cid"], label=c["label"], brain_state=c["brain_state"], n_iso=len(segs),
                 A=np.nan, tau=np.nan, noise=c["noise"])
        if len(segs) >= 3:
            sta = np.nanmean(np.vstack(segs), axis=0)
            tt = (np.arange(sta.size) - n_pre) / sr
            stas[c["cid"] + "|" + c["label"]] = (tt, sta, c["brain_state"])
            post = (tt >= 0) & (tt <= 0.5)
            ip = np.flatnonzero(post)[np.nanargmax(sta[post])]
            A = float(sta[ip])
            m = tt >= tt[ip]
            y, x = sta[m], tt[m] - tt[ip]
            ok = np.isfinite(y)
            try:
                p, _ = curve_fit(exp_decay, x[ok], y[ok], p0=(max(A, 1e-3), 0.5),
                                 bounds=([0, 0.02], [np.inf, 10]))
                r.update(A=float(p[0]), tau=float(p[1]))
            except Exception:
                pass
        if np.isfinite(r["A"]) and r["A"] > 0:
            th = Z_THR * c["noise"]
            r["rate_req_2sd_hz"] = 1.0 / (r["tau"] * np.log(1 + r["A"] / th))
            r["rate_req_halfA_hz"] = 1.0 / (r["tau"] * np.log(3.0))
        c["A"], c["tau"] = r["A"], r["tau"]
        rows.append(r)
    return pd.DataFrame(rows), stas


def model_prediction(c):
    """Linear model: calcium = b0 + sum_k A*exp(-(t-t_k)/tau) over CSs."""
    if not (np.isfinite(c.get("A", np.nan)) and np.isfinite(c.get("tau", np.nan))):
        return None
    sr, n = c["cal_sr"], c["cal"].size
    imp = np.zeros(n)
    idx = np.round(c["cs_t"] * sr).astype(int)
    idx = idx[(idx >= 0) & (idx < n)]
    np.add.at(imp, idx, 1.0)
    k = c["A"] * np.exp(-np.arange(int(10 * c["tau"] * sr) + 1) / sr / c["tau"])
    pred = np.convolve(imp, k)[:n]
    b0 = np.nanmedian(c["cal"] - pred)
    return pred + b0


# ======================= PART 1A =======================
def part1a(cells):
    pair_rows, train_rows = [], []
    for c in cells:
        cs = c["cs_t"]
        if cs.size < 2:
            continue
        for i in range(1, cs.size):
            isi = cs[i] - cs[i - 1]
            v = cal_mean(c, cs[i] - 0.1, cs[i])
            pair_rows.append(dict(cid=c["cid"], label=c["label"], brain_state=state_at(c, cs[i]),
                                  isi_s=isi, resid_dff=v - c["base"], resid_z=(v - c["base"]) / c["noise"]))
        # trains
        start = 0
        for i in range(1, cs.size + 1):
            if i == cs.size or cs[i] - cs[i - 1] > TRAIN_GAP:
                tr = cs[start:i]
                if tr.size >= 3:
                    misi = float(np.mean(np.diff(tr)))
                    for n, t in enumerate(tr[:8], start=1):
                        v = cal_mean(c, t - 0.1, t)
                        train_rows.append(dict(cid=c["cid"], label=c["label"], n=n, mean_isi_s=misi,
                                               onset_z=(v - c["base"]) / c["noise"]))
                start = i
    return pd.DataFrame(pair_rows), pd.DataFrame(train_rows)


ISI_EDGES = np.logspace(np.log10(0.05), np.log10(20), 13)


def isi_crit_per_cell(pairs):
    rows = []
    centers = np.sqrt(ISI_EDGES[:-1] * ISI_EDGES[1:])
    for cid, g in pairs.groupby("cid"):
        b = pd.cut(g["isi_s"], ISI_EDGES, labels=False)
        m = g.groupby(b)["resid_z"].mean().reindex(range(len(centers)))
        crit = np.nan
        vals = m.to_numpy()
        for j in range(len(vals)):
            if np.isfinite(vals[j]) and vals[j] < Z_THR:
                # need above-threshold somewhere before to call it a crossing
                prev = vals[:j][np.isfinite(vals[:j])]
                if prev.size and prev[-1] >= Z_THR:
                    jp = np.flatnonzero(np.isfinite(vals[:j]))[-1]
                    x0, x1 = np.log(centers[jp]), np.log(centers[j])
                    f = (prev[-1] - Z_THR) / (prev[-1] - vals[j])
                    crit = float(np.exp(x0 + f * (x1 - x0)))
                elif not prev.size:
                    crit = np.nan
                break
        rows.append(dict(cid=cid, isi_crit_s=crit, rate_crit_hz=1 / crit if np.isfinite(crit) else np.nan,
                         n_pairs=len(g)))
    return pd.DataFrame(rows), centers


# ======================= PART 1C =======================
def hill(r, y0, ymax, r50, n):
    r = np.maximum(r, 0)
    return y0 + ymax * r ** n / (r ** n + r50 ** n)


def part1c(cells):
    rows = []
    for c in cells:
        lag = float(np.clip(c.get("tau", np.nan), 0, 1.0)) if np.isfinite(c.get("tau", np.nan)) else 0.5
        sr, vsr = c["cal_sr"], c["vol_sr"]
        for t0 in np.arange(0, c["T"] - WIN_S - lag, STEP_S):
            v0, v1 = int(t0 * vsr), int((t0 + WIN_S) * vsr)
            vv = c["vol_valid"][v0:v1]
            i0, i1 = int((t0 + lag) * sr), int((t0 + lag + WIN_S) * sr)
            seg = c["cal"][i0:i1]
            if vv.size == 0 or seg.size == 0 or vv.mean() < 0.8 or np.isfinite(seg).mean() < 0.8:
                continue
            dur = vv.sum() / vsr
            ncs = int(np.sum((c["cs_t"] >= t0) & (c["cs_t"] < t0 + WIN_S)))
            nss = int(np.sum((c["ss_t"] >= t0) & (c["ss_t"] < t0 + WIN_S)))
            fl = np.nanpercentile(seg, FLOOR_PCT) - c["base"]
            rows.append(dict(cid=c["cid"], label=c["label"], cell_state=c["brain_state"],
                             state=state_at(c, t0 + WIN_S / 2), t0=t0, cs_rate=ncs / dur, ss_rate=nss / dur,
                             floor_dff=fl, floor_z=fl / c["noise"],
                             mean_z=(np.nanmean(seg) - c["base"]) / c["noise"]))
    win = pd.DataFrame(rows)
    fits = []
    import statsmodels.api as sm
    for cid, g in win.groupby("cid"):
        f0 = g.loc[g["cs_rate"] == 0, "floor_z"]
        floor0 = float(f0.median()) if len(f0) >= 3 else float(g["floor_z"].quantile(0.1))
        thr = floor0 + Z_THR
        win.loc[g.index, "high"] = (g["floor_z"] > thr).astype(int)
        r = dict(cid=cid, label=g["label"].iloc[0], cell_state=g["cell_state"].iloc[0], n_win=len(g),
                 floor0_z=floor0, frac_high=float((g["floor_z"] > thr).mean()),
                 r50=np.nan, hill_n=np.nan, ymax=np.nan, r_thresh=np.nan, r_p50_logit=np.nan)
        x, y = g["cs_rate"].to_numpy(), g["floor_z"].to_numpy()
        if (x > 0).sum() >= 8 and np.unique(np.round(x, 3)).size >= 3:
            try:
                p, _ = curve_fit(hill, x, y, p0=(floor0, max(y.max() - floor0, 1), np.median(x[x > 0]), 2),
                                 bounds=([-20, 0, 1e-3, 0.5], [50, 500, 20, 8]), maxfev=20000)
                r.update(r50=p[2], hill_n=p[3], ymax=p[1])
                grid = np.linspace(0, x.max(), 500)
                above = np.flatnonzero(hill(grid, *p) > thr)
                if above.size:
                    r["r_thresh"] = float(grid[above[0]])
                r["_p"] = p
            except Exception:
                pass
        hi = (g["floor_z"] > thr).astype(int)
        if 3 <= hi.sum() <= len(hi) - 3:
            try:
                X = sm.add_constant(g[["cs_rate", "ss_rate"]].to_numpy())
                res = sm.Logit(hi.to_numpy(), X).fit(disp=0)
                b0, b1, b2 = res.params
                if b1 > 0:
                    r["r_p50_logit"] = float(-(b0 + b2 * g["ss_rate"].median()) / b1)
                r["logit_b_cs"], r["logit_p_cs"] = float(b1), float(res.pvalues[1])
                r["logit_b_ss"], r["logit_p_ss"] = float(b2), float(res.pvalues[2])
                r["_logit"] = (b0, b1, b2, g["ss_rate"].median())
            except Exception:
                pass
        fits.append(r)
    fits = pd.DataFrame(fits)
    # pooled logistic: CS rate + per-cell z-scored SS rate
    pooled = {}
    try:
        w = win.dropna(subset=["high"]).copy()
        w["ss_z"] = w.groupby("cid")["ss_rate"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
        X = sm.add_constant(w[["cs_rate", "ss_z"]].to_numpy())
        res = sm.GLM(w["high"].to_numpy(), X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(w["cid"])[0]})
        b0, b1, b2 = res.params
        pooled = dict(b0=b0, b_cs=b1, b_ssz=b2, p_cs=res.pvalues[1], p_ssz=res.pvalues[2],
                      r_p50=-b0 / b1 if b1 > 0 else np.nan)
    except Exception as e:
        pooled = dict(error=str(e))
    return win, fits, pooled


# ======================= PART 2 =======================
def binned_counts(times, t0):
    e = t0 + np.append(GRID, GRID[-1] + BIN)
    return np.histogram(times, e)[0] / BIN


def part2(cells):
    trans_rows, trace_store, ctrl_rows = [], [], []
    for c in cells:
        if not c["is_motor"] or c["motor_bin"] is None or len(c["chunks"]) < 2:
            continue
        sr, vsr = c["cal_sr"], c["vol_sr"]
        floor_tr = pd.Series(c["cal"]).rolling(int(2 * sr), center=True, min_periods=int(sr)).quantile(
            FLOOR_PCT / 100).to_numpy()
        pred = model_prediction(c)
        ctr = GRID + BIN / 2

        def grid_trace(arr, t0, rate=None):
            out = np.full(GRID.size, np.nan)
            for k, g0 in enumerate(GRID):
                i0, i1 = int((t0 + g0) * sr), int((t0 + g0 + BIN) * sr)
                if i0 < 0 or i1 > arr.size or i1 <= i0:
                    continue
                s = arr[i0:i1]
                if np.isfinite(s).any():
                    out[k] = np.nanmean(s)
            return out

        def one_event(t0, lo, hi):
            vv = c["vol_valid"]
            valid = np.zeros(GRID.size, bool)
            for k, g0 in enumerate(GRID):
                a, b = t0 + g0, t0 + g0 + BIN
                va, vb = int(a * vsr), int(b * vsr)
                valid[k] = a >= lo and b <= hi and va >= 0 and vb <= vv.size and vv[va:vb].mean() > 0.5
            cs = gaussian_filter1d(binned_counts(c["cs_t"], t0).astype(float), 2)
            ss = gaussian_filter1d(binned_counts(c["ss_t"], t0).astype(float), 2)
            mot = np.array([c["motor_bin"][max(int((t0 + g) * vsr), 0):max(int((t0 + g + BIN) * vsr), 0)].mean()
                            if 0 <= int((t0 + g) * vsr) < c["motor_bin"].size else np.nan for g in GRID])
            tr = dict(cs=cs, ss=ss, motor=mot,
                      cal=(grid_trace(c["cal"], t0) - c["base"]) / c["noise"],
                      floor=(grid_trace(floor_tr, t0) - c["base"]) / c["noise"],
                      pred=((grid_trace(pred, t0) - c["base"]) / c["noise"]) if pred is not None else np.full(GRID.size, np.nan))
            for k in tr:
                tr[k] = np.where(valid, tr[k], np.nan)
            return tr

        def wmean(x, w):
            m = (ctr >= w[0]) & (ctr < w[1])
            return float(np.nanmean(x[m])) if np.isfinite(x[m]).any() else np.nan

        ch = c["chunks"]
        n_trans = {"offset": 0, "onset": 0}
        for k in range(len(ch) - 1):
            a, b = ch[k], ch[k + 1]
            kind = {("motor", "rest"): "offset", ("rest", "motor"): "onset"}.get((a["brain_state"], b["brain_state"]))
            if kind is None:
                continue
            pre_d = (a["v1"] - a["v0"] + 1) / vsr
            post_d = (b["v1"] - b["v0"] + 1) / vsr
            if pre_d < MIN_PRE_STATE or post_d < MIN_POST_STATE:
                continue
            t0 = b["v0"] / vsr
            tr = one_event(t0, a["v0"] / vsr, (b["v1"] + 1) / vsr)
            n_trans[kind] += 1
            row = dict(cid=c["cid"], label=c["label"], kind=kind, t0=t0, pre_state_dur_s=pre_d, post_state_dur_s=post_d)
            for m in tr:
                row[f"{m}_pre"], row[f"{m}_post"] = wmean(tr[m], PRE_WIN), wmean(tr[m], POST_WIN)
                row[f"{m}_delta"] = row[f"{m}_post"] - row[f"{m}_pre"]
            trans_rows.append(row)
            trace_store.append(dict(cid=c["cid"], kind=kind, pre_dur=pre_d, **tr))
        # random-time control inside long homogeneous segments
        for kind, need in (("offset", "rest"), ("onset", "motor")):
            if n_trans[kind] == 0:
                continue
            segs = [s for s in ch if s["brain_state"] == need and (s["v1"] - s["v0"]) / vsr > 12]
            if not segs:
                continue
            for _ in range(N_CTRL_PER_TRANS * n_trans[kind]):
                s = segs[RNG.integers(len(segs))]
                lo, hi = s["v0"] / vsr + 4, (s["v1"] + 1) / vsr - 7
                if hi <= lo:
                    continue
                t0 = RNG.uniform(lo, hi)
                tr = one_event(t0, s["v0"] / vsr, (s["v1"] + 1) / vsr)
                ctrl_rows.append(dict(cid=c["cid"], kind=kind,
                                      cs_delta=wmean(tr["cs"], POST_WIN) - wmean(tr["cs"], PRE_WIN),
                                      floor_delta=wmean(tr["floor"], POST_WIN) - wmean(tr["floor"], PRE_WIN),
                                      cal_delta=wmean(tr["cal"], POST_WIN) - wmean(tr["cal"], PRE_WIN)))
    return pd.DataFrame(trans_rows), trace_store, pd.DataFrame(ctrl_rows)


def norm_trace(x):
    ctr = GRID + BIN / 2
    pre = np.nanmean(x[(ctr >= PRE_WIN[0]) & (ctr < PRE_WIN[1])])
    late = np.nanmean(x[(ctr >= LATE_WIN[0]) & (ctr < LATE_WIN[1])])
    if not (np.isfinite(pre) and np.isfinite(late)) or abs(pre - late) < 1e-9:
        return np.full_like(x, np.nan)
    return (x - late) / (pre - late)


def t_half(xn):
    ctr = GRID + BIN / 2
    m = ctr >= -0.5
    idx = np.flatnonzero(m & np.isfinite(xn) & (xn < 0.5))
    return float(ctr[idx[0]]) if idx.size else np.nan


def tau_fit(xn):
    ctr = GRID + BIN / 2
    m = (ctr >= 0) & np.isfinite(xn)
    if m.sum() < 8:
        return np.nan
    try:
        p, _ = curve_fit(lambda t, a, tau, c0: a * np.exp(-t / tau) + c0, ctr[m], xn[m],
                         p0=(1, 1, 0), bounds=([0, 0.05, -1], [5, 30, 1]), maxfev=20000)
        return float(p[1])
    except Exception:
        return np.nan


# ======================= PLOTS =======================
def plots_part1(kern, stas, pairs, trains, crit, centers, win, fits, pooled, cells):
    sub = "part1_CS_rate_for_sustained_calcium"
    # 1B kernels
    fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.0))
    allk = []
    for key, (tt, sta, bs) in stas.items():
        A = np.nanmax(sta[(tt >= 0) & (tt <= 0.5)])
        if A > 0:
            ax[0].plot(tt, sta / A, color=STATE_COLORS.get(bs, GREY), lw=0.5, alpha=0.6)
            allk.append(np.interp(np.linspace(-1, 3, 121), tt, sta / A))
    if allk:
        allk = np.vstack(allk)
        tg = np.linspace(-1, 3, 121)
        ax[0].plot(tg, np.nanmean(allk, 0), color="k", lw=1.5)
    ax[0].axvline(0, color=GREY, lw=0.5, ls="--")
    ax[0].set_xlabel("Time from isolated CS (s)")
    ax[0].set_ylabel("Norm. ΔF/F")
    ax[0].set_title(f"Single-CS kernel (n={len(stas)} cells)")
    k = kern.dropna(subset=["tau"])
    for i, (bs, g) in enumerate(k.groupby("brain_state")):
        ax[1].scatter(np.full(len(g), i) + RNG.uniform(-0.12, 0.12, len(g)), g["tau"], s=10,
                      color=STATE_COLORS.get(bs, GREY), edgecolor="none")
        ax[1].plot([i - 0.25, i + 0.25], [g["tau"].median()] * 2, color="k", lw=1)
    ax[1].set_xticks(range(k["brain_state"].nunique()))
    ax[1].set_xticklabels(sorted(k["brain_state"].unique()))
    ax[1].set_ylabel("Decay τ (s)")
    ax[1].set_title("Kernel decay")
    savefig(fig, sub, "1B_single_CS_kernel")

    # 1B required rate: theory curve + per-cell values
    fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.0))
    rr = np.linspace(0.01, 10, 400)
    for _, r in k.iterrows():
        x = np.exp(-1 / (rr * r["tau"]))
        ax[0].plot(rr, (r["A"] * x / (1 - x)) / r["noise"], color=STATE_COLORS.get(r["brain_state"], GREY),
                   lw=0.6, alpha=0.7)
    ax[0].axhline(Z_THR, color="k", lw=0.6, ls="--")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Regular CS rate (Hz)")
    ax[0].set_ylabel("Predicted floor (noise SD)")
    ax[0].set_title("Linear summation model")
    for j, col in enumerate(["rate_req_2sd_hz", "rate_req_halfA_hz"]):
        if col in k:
            v = k[col].dropna()
            ax[1].scatter(np.full(len(v), j) + RNG.uniform(-0.12, 0.12, len(v)), v, s=10, color=CS_COLOR,
                          edgecolor="none")
            ax[1].plot([j - 0.25, j + 0.25], [v.median()] * 2, color="k", lw=1)
    ax[1].set_xticks([0, 1])
    ax[1].set_xticklabels(["floor > 2 SD", "floor > A/2"])
    ax[1].set_ylabel("Required CS rate (Hz)")
    ax[1].set_title("Model-derived requirement")
    savefig(fig, sub, "1B_required_rate_from_kernel")

    # 1B model example + residual vs rate
    best = max([c for c in cells if np.isfinite(c.get("tau", np.nan))], key=lambda c: c["cs_t"].size, default=None)
    if best is not None:
        pred = model_prediction(best)
        sr = best["cal_sr"]
        # 60-s stretch with most CSs
        starts = np.arange(0, max(best["T"] - 60, 1), 5)
        cnt = [np.sum((best["cs_t"] >= s) & (best["cs_t"] < s + 60)) for s in starts]
        s0 = starts[int(np.argmax(cnt))]
        i0, i1 = int(s0 * sr), int((s0 + 60) * sr)
        tt = np.arange(i0, i1) / sr - s0
        fig, ax = plt.subplots(2, 1, figsize=(4.6, 2.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 3]))
        cs = best["cs_t"][(best["cs_t"] >= s0) & (best["cs_t"] < s0 + 60)] - s0
        ax[0].eventplot(cs, color=CS_COLOR, lineoffsets=0.5, linelengths=0.8, linewidths=0.6)
        ax[0].set_yticks([])
        ax[0].set_ylabel("CS")
        ax[0].spines["left"].set_visible(False)
        ax[1].plot(tt, best["cal"][i0:i1], color=CAL_COLOR, lw=0.8, label="observed")
        ax[1].plot(tt, pred[i0:i1], color="k", lw=0.8, ls="--", label="linear CS model")
        ax[1].set_xlabel("Time (s)")
        ax[1].set_ylabel("ΔF/F")
        ax[1].legend(frameon=False, loc="upper right")
        ax[0].set_title(f"Example: {best['label']} ({best['brain_state']})")
        savefig(fig, sub, "1B_model_example_trace")

    # model residual vs CS rate in the 4-s windows
    res_rows = []
    for c in cells:
        pred = model_prediction(c)
        if pred is None:
            continue
        g = win[win["cid"] == c["cid"]]
        g = g[g["label"] == c["label"]]
        lag = float(np.clip(c["tau"], 0, 1))
        for _, w in g.iterrows():
            i0, i1 = int((w["t0"] + lag) * c["cal_sr"]), int((w["t0"] + lag + WIN_S) * c["cal_sr"])
            pf = np.nanpercentile(pred[i0:i1], FLOOR_PCT) - c["base"]
            res_rows.append(dict(cid=c["cid"], cs_rate=w["cs_rate"], obs_z=w["floor_z"], pred_z=pf / c["noise"]))
    resdf = pd.DataFrame(res_rows)
    if len(resdf):
        resdf["resid_z"] = resdf["obs_z"] - resdf["pred_z"]
        edges = np.array([0, 0.01, 0.25, 0.5, 1, 2, 4, 100])
        resdf["rbin"] = pd.cut(resdf["cs_rate"], edges, labels=False, include_lowest=True)
        cellm = resdf.groupby(["cid", "rbin"])[["obs_z", "pred_z", "resid_z"]].mean().reset_index()
        fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.0))
        lab = ["0", "0–.25", ".25–.5", ".5–1", "1–2", "2–4", ">4"]
        for col, colr, nm in (("obs_z", CAL_COLOR, "observed"), ("pred_z", "k", "model")):
            m = cellm.groupby("rbin")[col].agg(["mean", sem])
            ax[0].errorbar(m.index, m["mean"], m["sem"], color=colr, marker="o", ms=3, lw=1, capsize=0, label=nm)
        ax[0].set_xticks(range(len(lab)))
        ax[0].set_xticklabels(lab, rotation=45)
        ax[0].set_xlabel("CS rate in 4-s window (Hz)")
        ax[0].set_ylabel("Ca floor (noise SD)")
        ax[0].legend(frameon=False)
        m = cellm.groupby("rbin")["resid_z"].agg(["mean", sem])
        ax[1].axhline(0, color=GREY, lw=0.5)
        ax[1].errorbar(m.index, m["mean"], m["sem"], color="k", marker="o", ms=3, lw=1, capsize=0)
        ax[1].set_xticks(range(len(lab)))
        ax[1].set_xticklabels(lab, rotation=45)
        ax[1].set_xlabel("CS rate in 4-s window (Hz)")
        ax[1].set_ylabel("Observed − model (SD)")
        ax[1].set_title("Supralinearity test")
        savefig(fig, sub, "1B_model_vs_observed_by_rate")
        resdf.to_csv(os.path.join(OUT_DIR, sub, "1B_model_vs_observed_windows.csv"), index=False)

    # 1A residual vs ISI
    fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.0))
    if len(pairs):
        ax[0].scatter(pairs["isi_s"], pairs["resid_z"], s=2, color=GREY, alpha=0.3, edgecolor="none")
        pairs["ibin"] = pd.cut(pairs["isi_s"], ISI_EDGES, labels=False)
        cm = pairs.groupby(["cid", "ibin"])["resid_z"].mean().reset_index()
        m = cm.groupby("ibin")["resid_z"].agg(["mean", sem])
        ax[0].errorbar(centers[m.index.astype(int)], m["mean"], m["sem"], color=CS_COLOR, marker="o", ms=3, lw=1)
        ax[0].axhline(Z_THR, color="k", lw=0.6, ls="--")
        ax[0].set_xscale("log")
        ax[0].set_ylim(np.nanpercentile(pairs["resid_z"], 1), np.nanpercentile(pairs["resid_z"], 99))
        ax[0].set_xlabel("Inter-CS interval (s)")
        ax[0].set_ylabel("Ca before next CS (noise SD)")
        ax[0].set_title("Residual calcium")
    v = crit["rate_crit_hz"].dropna()
    ax[1].scatter(RNG.uniform(-0.12, 0.12, len(v)), v, s=10, color=CS_COLOR, edgecolor="none")
    if len(v):
        ax[1].plot([-0.25, 0.25], [v.median()] * 2, color="k", lw=1)
    ax[1].set_xticks([0])
    ax[1].set_xticklabels([f"n={len(v)} cells"])
    ax[1].set_ylabel("1 / critical ISI (Hz)")
    ax[1].set_title("Rate to keep Ca > 2 SD")
    savefig(fig, sub, "1A_residual_calcium_vs_ISI")

    # 1A train summation
    if len(trains):
        fig, ax = plt.subplots(figsize=(2.4, 2.0))
        cats = [(0, 0.3, "<0.3 s", "#08519c"), (0.3, 1.0, "0.3–1 s", "#4292c6"), (1.0, TRAIN_GAP + 0.01, "1–2 s", "#9ecae1")]
        for lo, hi, nm, colr in cats:
            g = trains[(trains["mean_isi_s"] >= lo) & (trains["mean_isi_s"] < hi)]
            if g.empty:
                continue
            cm = g.groupby(["cid", "n"])["onset_z"].mean().reset_index()
            m = cm.groupby("n")["onset_z"].agg(["mean", sem, "count"])
            m = m[m["count"] >= 2]
            ax.errorbar(m.index, m["mean"], m["sem"], color=colr, marker="o", ms=3, lw=1, label=f"mean ISI {nm}")
        ax.set_xlabel("CS number in train")
        ax.set_ylabel("Ca at CS onset (noise SD)")
        ax.set_title("Summation within trains")
        ax.legend(frameon=False)
        savefig(fig, sub, "1A_train_summation")

    # 1C floor vs rate
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.0))
    for st in [s for s in STATE_COLORS if s in set(win["state"])]:
        g = win[win["state"] == st]
        ax[0].scatter(g["cs_rate"] + RNG.uniform(-0.03, 0.03, len(g)), g["floor_z"], s=2, alpha=0.35,
                      color=STATE_COLORS[st], edgecolor="none", label=st)
    xg = np.linspace(0, win["cs_rate"].quantile(0.995), 200)
    for _, r in fits.iterrows():
        if isinstance(r.get("_p"), np.ndarray):
            ax[0].plot(xg, hill(xg, *r["_p"]), color="k", lw=0.4, alpha=0.6)
    ax[0].axhline(Z_THR, color="k", lw=0.6, ls="--")
    ax[0].set_xlim(-0.1, xg[-1] + 0.1)
    ax[0].set_ylim(np.nanpercentile(win["floor_z"], 0.5), np.nanpercentile(win["floor_z"], 99.5))
    ax[0].set_xlabel("CS rate, 4-s window (Hz)")
    ax[0].set_ylabel(f"Ca floor, P{FLOOR_PCT} (noise SD)")
    ax[0].set_title("Window floor vs CS rate")
    ax[0].legend(frameon=False, markerscale=3, handletextpad=0.2)
    for j, col in enumerate(["r_thresh", "r50", "r_p50_logit"]):
        for st, g in fits.groupby("cell_state"):
            vv = g[col].dropna()
            ax[1].scatter(np.full(len(vv), j) + RNG.uniform(-0.12, 0.12, len(vv)), vv, s=10,
                          color=STATE_COLORS.get(st, GREY), edgecolor="none")
        vv = fits[col].dropna()
        if len(vv):
            ax[1].plot([j - 0.25, j + 0.25], [vv.median()] * 2, color="k", lw=1)
    ax[1].set_xticks([0, 1, 2])
    ax[1].set_xticklabels(["threshold", "Hill r50", "logistic P50"], rotation=20)
    ax[1].set_ylabel("CS rate (Hz)")
    ax[1].set_title("Per-cell rate requirement")
    for _, r in fits.iterrows():
        if isinstance(r.get("_logit"), tuple):
            b0, b1, b2, ssm = r["_logit"]
            ax[2].plot(xg, 1 / (1 + np.exp(-(b0 + b1 * xg + b2 * ssm))), color=STATE_COLORS.get(r["cell_state"], GREY),
                       lw=0.6, alpha=0.8)
    if "b_cs" in pooled:
        ax[2].plot(xg, 1 / (1 + np.exp(-(pooled["b0"] + pooled["b_cs"] * xg))), color="k", lw=1.5, label="pooled")
        ax[2].legend(frameon=False)
    ax[2].set_xlabel("CS rate, 4-s window (Hz)")
    ax[2].set_ylabel("P(sustained-high window)")
    ax[2].set_title("Logistic (CS + SS rate)")
    savefig(fig, sub, "1C_4s_window_floor_vs_CS_rate")

    # 1C binned per state
    fig, ax = plt.subplots(figsize=(2.6, 2.0))
    edges = np.array([0, 0.01, 0.25, 0.5, 1, 2, 4, 100])
    lab = ["0", "0–.25", ".25–.5", ".5–1", "1–2", "2–4", ">4"]
    w = win.copy()
    w["rbin"] = pd.cut(w["cs_rate"], edges, labels=False, include_lowest=True)
    for i, st in enumerate([s for s in STATE_COLORS if s in set(w["state"])]):
        cm = w[w["state"] == st].groupby(["cid", "rbin"])["floor_z"].mean().reset_index()
        m = cm.groupby("rbin")["floor_z"].agg(["mean", sem])
        ax.errorbar(m.index + (i - 1.5) * 0.06, m["mean"], m["sem"], color=STATE_COLORS[st], marker="o", ms=3,
                    lw=1, label=st)
    ax.axhline(Z_THR, color="k", lw=0.6, ls="--")
    ax.set_xticks(range(len(lab)))
    ax.set_xticklabels(lab, rotation=45)
    ax.set_xlabel("CS rate, 4-s window (Hz)")
    ax.set_ylabel("Ca floor (noise SD)")
    ax.set_title("Binned, mean ± SEM over cells")
    ax.legend(frameon=False)
    savefig(fig, sub, "1C_4s_window_binned_by_state")


def plots_part2(trans, store, ctrl):
    sub = "part2_motor_rest_transitions"
    ctr = GRID + BIN / 2
    summary = []
    for kind, title in (("offset", "Motor → rest"), ("onset", "Rest → motor")):
        S = [s for s in store if s["kind"] == kind]
        if not S:
            continue
        T = trans[trans["kind"] == kind]
        # --- heatmaps (sorted by preceding state duration)
        order = np.argsort([s["pre_dur"] for s in S])
        fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.4), sharey=True)
        for a, (m, nm, cmap) in zip(ax, (("motor", "Motor (fraction)", "Greys"), ("cs", "CS rate (Hz)", "Reds"),
                                         ("cal", "Ca (noise SD)", "Purples"))):
            M = np.vstack([S[i][m] for i in order])
            vmax = np.nanpercentile(M, 98) if np.isfinite(M).any() else 1
            im = a.imshow(M, aspect="auto", cmap=cmap, vmin=0 if m != "cal" else np.nanpercentile(M, 2), vmax=vmax,
                          extent=[GRID[0], GRID[-1] + BIN, len(S), 0], interpolation="nearest")
            a.axvline(0, color="k", lw=0.5, ls="--")
            a.set_title(nm)
            a.set_xlabel(f"Time from {kind} (s)")
            cb = fig.colorbar(im, ax=a, fraction=0.05, pad=0.02)
            cb.ax.tick_params(labelsize=6)
        ax[0].set_ylabel(f"Transition (sorted by prior bout), n={len(S)}")
        savefig(fig, sub, f"2_{kind}_heatmaps")

        # --- per-cell means
        cids = sorted({s["cid"] for s in S})
        cellm = {m: np.vstack([np.nanmean(np.vstack([s[m] for s in S if s["cid"] == cid]), 0) for cid in cids])
                 for m in ("motor", "cs", "ss", "cal", "floor", "pred")}
        fig, ax = plt.subplots(5, 1, figsize=(2.8, 5.0), sharex=True)
        for a, (m, nm, colr) in zip(ax, (("motor", "Motor frac.", "k"), ("cs", "CS rate (Hz)", CS_COLOR),
                                         ("ss", "SS rate (Hz)", SS_COLOR), ("cal", "Ca (SD)", CAL_COLOR),
                                         ("floor", "Ca floor (SD)", CAL_COLOR))):
            mu, se = np.nanmean(cellm[m], 0), sem(cellm[m])
            a.fill_between(ctr, mu - se, mu + se, color=colr, alpha=0.2, lw=0)
            a.plot(ctr, mu, color=colr, lw=1)
            a.axvline(0, color=GREY, lw=0.5, ls="--")
            a.set_ylabel(nm)
        ax[0].set_title(f"{title} (n={len(cids)} cells, {len(S)} transitions)")
        ax[-1].set_xlabel(f"Time from {kind} (s)")
        savefig(fig, sub, f"2_{kind}_mean_traces")

        # --- normalized overlay + t1/2, tau, lag
        rows = []
        for i, cid in enumerate(cids):
            r = dict(kind=kind, cid=cid)
            for m in ("cs", "cal", "floor"):
                xn = norm_trace(gaussian_filter1d(np.nan_to_num(cellm[m][i], nan=np.nanmean(cellm[m][i])), 1))
                # normalization maps pre=1, late=0 for both directions -> same crossing logic
                r[f"t_half_{m}"] = t_half(xn)
                r[f"tau_{m}"] = tau_fit(xn)
            r["lag_cal_minus_cs"] = r["t_half_cal"] - r["t_half_cs"]
            r["lag_floor_minus_cs"] = r["t_half_floor"] - r["t_half_cs"]
            rows.append(r)
        summary.extend(rows)
        R = pd.DataFrame(rows)
        fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.0))
        for m, colr, nm in (("cs", CS_COLOR, "CS rate"), ("cal", CAL_COLOR, "Ca"), ("floor", "#4a1486", "Ca floor")):
            Xn = np.vstack([norm_trace(x) for x in cellm[m]])
            mu, se = np.nanmean(Xn, 0), sem(Xn)
            ax[0].fill_between(ctr, mu - se, mu + se, color=colr, alpha=0.15, lw=0)
            ax[0].plot(ctr, mu, color=colr, lw=1, label=nm)
        ax[0].axvline(0, color=GREY, lw=0.5, ls="--")
        ax[0].set_xlabel(f"Time from {kind} (s)")
        ax[0].set_ylabel("Normalized (pre=1, late=0)")
        ax[0].legend(frameon=False)
        ax[0].set_title(title)
        for j, col in enumerate(["t_half_cs", "t_half_cal", "t_half_floor"]):
            v = R[col].to_numpy(float)
            ax[1].scatter(np.full(v.size, j) + RNG.uniform(-0.1, 0.1, v.size), v, s=10, color=[CS_COLOR, CAL_COLOR, "#4a1486"][j],
                          edgecolor="none")
            if np.isfinite(v).any():
                ax[1].plot([j - 0.25, j + 0.25], [np.nanmedian(v)] * 2, color="k", lw=1)
        for _, r in R.iterrows():
            ax[1].plot([0, 1, 2], [r["t_half_cs"], r["t_half_cal"], r["t_half_floor"]], color=GREY, lw=0.4)
        ax[1].set_xticks([0, 1, 2])
        ax[1].set_xticklabels(["CS", "Ca", "floor"])
        ax[1].set_ylabel("t½ (s)")
        ax[1].set_title("Time to 50% change")
        savefig(fig, sub, f"2_{kind}_normalized_and_thalf")

        # --- state-space loop
        fig, ax = plt.subplots(figsize=(2.4, 2.2))
        mcs, mcal = np.nanmean(cellm["cs"], 0), np.nanmean(cellm["cal"], 0)
        ax.plot(mcs, mcal, color=GREY, lw=0.5)
        sc = ax.scatter(mcs, mcal, c=ctr, cmap="viridis", s=8, edgecolor="none")
        cb = fig.colorbar(sc, ax=ax, fraction=0.05)
        cb.set_label(f"Time from {kind} (s)", fontsize=8)
        cb.ax.tick_params(labelsize=6)
        ax.set_xlabel("CS rate (Hz)")
        ax.set_ylabel("Ca (noise SD)")
        ax.set_title(f"State space, {title}")
        savefig(fig, sub, f"2_{kind}_state_space")

        # --- model check
        has = np.isfinite(cellm["pred"]).any(axis=1)
        if has.any():
            fig, ax = plt.subplots(figsize=(2.6, 2.0))
            for m, colr, nm, ls in (("cal", CAL_COLOR, "observed", "-"), ("pred", "k", "linear CS model", "--")):
                X = cellm[m][has]
                mu, se = np.nanmean(X, 0), sem(X)
                ax.fill_between(ctr, mu - se, mu + se, color=colr, alpha=0.15, lw=0)
                ax.plot(ctr, mu, color=colr, ls=ls, lw=1, label=nm)
            ax.axvline(0, color=GREY, lw=0.5, ls="--")
            ax.set_xlabel(f"Time from {kind} (s)")
            ax.set_ylabel("Ca (noise SD)")
            ax.set_title(f"Model check (n={has.sum()} cells)")
            ax.legend(frameon=False)
            savefig(fig, sub, f"2_{kind}_model_check")

        # --- Δ scatter, pre/post, vs control
        fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.0))
        ax[0].scatter(T["cs_delta"], T["floor_delta"], s=6, color=GREY, edgecolor="none", label="transition")
        cmn = T.groupby("cid")[["cs_delta", "floor_delta"]].mean()
        ax[0].scatter(cmn["cs_delta"], cmn["floor_delta"], s=14, color="k", edgecolor="none", label="cell mean")
        ok = T[["cs_delta", "floor_delta"]].dropna()
        if len(ok) > 3:
            lr = stats.linregress(ok["cs_delta"], ok["floor_delta"])
            xx = np.linspace(ok["cs_delta"].min(), ok["cs_delta"].max(), 10)
            ax[0].plot(xx, lr.intercept + lr.slope * xx, color=CS_COLOR, lw=1)
            ax[0].set_title(f"r={lr.rvalue:.2f}, p={lr.pvalue:.2g}")
        ax[0].axhline(0, color=GREY, lw=0.4)
        ax[0].axvline(0, color=GREY, lw=0.4)
        ax[0].set_xlabel("Δ CS rate (Hz)")
        ax[0].set_ylabel("Δ Ca floor (SD)")
        ax[0].legend(frameon=False)
        for j, (m, nm) in enumerate((("cs", "CS rate (Hz)"), ("floor", "Ca floor (SD)"))):
            a = ax[1 + j]
            pp = T.groupby("cid")[[f"{m}_pre", f"{m}_post"]].mean()
            for _, r in pp.iterrows():
                a.plot([0, 1], r.to_numpy(), color=GREY, lw=0.6, marker="o", ms=3)
            a.plot([0, 1], pp.mean().to_numpy(), color="k", lw=1.5, marker="o", ms=4)
            a.set_xticks([0, 1])
            a.set_xticklabels(["pre", "post"])
            a.set_xlim(-0.4, 1.4)
            a.set_ylabel(nm)
            if len(pp) >= 3:
                p = stats.wilcoxon(pp.iloc[:, 0], pp.iloc[:, 1]).pvalue
                a.set_title(f"Wilcoxon p={p:.2g} (n={len(pp)})")
        savefig(fig, sub, f"2_{kind}_delta_and_prepost")

        if len(ctrl) and (ctrl["kind"] == kind).any():
            C = ctrl[ctrl["kind"] == kind]
            fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.0))
            for a, m, nm in ((ax[0], "cs_delta", "Δ CS rate (Hz)"), (ax[1], "floor_delta", "Δ Ca floor (SD)")):
                a.hist(C[m].dropna(), bins=40, color=GREY, density=True, label="random times")
                for v in T[m].dropna():
                    a.axvline(v, color=CS_COLOR, lw=0.4, alpha=0.6)
                a.axvline(T[m].mean(), color=CS_COLOR, lw=1.5, label="transitions (mean)")
                a.set_xlabel(nm)
                a.set_ylabel("Density")
                p = np.mean(np.abs(C[m].dropna() - C[m].mean()) >= abs(T[m].mean() - C[m].mean()))
                a.set_title(f"vs control, perm-p≈{p:.3g}")
            ax[0].legend(frameon=False)
            savefig(fig, sub, f"2_{kind}_vs_random_control")
    return pd.DataFrame(summary)


def mixed_prepost(trans):
    import statsmodels.formula.api as smf
    out = []
    for kind, T in trans.groupby("kind"):
        for m in ("cs", "ss", "cal", "floor"):
            long = pd.concat([T[["cid", f"{m}_pre"]].rename(columns={f"{m}_pre": "y"}).assign(post=0),
                              T[["cid", f"{m}_post"]].rename(columns={f"{m}_post": "y"}).assign(post=1)]).dropna()
            r = dict(kind=kind, measure=m, n_trans=len(T), n_cells=T["cid"].nunique(),
                     pre_mean=T[f"{m}_pre"].mean(), post_mean=T[f"{m}_post"].mean())
            try:
                fit = smf.mixedlm("y ~ post", long, groups=long["cid"]).fit(reml=False)
                r.update(beta_post=fit.params["post"], p_post=fit.pvalues["post"])
            except Exception as e:
                r["error"] = str(e)[:80]
            out.append(r)
    return pd.DataFrame(out)


# ======================= MAIN =======================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cells = load_all()
    print(f"Loaded {len(cells)} cells; motor cells: {sum(c['is_motor'] for c in cells)}")
    s1 = os.path.join(OUT_DIR, "part1_CS_rate_for_sustained_calcium")
    s2 = os.path.join(OUT_DIR, "part2_motor_rest_transitions")
    os.makedirs(s1, exist_ok=True)
    os.makedirs(s2, exist_ok=True)

    kern, stas = part1b_kernels(cells)
    pairs, trains = part1a(cells)
    crit, centers = isi_crit_per_cell(pairs) if len(pairs) else (pd.DataFrame(columns=["cid", "rate_crit_hz"]), None)
    win, fits, pooled = part1c(cells)
    plots_part1(kern, stas, pairs, trains, crit, centers, win, fits, pooled, cells)
    kern.to_csv(os.path.join(s1, "1B_kernel_per_cell.csv"), index=False)
    pairs.to_csv(os.path.join(s1, "1A_cs_pairs.csv"), index=False)
    trains.to_csv(os.path.join(s1, "1A_cs_trains.csv"), index=False)
    crit.to_csv(os.path.join(s1, "1A_critical_isi_per_cell.csv"), index=False)
    win.to_csv(os.path.join(s1, "1C_4s_windows.csv"), index=False)
    fits.drop(columns=[c for c in ("_p", "_logit") if c in fits], errors="ignore").to_csv(
        os.path.join(s1, "1C_per_cell_fits.csv"), index=False)
    pd.Series(pooled).to_csv(os.path.join(s1, "1C_pooled_logistic.csv"))

    trans, store, ctrl = part2(cells)
    if len(trans):
        timing = plots_part2(trans, store, ctrl)
        mx = mixed_prepost(trans)
        trans.to_csv(os.path.join(s2, "2_transitions.csv"), index=False)
        ctrl.to_csv(os.path.join(s2, "2_random_control.csv"), index=False)
        timing.to_csv(os.path.join(s2, "2_timing_per_cell.csv"), index=False)
        mx.to_csv(os.path.join(s2, "2_prepost_mixedlm.csv"), index=False)
    else:
        timing, mx = pd.DataFrame(), pd.DataFrame()

    # ---------------- text summary ----------------
    L = []
    L.append("CS rate vs sustained calcium -- pyramidal cells (PyrAll.csv, v9 spikes)")
    L.append(f"Output: {OUT_DIR}")
    L.append(f"Cells analysed: {len(cells)} (motor/awake-walking cells: {sum(c['is_motor'] for c in cells)})")
    L.append(f"States: " + ", ".join(f"{k}={v}" for k, v in pd.Series([c['brain_state'] for c in cells]).value_counts().items()))
    L.append("")
    L.append("PART 1B - single-CS kernel (isolated CS, no other CS in -2..+3 s)")
    k = kern.dropna(subset=["tau"])
    L.append(f"  cells with kernel: {len(k)}; A median {k['A'].median():.3f} dF/F, tau median {k['tau'].median():.2f} s "
             f"(IQR {k['tau'].quantile(.25):.2f}-{k['tau'].quantile(.75):.2f})")
    for bs, g in k.groupby("brain_state"):
        L.append(f"    {bs}: n={len(g)}, tau median {g['tau'].median():.2f} s, A median {g['A'].median():.3f}")
    if "rate_req_2sd_hz" in k:
        L.append(f"  Required regular CS rate (linear model): floor>2SD -> median {k['rate_req_2sd_hz'].median():.2f} Hz; "
                 f"floor>A/2 -> median {k['rate_req_halfA_hz'].median():.2f} Hz")
    L.append("")
    L.append("PART 1A - residual calcium vs inter-CS interval")
    v = crit["rate_crit_hz"].dropna() if len(crit) else pd.Series(dtype=float)
    L.append(f"  CS pairs: {len(pairs)}; cells with a defined critical ISI: {len(v)}")
    if len(v):
        L.append(f"  critical ISI median {np.median(1 / v):.2f} s -> rate {v.median():.2f} Hz (IQR {v.quantile(.25):.2f}-{v.quantile(.75):.2f})")
    L.append("")
    L.append(f"PART 1C - 4-s windows (2-s step), Ca floor = P{FLOOR_PCT}, lag = min(tau,1 s)")
    L.append(f"  windows: {len(win)}; cells with Hill fit: {fits['r50'].notna().sum()}")
    for col, nm in (("r_thresh", "threshold rate (floor>floor0+2SD)"), ("r50", "Hill r50"), ("r_p50_logit", "logistic P50")):
        vv = fits[col].dropna()
        if len(vv):
            L.append(f"  {nm}: median {vv.median():.2f} Hz (IQR {vv.quantile(.25):.2f}-{vv.quantile(.75):.2f}, n={len(vv)})")
    for st, g in fits.groupby("cell_state"):
        L.append(f"    {st}: r_thresh median {g['r_thresh'].median():.2f} Hz, frac high windows {g['frac_high'].median():.2f}")
    if "b_cs" in pooled:
        L.append(f"  pooled logistic: b_CS={pooled['b_cs']:.2f} (p={pooled['p_cs']:.2g}), b_SSz={pooled['b_ssz']:.2f} "
                 f"(p={pooled['p_ssz']:.2g}), P50 at {pooled['r_p50']:.2f} Hz CS")
    L.append("")
    L.append("PART 2 - motor/rest transitions (awake walking cells)")
    if len(trans):
        for kind, T in trans.groupby("kind"):
            L.append(f"  {kind}: {len(T)} transitions in {T['cid'].nunique()} cells")
        if len(mx):
            for _, r in mx.iterrows():
                L.append(f"    {r['kind']:6s} {r['measure']:5s}: pre {r['pre_mean']:.2f} -> post {r['post_mean']:.2f}"
                         f"  (mixedLM beta {r.get('beta_post', np.nan):.2f}, p={r.get('p_post', np.nan):.2g})")
        if len(timing):
            for kind, g in timing.groupby("kind"):
                L.append(f"    {kind} t1/2 median: CS {g['t_half_cs'].median():.2f} s, Ca {g['t_half_cal'].median():.2f} s, "
                         f"floor {g['t_half_floor'].median():.2f} s; lag Ca-CS {g['lag_cal_minus_cs'].median():.2f} s; "
                         f"tau CS {g['tau_cs'].median():.2f} s, tau Ca {g['tau_cal'].median():.2f} s")
        for kind, T in trans.groupby("kind"):
            ok = T[["cs_delta", "floor_delta"]].dropna()
            if len(ok) > 3:
                lr = stats.linregress(ok["cs_delta"], ok["floor_delta"])
                L.append(f"    {kind}: dCa-floor vs dCS rate r={lr.rvalue:.2f}, p={lr.pvalue:.2g}, slope {lr.slope:.2f} SD/Hz")
            if len(ctrl) and (ctrl["kind"] == kind).any():
                C = ctrl[ctrl["kind"] == kind]
                L.append(f"    {kind}: random-time control dCS {C['cs_delta'].mean():.2f} Hz, dfloor {C['floor_delta'].mean():.2f} SD "
                         f"(transitions: {T['cs_delta'].mean():.2f} Hz, {T['floor_delta'].mean():.2f} SD)")
    else:
        L.append("  no usable transitions found")
    txt = "\n".join(L)
    with open(os.path.join(OUT_DIR, "SUMMARY.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
