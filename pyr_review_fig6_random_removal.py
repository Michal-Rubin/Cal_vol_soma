"""Reviewer-response controls for Fig. 6 (complex-window removal). READ-ONLY on all existing outputs; everything is written to
<Pyr>/model_compare/review_controls_fig6/.   Window construction and the model-compare call are copies of Pyr_suite2p_2.ipynb (cell 27/27, make_complex_removed_cells),
without the per-cell file saving.

Configurations (REV_CONFIG):
  replicate        complex windows, 1.0 s, min 60 s left  (must reproduce the saved removed table: sanity check)
  random_nocomplex N draws: windows of exactly the same number and durations as the complex windows, placed at random where there is NO complex window
  random_any       N draws: same, placed anywhere (may contain complex events)
  win0.5 / win2.0  complex windows of 0.5 s / 2.0 s (min 60 s left)
  minleft30        complex windows 1.0 s, but recordings kept down to 30 s left (checks the selection of 21 of 51 recordings)
For every run the per-cell calcium-FR correlation (unscaled, ok rows) is saved; summary_fig6_controls.csv has the slope/r of correlation vs mean FR etc.
Usage: python pyr_review_fig6_random_removal.py <config> [n_draws]
"""
import copy, os, sys, re
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyr_suite2p_based as psb

BASE = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\model_compare"
OUT = os.path.join(BASE, "review_controls_fig6"); os.makedirs(OUT, exist_ok=True)
AUDIT = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\suite2p_vs_realfr\countineous_aproch\complex_windows_removed\complex_window_removed_cells_audit.csv"
TRAINED = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\cascade_training_cluster\transfer_trained\reports_leave_one_cell\f01_p8\f01_p8_loco_metrics.csv"
CASC_DIR = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\code\cal_vol_soma\Pretrained_models"
FEATURES = ["mean_true_fr_hz", "std_true_fr_hz", "cv_true_fr", "isi_cv"]


# ---------- copies of the notebook helpers ----------
def first_complex_spikes(pkl_data, vol_len, vol_sr):
    if not isinstance(pkl_data, dict): return np.array([], dtype=int)
    try:
        events = psb._events_from_pkl_same_as_pyr_event_cal2(pkl_data, trace_len_v=int(vol_len), fs_v_hz=float(vol_sr), isi_ms=float(getattr(psb, "EVENT_ISI_MS_DEFAULT", 30.0)))
    except Exception:
        return np.array([], dtype=int)
    fs = [int(psb._first_spike_or_start_v(ev)) for ev in events if psb._event_class_and_size(ev)[0] == "complex"]
    fs = np.asarray(fs, dtype=int); fs = fs[(fs >= 0) & (fs < int(vol_len))]
    return np.unique(fs)


def windows_from_starts(n, starts, sr_hz, window_s):
    wf = int(round(float(window_s) * float(sr_hz))); w = []
    for s in np.asarray(starts, dtype=int).ravel():
        if 0 <= s < int(n): w.append((int(s), min(int(n), int(s) + wf + 1)))
    if not w: return []
    w = sorted(w); m = [w[0]]
    for s, e in w[1:]:
        if s <= m[-1][1]: m[-1] = (m[-1][0], max(m[-1][1], e))
        else: m.append((s, e))
    return m


def keep_mask(n, windows):
    k = np.ones(int(n), dtype=bool)
    for s, e in windows: k[max(0, int(s)):min(int(n), int(e))] = False
    return k


def cal_keep_from_vol(n_cal, cal_sr, vol_sr, vol_windows):
    k = np.ones(int(n_cal), dtype=bool)
    if int(n_cal) <= 0: return k
    t = np.arange(int(n_cal), dtype=float) / float(cal_sr)
    for s, e in vol_windows: k[(t >= s / float(vol_sr)) & (t < e / float(vol_sr))] = False
    return k


def compact_spikes(spike_idx, keep):
    sp = np.asarray(spike_idx, dtype=int).ravel(); sp = sp[(sp >= 0) & (sp < keep.size)]; sp = sp[keep[sp]]
    return np.unique((np.cumsum(keep.astype(int)) - 1)[sp]).astype(int)


def drop_by_keep(arr, keep):
    x = np.asarray(arr)
    if x.ndim == 0: return arr
    n = min(x.shape[0], keep.size)
    if x.shape[0] != keep.size:
        k2 = np.ones(x.shape[0], dtype=bool); k2[:n] = keep[:n]; keep = k2
    return x[keep]


def random_windows(orig, n_total, rng, avoid_orig):
    """same number and durations as `orig`, random non-overlapping positions (optionally also not overlapping `orig`)"""
    durs = sorted([e - s for s, e in orig], reverse=True); placed = []
    def clash(s, e, lst): return any(not (e <= a or s >= b) for a, b in lst)
    for d in durs:
        for _ in range(3000):
            s = int(rng.integers(0, max(1, n_total - d)))
            if clash(s, s + d, placed) or (avoid_orig and clash(s, s + d, orig)): continue
            placed.append((s, s + d)); break
        else: return None
    return sorted(placed)


def build(cells, mode, window_s, min_left_s, rng=None, only_keys=None):
    out, audit = [], []
    for cell in cells:
        if not bool(cell.get("loaded", False)): continue
        cell2 = copy.deepcopy(cell); cell2["states"] = []
        cp = str(cell.get("cell_path", "")); cal_sr = float(cell.get("cal_sr_hz", psb.FS_CA_HZ_FALLBACK)); vol_sr = float(cell.get("vol_sr_hz", psb.FS_VOL_HZ_DEFAULT))
        for st in cell.get("states", []):
            state = str(st.get("state", "main"))
            if only_keys is not None and (cp, state) not in only_keys: continue
            pkl = st.get("spike_pkl_data", None)
            tv = np.asarray(pkl.get("trace_vol", []), dtype=float).ravel() if isinstance(pkl, dict) else np.array([], dtype=float)
            if tv.size == 0: tv = np.asarray(st.get("volRaw", []), dtype=float).ravel()
            tc = np.asarray(st.get("calDff", []), dtype=float).ravel()
            if tc.size == 0: tc = np.asarray(st.get("calRaw", []), dtype=float).ravel()
            vl, cl = int(tv.size), int(tc.size)
            orig = windows_from_starts(vl, first_complex_spikes(pkl, vl, vol_sr), vol_sr, window_s)
            if mode.startswith("random"):
                vw = random_windows(orig, vl, rng, avoid_orig=(mode == "random_nocomplex"))
                if vw is None: audit.append(dict(cell_path=cp, state=state, used=False, note="placement failed")); continue
            else: vw = orig
            vk = keep_mask(vl, vw); ck = cal_keep_from_vol(cl, cal_sr, vol_sr, vw)
            left = float(ck.sum()) / cal_sr; removed = float(cl - ck.sum()) / cal_sr; used = bool(np.isfinite(left) and left >= float(min_left_s))
            # ISIs that span a splice (two kept spikes with a removed window between them)
            sp = np.asarray(pkl.get("vm_all_spikes", []), dtype=int) if isinstance(pkl, dict) else np.array([], int)
            sp = np.unique(sp[(sp >= 0) & (sp < vl)]); spk = sp[vk[sp]]; rem_before = np.cumsum(~vk)[spk] if spk.size else np.array([], int)
            n_isi = max(0, spk.size - 1); n_splice = int(np.sum(np.diff(rem_before) > 0)) if spk.size > 1 else 0
            audit.append(dict(cell_path=cp, state=state, used=used, n_windows=len(vw), removed_time_s=removed, left_trace_length_s=left, orig_length_s=cl / cal_sr,
                              frac_removed=removed / (cl / cal_sr) if cl else np.nan, n_isi_after=n_isi, n_isi_spanning_splice=n_splice))
            if not used: continue
            st2 = copy.deepcopy(st)
            st2["volRaw"] = tv.copy(); st2["volDff"] = tv.copy(); st2["volMask"] = np.ones(vl, dtype=bool); st2["volRawMasked"] = tv.copy(); st2["volDffMasked"] = tv.copy()
            st2["calRaw"] = tc.copy(); st2["calDff"] = tc.copy(); st2["calMask"] = np.ones(cl, dtype=bool); st2["calRawMasked"] = tc.copy(); st2["calDffMasked"] = tc.copy()
            for k in ["volRaw", "volDff", "volMask", "volRawMasked", "volDffMasked"]:
                if k in st2: st2[k] = drop_by_keep(st2[k], vk)
            for k in ["calRaw", "calDff", "calMask", "calRawMasked", "calDffMasked", "suite2pSpks", "suite2pSpksMasked"]:
                if k in st2: st2[k] = drop_by_keep(st2[k], ck)
            if isinstance(st2.get("spike_pkl_data", None), dict):
                d2 = copy.deepcopy(st2["spike_pkl_data"]); d2["vm_all_spikes"] = compact_spikes(d2.get("vm_all_spikes", []), vk)
                if "trace_vol" in d2: d2["trace_vol"] = drop_by_keep(d2["trace_vol"], vk)
                d2["trace_cal"] = drop_by_keep(tc, ck)
                for sk in ["vm_complex_spike", "vm_complex_spikes", "vm_complex_spikes_before_spikeclicy", "events", "event_list", "event_rows", "all_events"]:
                    if sk in d2: d2[sk] = []
                st2["spike_pkl_data"] = d2
            st2["vol_idx_bounds"] = (0, int(max(0, vk.sum() - 1))); st2["cal_idx_bounds"] = (0, int(max(0, ck.sum() - 1)))
            cell2["states"].append(st2)
        if cell2["states"]: out.append(cell2)
    return out, pd.DataFrame(audit)


def compare(cells_in, tag):
    d = os.path.join(OUT, "runs", tag); os.makedirs(d, exist_ok=True)
    res = psb.compare_suite2p_and_cascade_bias_metrics(
        loaded_cells=cells_in, summary_out_dir=d, per_cell_subdir="review_control_unused", include_suite2p=True, include_cascade=False,
        cascade_model_name="GC8_EXC_30Hz_smoothing50ms_high_noise", cascade_model_folder=CASC_DIR, trained_loo_report_csv=TRAINED, trained_loo_variant="f01_p8",
        trained_loo_label="cascade_trained_f01_p8", report_scaled_and_unscaled=True, use_lag_correction=True, lag_correction_mode="median",
        scale_pred_to_true_suite2p=True, scale_pred_to_true_cascade=False, save_svg=False, min_events_for_plot=10 ** 9)
    df = pd.read_csv(res.attrs.get("summary_csv"))
    if "ok" in df: df = df[df["ok"] == True]
    if "calibration_mode" in df: df = df[df["calibration_mode"].astype(str).str.lower().isin(["unscaled", "", "nan"])]
    return df


def summarize(df, tag, extra=None):
    rows = []; ycol = "pearson_corr_calcium_vs_true_fr"
    for f in FEATURES:
        if f not in df or ycol not in df: continue
        x = pd.to_numeric(df[f], errors="coerce"); y = pd.to_numeric(df[ycol], errors="coerce"); ok = x.notna() & y.notna()
        if ok.sum() >= 4 and x[ok].std() > 0:
            lr = stats.linregress(x[ok], y[ok]); rows.append(dict(tag=tag, feature=f, n=int(ok.sum()), slope=lr.slope, r=lr.rvalue, p=lr.pvalue, mean_corr=float(y[ok].mean()), **(extra or {})))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cfg = sys.argv[1] if len(sys.argv) > 1 else "replicate"; ndraw = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    cells = psb.load_cells_with_spike_pkls(db_path=r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv", motor_mode="full", spike_source="v9")
    aud = pd.read_csv(AUDIT); used = set(zip(aud[aud.used == True].cell_path.astype(str), aud[aud.used == True].state.astype(str)))
    summ = []
    if cfg == "replicate":
        rc, au = build(cells, "complex", 1.0, 60.0); au.to_csv(os.path.join(OUT, "audit_replicate.csv"), index=False)
        df = compare(rc, "replicate"); df.to_csv(os.path.join(OUT, "per_cell_replicate.csv"), index=False); summ.append(summarize(df, "complex_1.0s_replicate"))
        old = pd.read_csv(os.path.join(BASE, "allC_complex_windows_removed", "v9", "model_compare", "bias_metrics_model_compare.csv"))
        old = old[(old.ok == True) & (old.calibration_mode.astype(str).str.lower() == "unscaled")]
        m = df.merge(old, on=["cell_path", "state"], suffixes=("_new", "_old"))
        print("replicate check: matched", len(m), "of", len(df), "; max |delta r| =", float((m.pearson_corr_calcium_vs_true_fr_new - m.pearson_corr_calcium_vs_true_fr_old).abs().max()))
        summ.append(summarize(old, "complex_1.0s_saved_table"))
    elif cfg in ("random_nocomplex", "random_any"):
        for i in range(ndraw):
            rng = np.random.default_rng(1000 + i); rc, au = build(cells, cfg, 1.0, 60.0, rng=rng, only_keys=used)
            au.to_csv(os.path.join(OUT, f"audit_{cfg}_{i:02d}.csv"), index=False)
            df = compare(rc, f"{cfg}_{i:02d}"); df.to_csv(os.path.join(OUT, f"per_cell_{cfg}_{i:02d}.csv"), index=False)
            summ.append(summarize(df, f"{cfg}_{i:02d}", dict(draw=i, mean_frac_removed=float(au[au.used == True].frac_removed.mean()))))
            print("draw", i, "done", flush=True)
    elif cfg in ("win0.5", "win2.0", "minleft30"):
        w = {"win0.5": 0.5, "win2.0": 2.0, "minleft30": 1.0}[cfg]; ml = 30.0 if cfg == "minleft30" else 60.0
        rc, au = build(cells, "complex", w, ml); au.to_csv(os.path.join(OUT, f"audit_{cfg}.csv"), index=False)
        df = compare(rc, cfg); df.to_csv(os.path.join(OUT, f"per_cell_{cfg}.csv"), index=False); summ.append(summarize(df, cfg, dict(mean_frac_removed=float(au[au.used == True].frac_removed.mean()), n_states_used=int(au.used.sum()))))
    S = pd.concat(summ, ignore_index=True); S.to_csv(os.path.join(OUT, f"summary_{cfg}.csv"), index=False)
    pd.set_option("display.width", 220); print(S.round(3).to_string(index=False))
