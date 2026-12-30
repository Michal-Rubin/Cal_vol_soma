"""Reviewer-response controls for Fig. 2: capture the event-level data (READ-ONLY on all existing outputs).

Re-runs the Pyr_event_cal3 pipeline (v9 spikes, event_distance selection, PyrAll.csv; same settings as the notebook's population run) with
population_summary_scope="none" and every save flag False, so the pipeline writes NOTHING to the existing folders.  Two hooks record extra data:
  * choose_events  -> for every event the calcium peak and local amplitude (z) with BOTH the 150 ms and the 300 ms peak window, the time of the next
                      event start, and a set of matched quiet-time control windows (no spike from 210 ms before to 300 ms after the control time).
  * _events_to_analysis_df -> the event rows (event type, n spikes, voltage AUC, event length, amp_local_z, include) + the extra columns above.
Outputs (new folder only):  <eventcal3>/review_controls/fig2_events.csv, fig2_controls.csv
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyr_event_cal3_pipeline as pe3

OUT = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\calciumRes\eventcal3\review_controls"
os.makedirs(OUT, exist_ok=True)
MAX_CELLS = int(os.environ.get("REV_MAX_CELLS", "0")) or None
N_CTRL = 400  # rule-matched controls per recording (fewer in busy recordings)
PRE_MS = float(pe3.LOCAL_BASELINE_PRE_MS)

LAST = {"ctrl": []}
EV_ROWS, CTRL_ROWS = [], []
_orig_choose, _orig_an = pe3.choose_events, pe3._events_to_analysis_df


def _amp(fz, c_first, c_last, cal_sr, win_ms):
    """same statistic as pe3: peak = raw argmax of z in [c_last, c_last + win]; baseline = median z in the 210 ms before c_first"""
    n = len(fz)
    pre_n = max(1, int(round(cal_sr * PRE_MS / 1000.0)))
    a = max(0, c_first - pre_n); b = max(a, c_first - 1)
    pre = fz[a:b + 1]; pre = pre[np.isfinite(pre)]
    if pre.size == 0: return np.nan, -1
    s0 = int(c_last); s1 = int(min(n - 1, s0 + max(1, int(round(cal_sr * win_ms / 1000.0)))))
    seg = fz[s0:s1 + 1]
    if seg.size == 0 or not np.any(np.isfinite(seg)): return np.nan, -1
    pk = s0 + int(np.nanargmax(seg))
    return float(fz[pk] - np.median(pre)), pk


def choose_wrap(events, gdf, fluor, cal_sr, vol_sr, selection_mode="event_distance", calcium_threshold_value=None):
    out = _orig_choose(events, gdf, fluor, cal_sr, vol_sr, selection_mode, calcium_threshold_value)
    fz = pe3._global_ztrace_p8(gdf, cal_sr); n = len(fz)
    ci = lambda v: int(pe3._vol_to_cal_idx(v, vol_sr, cal_sr, n))
    firsts = np.array([ci(e.first_spike) for e in out]); lasts = np.array([ci(e.last_spike) for e in out])
    allsp = np.unique(np.concatenate([np.asarray(e.spikes, int) for e in out])) if out else np.array([], int)
    for k, ev in enumerate(out):
        for w in (150, 300):
            a, pk = _amp(fz, firsts[k], lasts[k], cal_sr, w)
            setattr(ev, f"amp{w}_raw", a); setattr(ev, f"pk{w}", pk)
        later = np.where((np.arange(len(out)) != k) & (firsts > lasts[k]))[0]
        earlier = np.where((np.arange(len(out)) != k) & (lasts < firsts[k]))[0]
        ev.next_first_cal = int(firsts[later].min()) if later.size else 10 ** 9      # first other event start after this event
        ev.prev_last_cal = int(lasts[earlier].max()) if earlier.size else -10 ** 9
        ev.cal_sr_ = float(cal_sr)
    # matched controls = pseudo single spikes obeying the SAME isolation rule as _apply_event_distance_rules for a simple single-spike event:
    #   no other simple event within SIMPLE_PRE_MS before / SIMPLE_POST_MS after, no complex/plateau event within COMPLEX_PRE_MS before / COMPLEX_POST_MS after,
    #   not inside another event, and start >= START_EXCLUDE_MS from the recording start (all in voltage frames); also a valid 210 ms baseline in the calcium trace
    rng = np.random.default_rng(int(n))
    fv = np.array([e.first_spike for e in out], dtype=np.int64); lv = np.array([e.last_spike for e in out], dtype=np.int64)
    is_simple = np.array([str(e.event_type) == "simple" for e in out], dtype=bool); is_cplx = ~is_simple
    g = lambda ms: int(round(vol_sr * ms / 1000.0))
    s_pre, s_post, c_pre, c_post = g(pe3.SIMPLE_PRE_MS), g(pe3.SIMPLE_POST_MS), g(pe3.COMPLEX_PRE_MS), g(pe3.COMPLEX_POST_MS)
    start_ex = g(pe3.START_EXCLUDE_MS); n_vol_est = int(n * vol_sr / cal_sr)
    pre_n = max(1, int(round(cal_sr * PRE_MS / 1000.0)))
    def ok_rule(tv):
        if tv < start_ex: return False
        if np.any((fv <= tv) & (tv <= lv)): return False
        for m_, pre_, post_ in ((is_simple, s_pre, s_post), (is_cplx, c_pre, c_post)):
            if np.any(m_ & (lv < tv) & (lv >= tv - pre_)) or np.any(m_ & (fv > tv) & (fv <= tv + post_)): return False
        return True
    ctrl = []
    for tc in rng.integers(pre_n + 2, max(pre_n + 3, n - int(round(cal_sr * 0.3)) - 2), N_CTRL * 6):
        tv = int(round(tc / cal_sr * vol_sr))
        if not ok_rule(tv): continue
        a150, pk150 = _amp(fz, tc, tc, cal_sr, 150); a300, pk300 = _amp(fz, tc, tc, cal_sr, 300)
        if not (np.isfinite(a150) and np.isfinite(a300)): continue
        later = fv[fv > tv]; nxt = int(round(later.min() / vol_sr * cal_sr)) if later.size else 10 ** 9
        ctrl.append((int(tc), a150, a300, pk150, pk300, nxt))
        if len(ctrl) >= N_CTRL: break
    LAST["ctrl"] = ctrl
    return out


def an_wrap(events, trace_vol, cell_folder, suffix, pipeline_name, brain_state, biological_cell_id=None):
    df = _orig_an(events, trace_vol, cell_folder, suffix, pipeline_name, brain_state, biological_cell_id)
    g = lambda ev, k, d=np.nan: getattr(ev, k, d)
    df["amp150_raw"] = [g(e, "amp150_raw") for e in events]; df["amp300_raw"] = [g(e, "amp300_raw") for e in events]
    df["pk150"] = [g(e, "pk150", -1) for e in events]; df["pk300"] = [g(e, "pk300", -1) for e in events]
    df["next_first_cal"] = [g(e, "next_first_cal", 10 ** 9) for e in events]; df["prev_last_cal"] = [g(e, "prev_last_cal", -10 ** 9) for e in events]
    df["cal_sr"] = [g(e, "cal_sr_") for e in events]; df["first_spike"] = [e.first_spike for e in events]; df["last_spike"] = [e.last_spike for e in events]
    df["call_id"] = len(EV_ROWS); EV_ROWS.append(df)
    for t, a150, a300, p150, p300, nxt in LAST["ctrl"]:
        CTRL_ROWS.append(dict(cell_folder=cell_folder, suffix=suffix, brain_state=brain_state, call_id=len(EV_ROWS) - 1, t_cal=t, amp150_raw=a150, amp300_raw=a300, pk150=p150, pk300=p300, next_first_cal=nxt))
    return df


pe3.choose_events, pe3._events_to_analysis_df = choose_wrap, an_wrap
pe3.run_pyr_event_cal3(db_path=r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv", max_cells=MAX_CELLS, spike_source="v9", motor_mode="chunked",
                       split_v9_motor_rest=False, save_single_cell_outputs=False, selection_pipelines=("event_distance",), population_summary_scope="none",
                       save_event_selection_outputs=False)
E = pd.concat(EV_ROWS, ignore_index=True); C = pd.DataFrame(CTRL_ROWS)
tag = "_test" if MAX_CELLS else ""
E.to_csv(os.path.join(OUT, f"fig2_events{tag}.csv"), index=False); C.to_csv(os.path.join(OUT, f"fig2_controls_rule{tag}.csv"), index=False)
print("saved", E.shape, C.shape, "calls", E.call_id.nunique(), "->", OUT)
