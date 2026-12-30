"""Fast version of the Fig. 6 random-removal null (reviewer response). READ-ONLY on all existing outputs; writes only to
<Pyr>/model_compare/review_controls_fig6/fast/.

Same removal construction as pyr_review_fig6_random_removal.py (copies of the notebook helpers), but instead of the full model-compare run it computes only what Fig. 6
uses, with the SAME psb functions and conventions:  calcium-FR Pearson r (lag-corrected with the median calcium lag across the recordings of the run, as
lag_correction_mode="median"), mean / std / CV of the smoothed true FR, and ISI CV.   Validation: `validate` must reproduce the saved removed table.
Usage:  python pyr_review_fig6_fast_null.py validate | run <mode> <n_draws> [seed0]     (mode = random_nocomplex | random_any)
"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyr_review_fig6_random_removal as R
psb = R.psb
FAST = os.path.join(R.OUT, "fast"); os.makedirs(FAST, exist_ok=True)
Y = "pearson_corr_calcium_vs_true_fr"


def metrics(cells_in):
    """per-state metrics for a list of (removed) cells, median calcium lag taken across these states"""
    items = [(c, st) for c in cells_in if bool(c.get("loaded", False)) for st in c.get("states", [])]
    lags = []
    for c, st in items:
        s, _ = psb._build_state_true_pred_for_compare(cell=c, st=st, smooth_sigma_s=0.05, max_lag_s=0.5, scale_pred_to_true=False, use_lag_correction=False, use_cal_mask=True)
        if s is not None and np.isfinite(float(s.get("cal_optimal_lag_s", np.nan))): lags.append(float(s["cal_optimal_lag_s"]))
    lag = float(np.nanmedian(lags)) if lags else np.nan; rows = []
    for c, st in items:
        s, _ = psb._build_state_true_pred_for_compare(cell=c, st=st, smooth_sigma_s=0.05, max_lag_s=0.5, scale_pred_to_true=False, use_lag_correction=True,
                                                      fixed_calcium_lag_s=lag, use_cal_mask=True)
        if s is None: continue
        fr = np.asarray(s["true_fr"], dtype=float); v = fr[np.isfinite(fr)]
        mean = float(np.nanmean(v)) if v.size else np.nan; sd = float(np.nanstd(v)) if v.size else np.nan
        cv = sd / mean if (v.size and abs(mean) > 1e-12) else np.nan
        isi_cv, _, _, _ = psb._isi_cv_from_spike_idx(s.get("spk_idx", []), vol_sr_hz=float(s["vol_sr"]), vol_mask=s.get("vol_mask", None), vol_len=int(s["vol_len"]))
        rows.append(dict(cell_path=str(c.get("cell_path", "")), state=str(st.get("state", "main")), **{Y: s["corr_calcium_vs_true_fr"]}, mean_true_fr_hz=mean, std_true_fr_hz=sd, cv_true_fr=cv, isi_cv=isi_cv))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cmd = sys.argv[1]
    cells = psb.load_cells_with_spike_pkls(db_path=r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv", motor_mode="full", spike_source="v9")
    aud = pd.read_csv(R.AUDIT); used = set(zip(aud[aud.used == True].cell_path.astype(str), aud[aud.used == True].state.astype(str)))
    if cmd == "validate":
        t = time.time(); rc, au = R.build(cells, "complex", 1.0, 60.0); t1 = time.time(); m = metrics(rc); print("build s", round(t1 - t, 1), "metrics s", round(time.time() - t1, 1))
        old = pd.read_csv(os.path.join(R.OUT, "per_cell_replicate.csv")); old = old[old[Y].notna()].drop_duplicates(["cell_path", "state"])
        j = m.merge(old, on=["cell_path", "state"], suffixes=("_f", "_o")); print("matched", len(j), "of", len(m), len(old))
        for c in (Y, "mean_true_fr_hz", "std_true_fr_hz", "cv_true_fr", "isi_cv"): print(c, "max |diff|", float((j[c + "_f"] - j[c + "_o"]).abs().max()))
        # also a random draw against the slow result (draw 0 of random_any)
        rng = np.random.default_rng(1000); rc2, _ = R.build(cells, "random_any", 1.0, 60.0, rng=rng, only_keys=used); m2 = metrics(rc2)
        o2 = pd.read_csv(os.path.join(R.OUT, "per_cell_random_any_00.csv")); o2 = o2[o2[Y].notna()].drop_duplicates(["cell_path", "state"]); j2 = m2.merge(o2, on=["cell_path", "state"], suffixes=("_f", "_o"))
        print("random_any draw 0: matched", len(j2), "of", len(m2), len(o2), "; max |delta r|", float((j2[Y + "_f"] - j2[Y + "_o"]).abs().max()))
    elif cmd == "run":
        mode = sys.argv[2]; n = int(sys.argv[3]); s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 5000; out = os.path.join(FAST, f"{mode}_draws.csv"); rows = []
        if os.path.exists(out): prev = pd.read_csv(out); rows = [prev]; done = set(prev.draw.unique())
        else: done = set()
        for i in range(n):
            if i in done: continue
            rng = np.random.default_rng(s0 + i); rc, au = R.build(cells, mode, 1.0, 60.0, rng=rng, only_keys=used)
            if not rc: continue
            m = metrics(rc); m["draw"] = i; m["frac_removed"] = float(au[au.used == True].frac_removed.mean()); rows.append(m)
            if (i + 1) % 25 == 0 or i == n - 1: pd.concat(rows, ignore_index=True).to_csv(out, index=False); print("draw", i + 1, flush=True)
        pd.concat(rows, ignore_index=True).to_csv(out, index=False)
