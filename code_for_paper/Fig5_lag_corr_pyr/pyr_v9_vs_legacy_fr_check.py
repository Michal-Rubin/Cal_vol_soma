"""Check: do the Fig. 6 FR values (spike_source='v9') and the model-compare FR values (legacy loader) differ because of the spike file?
Loads the same Pyr cells both ways, builds the true-FR series with the same helper and settings as the Fig. 6 notebook
(sigma 0.05 s, calcium mask on), and compares mean/SD FR with (a) all_cell_metrics.csv (Fig. 6) and (b) bias_metrics_model_compare.csv.
Read-only on data. Output: SST_Pyr_comparison_outputs/sigmaCal0.05_sigmaFR0.05/v9_vs_legacy_check/"""
import warnings, os
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import pyr_suite2p_based as psb
SRC = Path(r"z:\Adam-Lab-Shared\Data\Michal_Rubin\code\cal_vol_soma\SST_Pyr_comparison_outputs\sigmaCal0.05_sigmaFR0.05")
OUT = SRC / "v9_vs_legacy_check"; OUT.mkdir(exist_ok=True)
PYR_DB = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv"
rows = []
for source in ("v9", "legacy"):
    loaded = psb.load_cells_with_spike_pkls(db_path=PYR_DB, motor_mode="full", spike_source=source)
    for cell in loaded:
        if not cell.get("loaded"): continue
        for st in cell.get("states", []):
            st = dict(st); st["suite2pSpks"] = np.zeros(len(st["calDff"]))
            try:
                s, why = psb._build_state_true_pred_for_compare(cell, st, smooth_sigma_s=0.05, max_lag_s=0.5, scale_pred_to_true=False, use_cal_mask=True)
            except Exception as e:
                s, why = None, str(e)
            if s is None: rows.append({"source": source, "cell_path": cell["cell_path"], "error": why}); continue
            fr = np.asarray(s["true_fr"], float); fr = fr[np.isfinite(fr)]
            rows.append({"source": source, "cell_path": str(cell["cell_path"]), "state": st.get("state", st.get("name", "")),
                         "pkl": os.path.basename(str(st.get("pkl_path", ""))), "n_spikes": int(len(s["spk_idx"])), "n_bins": len(fr),
                         "mean_fr": fr.mean(), "std_fr": fr.std()})
    print(source, "done", flush=True)
r = pd.DataFrame(rows); r.to_csv(OUT / "fr_by_spike_source.csv", index=False); print(r.groupby("source").size().to_dict())
