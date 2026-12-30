"""Rerun of the no-lag model compare (notebook Pyr_suite2p_2.ipynb cell 21B) with the v9 spike files, as in cell 21 (main run).
Writes to ...\Pyr\model_compare\allC_no_lag_models\v9\ (new subfolder; the old July legacy-spike output is not touched)."""
import warnings
warnings.filterwarnings("ignore")
import pyr_suite2p_based as psb
cells = psb.load_cells_with_spike_pkls(db_path=r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv", motor_mode="full", spike_source="v9")
res = psb.compare_suite2p_and_cascade_bias_metrics(
    loaded_cells=cells,
    summary_out_dir=r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\model_compare\allC_no_lag_models",
    include_suite2p=True, include_cascade=False, cascade_model_name="GC8_EXC_30Hz_smoothing50ms_high_noise",
    cascade_model_folder=r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\code\cal_vol_soma\Pretrained_models",
    report_scaled_and_unscaled=True, scale_pred_to_true_suite2p=True, lag_correction_mode="median",
    scale_pred_to_true_cascade=False, use_lag_correction=False, save_svg=True)
print("DONE", res.attrs.get("summary_csv"))
