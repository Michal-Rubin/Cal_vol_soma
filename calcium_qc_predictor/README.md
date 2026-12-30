# Calcium QC Predictor

This project predicts 60-s segment quality `Q` from calcium dF/F and acquisition metadata only.
It is not a firing-rate decoder, spike decoder, deconvolution pipeline, CASCADE model, or MLspike model.

## Data

The default loader reads `SST_Final.csv`, finds each cell folder, and loads:

`corrDict_meadianLag_frSm0.05_calSm0.05.pkl`

The sigmas are configurable with `Config.corrdict_fr_sigma` and `Config.corrdict_cal_sigma`.
Each recording is split into non-overlapping 60-s segments. For each segment, `Q` is calculated from
the paired `ca_used` and `fr_on_ca` values over that same 60-s interval, using the stored median-lag
correction when available. Firing rate is used only to define this training label and is never used as
a model input.
If `calMask.csv` exists in the recording folder, masked calcium frames are set to `NaN`.
They are not removed, so long masked gaps are not falsely concatenated.

## Models

- Model 0: outer-fold mean baseline.
- Model 1: continuous calcium trace-quality features; no event detection.
- Model 2: fixed-frequency PSD-only features from 1/30 Hz to 10 Hz.
- Model 3: tests whether PSD adds predictive value beyond Model 1 on matched PSD-supported recordings.
- Model 4: shallow, regularized nonlinear interactions.
- Model 5: optional CNN only if enough independent data exist; disabled by default.

Full PSD bins are fixed physical frequencies: `psd_bin_00` is 1/30 Hz and the final bin is 10 Hz.
The bins use integrated-power normalization, so they represent spectral shape rather than raw fluorescence amplitude.
A 30-s Welch window is used to support the 1/30-Hz lower bound. Each included 60-s segment supports
three overlapping 30-s Welch windows.

Grouped nested cross-validation prevents leakage across animals/cells. Imputation, scaling,
PCA, feature selection, and hyperparameter tuning are fit only inside training folds.

## Run

```bash
pip install -r calcium_qc_predictor/requirements.txt
python -m calcium_qc_predictor.main_analysis
```

The default initial model set is:

```python
config.models_to_run = [
    "model_0_fold_mean_baseline",
    "model_1A_time_ridge",
    "model_1B_time_elastic_net",
    "model_2A_psd_summary_ridge",
    "model_3A_combined_summary_ridge",
]
```

If `model_3A_combined_summary_ridge` is selected, the code also runs
`model_1A_time_ridge_psd_supported_subset` internally for the paired PSD comparison.
To add exploratory models later, append their names to `Config.models_to_run`.

Outputs are saved under `Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\SST_cal_clasifier_outputs`.

Additional QC outputs:

- `recording_qc.csv`
- `psd_grid_metadata.csv`
- `psd_supported_recording_ids.csv`
- `model_run_status.csv`

Run tests:

```bash
pytest calcium_qc_predictor/tests -q
```
