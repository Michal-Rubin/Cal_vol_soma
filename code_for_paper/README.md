# code_for_paper

Copies only; originals in the parent folder are unchanged.
Run scripts with `shared_modules/` and the figure's own folder on PYTHONPATH.

Data are read from Z:\Adam-Lab-Shared\Data\Michal_Rubin\... (read-only). Pyramidal DB: Dendrites\PyrAll.csv.
Fig S5 scripts: set `CS_ISO=relaxed` before running.

| Figure folder | Source | Type |
|---|---|---|
| Fig1_Fig3_example_traces | forFigure.ipynb cells [0, 1, 2, 3, 4, 6, 7, 8, 9] | notebook |
| Fig2_pyr_events | pyr_review_fig2_capture.py | script |
| Fig2_pyr_events | pyr_review_fig2_stats.py | script |
| Fig4_SST_dFR_windows | sst_fig4c_pre2s_nonoverlap.py | script |
| Fig4_SST_dFR_windows | sst_fig4D_pre2s_nonoverlap.py | script |
| Fig4_SST_dFR_windows | sst_matched_prevwin_layouts.py | script |
| Fig4_SST_dFR_windows | SST_FR_calcium_per_cell_response.ipynb cells [15, 16] | notebook |
| Fig5_lag_corr_pyr | run_model_compare_no_lag_v9.py | script |
| Fig5_lag_corr_pyr | pyr_v9_vs_legacy_fr_check.py | script |
| Fig6_features_and_CS_removal | sst_pyr_property_interactions.py | script |
| Fig6_features_and_CS_removal | compare_cell_clustered_inference.py | script |
| Fig6_features_and_CS_removal | pyr_removed_slope_interactions.py | script |
| Fig6_features_and_CS_removal | sst_fig6D_plateau_fit.py | script |
| Fig6_features_and_CS_removal | pyr_review_fig6_random_removal.py | script |
| Fig6_features_and_CS_removal | pyr_review_fig6_fast_null.py | script |
| Fig6_features_and_CS_removal | pyr_review_fig6_summary.py | script |
| Fig6_features_and_CS_removal | SST_Pyr_direct_comparison.ipynb cells [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13] | notebook |
| Fig6_features_and_CS_removal | Pyr_suite2p_2.ipynb cells [0, 20, 21, 23, 24] | notebook |
| FigS1_brain_states | pyr_review_S1BC_state_stats.py | script |
| FigS1_brain_states | pyr_brainS_charectrizaion.ipynb cells [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] | notebook |
| FigS2_SST_abs_vs_rel_dFR | sst_figS5_final_prevwin.py | script |
| FigS2_SST_abs_vs_rel_dFR | sst_figS5_final_scatter.py | script |
| FigS2_SST_abs_vs_rel_dFR | sst_r_hz_bootstrap_ci.py | script |
| FigS2_SST_abs_vs_rel_dFR | sst_r_hz_shift_null.py | script |
| FigS2_SST_abs_vs_rel_dFR | sst_review_S2D_mouse_stats.py | script |
| FigS3_pyr_event_rates | pyr_figS2_event_rate_panels.py | script |
| FigS3_pyr_event_rates | pyr_figS2_fr_sd_vs_mean.py | script |
| FigS4_SST_corr_controls | sst_review_S4_mouse_stats.py | script |
| FigS4_SST_corr_controls | sst_review_S4GH_dropone.py | script |
| FigS4_SST_corr_controls | sst_review_S4D_fourstate.py | script |
| FigS4_SST_corr_controls | sst_length_control.py | script |
| FigS5_CS_rate_and_calcium | pyr_cs_calcium_sustain.py | script |
| FigS5_CS_rate_and_calcium | pyr_cs_sustain_regime.py | script |
| FigS5_CS_rate_and_calcium | pyr_cs_sustain_regime_sigma.py | script |
| FigS5_CS_rate_and_calcium | pyr_cs_leadlag.py | script |
| FigS5_CS_rate_and_calcium | pyr_cs_transition_permutation.py | script |
| FigS5_CS_rate_and_calcium | pyr_cs_claims_figure_data.py | script |
| FigS5_CS_rate_and_calcium | pyr_review_S5D_same44.py | script |
| FigS5_CS_rate_and_calcium | pyr_review_S5_lag_sensitivity.py | script |
| FigS5_CS_rate_and_calcium | pyr_review_S5_lag167_panels.py | script |
| FigS5_CS_rate_and_calcium | CS_claims_figure_v3.ipynb cells [0, 1, 2, 3, 4, 5] | notebook |
| Methods_spike_detection | qixin_spike_detection_9.py | script |
| Methods_spike_detection | calcium_transient_gui.py | script |
| Methods_spike_detection | complex_spike_detection_9.ipynb cells [0, 1, 3, 4, 5, 6] | notebook |

shared_modules/ holds local modules imported by the above:
AnalasysFunction.py, Calciumdetection.py, calVol_new.py, pyr_event_cal2_pipeline.py, pyr_event_cal3_pipeline.py, pyr_suite2p_based.py, spike_index_utils.py
**Known issue:** Fig1_Fig3_example_traces/forFigure_cleaned.py has a stray pasted path list after OUT_SVG (~line 1847); it is copied verbatim from the original notebook cell and must be deleted by hand. All other .py files compile.
