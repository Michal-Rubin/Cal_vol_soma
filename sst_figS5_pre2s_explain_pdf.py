"""PDF explaining the final Fig. S5 panels (2-s baseline, mean-to-mean, non-overlapping, all layouts).
Reads only the outputs of sst_figS5_pre2s_nonoverlap.py (run that first). Read-only on the data."""
import textwrap
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
FIG = BASE / "figS5_pre2s_nonoverlap"
PDF = FIG / "figS5_pre2s_nonoverlap_EXPLAINED.pdf"
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})

r_df = pd.read_csv(FIG / "panel_r_hz_vs_pct.csv")
aic = pd.read_csv(FIG / "panel_dAIC.csv")
d_df = pd.read_csv(FIG / "panel_matched_effect_size.csv")


def pf(p):
    return "p<0.001" if p < 0.001 else f"p={p:.2g}"


def ci(v, lo, hi, f=".2f"):
    return f"{v:{f}} [{lo:{f}}, {hi:{f}}]"


class Doc:
    W, H, M = 8.27, 11.69, 0.7

    def __init__(self, pdf):
        self.pdf, self.fig = pdf, None
        self.new_page()

    def new_page(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
        self.fig = plt.figure(figsize=(self.W, self.H))
        self.y = self.H - self.M

    def _need(self, h):
        if self.y - h < self.M:
            self.new_page()

    def text(self, s, size=9, bold=False, width=105, gap=0.06, color="#222222"):
        lh = size / 72 * 1.35
        for para in s.split("\n"):
            for ln in textwrap.wrap(para, width) or [""]:
                self._need(lh)
                self.fig.text(self.M / self.W, self.y / self.H, ln, fontsize=size, va="top",
                              weight="bold" if bold else "normal", color=color)
                self.y -= lh
        self.y -= gap

    def h1(self, s):
        self.text(s, 14, True, width=70, gap=0.12)

    def h2(self, s):
        self.y -= 0.08
        self.text(s, 11, True, gap=0.06)

    def bullet(self, s):
        lh = 9 / 72 * 1.35
        for k, ln in enumerate(textwrap.wrap(s, 100)):
            self._need(lh)
            if k == 0:
                self.fig.text(self.M / self.W, self.y / self.H, "•", fontsize=9, va="top")
            self.fig.text((self.M + 0.15) / self.W, self.y / self.H, ln, fontsize=9, va="top", color="#222222")
            self.y -= lh
        self.y -= 0.05

    def table(self, df):
        lh = 8 / 72 * 1.3
        rows = df.to_string(index=False).split("\n")
        self._need(lh * len(rows))   # keep the table on one page
        for ln in rows:
            self._need(lh)
            self.fig.text(self.M / self.W, self.y / self.H, ln, fontsize=8, va="top", family="Courier New")
            self.y -= lh
        self.y -= 0.1

    def image(self, path, w_in):
        img = plt.imread(path)
        h_in = w_in * img.shape[0] / img.shape[1]
        self._need(h_in + 0.1)
        ax = self.fig.add_axes([self.M / self.W, (self.y - h_in) / self.H, w_in / self.W, h_in / self.H])
        ax.imshow(img)
        ax.axis("off")
        self.y -= h_in + 0.15

    def close(self):
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


with PdfPages(PDF) as pdf:
    d = Doc(pdf)
    d.h1("Fig. S5 (final version): absolute (Hz) vs. relative (%) FR change — 2-s baseline, non-overlapping windows")
    d.text("SST cells, window lengths 0.5, 2 and 5 s. Folder: " + str(FIG), 8, color="#666666")
    d.image(FIG / "figS5_summary_combined.png", d.W - 2 * d.M)

    d.h2("Question")
    d.text("Does SST somatic calcium follow the absolute change in firing rate (Hz) or the change relative to the "
           "ongoing rate (%)? The three panels test this in three ways: correlation strength (left), prediction of "
           "calcium events (middle), and comparing slow and fast cells after matching their FR change (right).")

    d.h2("Common definitions (all panels)")
    d.bullet("Candidate windows of length D (0.5, 2, 5 s) start every D/2 along each recording.")
    d.bullet("Calcium change ΔCa = mean z(window) − mean z(the 2 s just before the window starts). z = dF/F z-scored "
             "with a global 8th-percentile F0. Both sides are plain means (mean-to-mean).")
    d.bullet("Absolute FR change ΔFR (Hz) = FR in the window − mean FR in the same 2 s before the window.")
    d.bullet("Relative FR change (%) = 100 × ΔFR / FR(2 s before); windows with FR(2 s before) < 1 Hz are dropped "
             "because % is not defined there.")
    d.bullet("Because the reference is a fixed 2-s period (not the previous window of length D), Hz and % are compared "
             "against the same baseline at every window length.")
    d.bullet("Colours: blue = absolute (Hz), orange = relative (%), light blue = log2 FR ratio.")

    d.h2("Removing window overlap: all non-overlapping layouts")
    d.bullet("Each window uses the span [start − 2 s, start + D). Within a recording a window is kept only if this span "
             "does not share any sample with the span of the last kept window (greedy, in time order).")
    d.bullet("A layout is defined by where the first kept window starts: offset k × D/2. The number of layouts is "
             "ceil((D + 2 s)/(D/2)) = 10, 4 and 3 for D = 0.5, 2 and 5 s. Together the layouts contain every window "
             "exactly once, so no data are thrown away; inside a layout no two windows share samples.")
    d.bullet("Every statistic is computed separately in each layout and then averaged over layouts. Bootstrap CIs "
             "resample recordings or cells and draw a random layout in each resample, so the CI includes both "
             "between-cell and between-layout variability.")
    d.new_page()

    d.h1("Left panel — Hz vs. % correlation")
    d.image(FIG / "panel_r_hz_vs_pct.png", 2.6)
    d.bullet("For each layout: Pearson r between ΔCa and ΔFR (Hz) and between ΔCa and % change, across all kept "
             "windows of all cells. Plotted = mean r over layouts.")
    d.bullet("95% CI: 1000 bootstrap resamples of recordings (each with a random layout). p (grey) = fraction of "
             "resamples in which r(Hz) − r(%) ≤ 0, i.e. one-sided test that Hz correlates better.")
    d.table(pd.DataFrame({"D (s)": r_df["duration_s"], "layouts": r_df["n_layouts"],
                          "windows/layout": r_df["n_windows_per_layout"].round(0).astype(int),
                          "r Hz [CI]": [ci(*v) for v in r_df[["r_hz", "r_hz_lo", "r_hz_hi"]].to_numpy()],
                          "r % [CI]": [ci(*v) for v in r_df[["r_pct", "r_pct_lo", "r_pct_hi"]].to_numpy()],
                          "r Hz - r % [CI]": [ci(*v) for v in r_df[["r_diff", "r_diff_lo", "r_diff_hi"]].to_numpy()],
                          "p": [pf(x) if x > 0 else "p<0.001" for x in r_df["p_boot_diff_le0"]]}))
    d.text("Result: " + "; ".join(f"{r.duration_s:g} s: r(Hz) = {r.r_hz:.2f} vs r(%) = {r.r_pct:.2f} "
                                  f"(difference {r.r_diff:.2f} [{r.r_diff_lo:.2f}, {r.r_diff_hi:.2f}])"
                                  for r in r_df.itertuples())
           + ". At every window length calcium correlates more strongly with the absolute FR change, and the "
             "bootstrap CI of the difference excludes 0.")

    d.h1("Middle panel — detection model fit (ΔAIC)")
    d.image(FIG / "panel_dAIC_detection.png", 2.4)
    d.bullet("Calcium up-event: ΔCa z-scored within each recording × window length (recordings with ≥ 10 windows), "
             "event = z ≥ 2. Events are defined on all windows, then the non-overlapping layouts are taken.")
    d.bullet("Three logistic regressions, each P(event) ~ one predictor (2 parameters each): ΔFR (Hz), % change, and "
             "log2((FR_pre + ΔFR + 1)/(FR_pre + 1)), a less skewed relative measure.")
    d.bullet("AIC = 2k − 2 ln L. With equal k, ΔAIC = AIC(relative) − AIC(Hz) = 2 (ln L_Hz − ln L_rel). > 0 = the Hz "
             "model explains the events better; > 10 (dotted line) is a conventional threshold for strong support.")
    d.bullet("Bars = mean ΔAIC over layouts. Whiskers: 95% CI from 500 bootstrap resamples of cells, each with a "
             "random layout.")
    d.table(pd.DataFrame({"D (s)": aic["duration_s"], "Hz vs": aic["comparison"].str.replace("Hz vs ", ""),
                          "layouts": aic["n_layouts"], "windows/layout": aic["n_windows_per_layout"].round(0).astype(int),
                          "events/layout": aic["n_events_per_layout"].round(0).astype(int),
                          "dAIC [cell CI]": [ci(*v, f=".1f") for v in aic[["dAIC_mean", "ci_lo_cell_boot", "ci_hi_cell_boot"]].to_numpy()],
                          "layout range": [f"{a:.1f}-{b:.1f}" for a, b in aic[["layout_min", "layout_max"]].to_numpy()],
                          "% boot > 0": (100 * (1 - aic["frac_boot_le0"])).round(0).astype(int)}))
    a = aic[aic["comparison"] == "Hz vs %"]
    b = aic[aic["comparison"] == "Hz vs log2 ratio"]
    d.text("Result: the Hz model beats the % model at every window length (ΔAIC " +
           ", ".join(f"{r.dAIC_mean:.0f} [{r.ci_lo_cell_boot:.0f}, {r.ci_hi_cell_boot:.0f}]" for r in a.itertuples()) +
           " for 0.5 / 2 / 5 s; CI above 0). Against the log2 ratio the Hz model is also better on average (" +
           ", ".join(f"{r.dAIC_mean:.0f}" for r in b.itertuples()) +
           "), but the cell-bootstrap CIs include 0 (" +
           ", ".join(f"{100 * (1 - r.frac_boot_le0):.0f}%" for r in b.itertuples()) +
           " of resamples > 0), so this comparison is a consistent trend rather than a significant difference.")
    d.new_page()

    d.h1("Right panel — matched windows (effect size d)")
    d.image(FIG / "panel_matched_effect_size.png", 2.6)
    d.bullet("Across cells: low-FR cells (lowest quartile of recording mean FR) vs high-FR cells (highest quartile). "
             "Windows with FR increases ≥ 2.5 Hz are paired between a low-FR and a high-FR cell so that the pair has "
             "the same ΔFR in Hz (blue) or the same % change (orange), within tolerance (1 Hz or 5%).")
    d.bullet("Prediction: if calcium follows Hz, Hz-matched pairs give the same ΔCa (d ≈ 0) while %-matched pairs do "
             "not (the high-FR cell has a much larger Hz change for the same %, so a larger ΔCa, d > 0).")
    d.bullet("Matching is run separately in each layout. Pair difference = ΔCa(high) − ΔCa(low); averaged per low-side "
             "cell within a layout, then per cell over layouts. d = mean/SD of these per-cell values; 95% CI = "
             "bootstrap over cells; p = Wilcoxon signed-rank on the same per-cell values.")
    c = d_df[d_df["design"] == "cross_cell"]
    d.table(pd.DataFrame({"matched on": c["match_key"].map({"dFR_hz": "Hz", "pct_change": "%"}),
                          "D (s)": c["duration_s"], "layouts": c["n_layouts"],
                          "pairs/layout": c["pairs_per_layout"].round(1), "cells": c["n_cells"],
                          "dCa low": c["mean_low"].round(2), "dCa high": c["mean_high"].round(2),
                          "d [CI]": [ci(*v) for v in c[["d", "d_lo", "d_hi"]].to_numpy()],
                          "Wilcoxon": [pf(x) for x in c["wilcoxon_p_cells"]]}))
    hz, pc = c[c["match_key"] == "dFR_hz"], c[c["match_key"] == "pct_change"]
    d.text("Result: matched on Hz, slow and fast cells give the same calcium change (d = " +
           " / ".join(f"{r.d:.2f}" for r in hz.itertuples()) + ", " +
           " / ".join(pf(r.wilcoxon_p_cells) for r in hz.itertuples()) +
           "). Matched on %, the fast cell has the larger calcium change (d = " +
           " / ".join(f"{r.d:.2f}" for r in pc.itertuples()) + ", " +
           " / ".join(pf(r.wilcoxon_p_cells) for r in pc.itertuples()) +
           "), significant at 2 s and in the same direction at 0.5 and 5 s.")

    d.h2("Supplementary: within-cell matching")
    d.image(FIG / "panel_matched_effect_size_within_cell.png", 2.4)
    d.text("Within each recording, windows starting from low vs high FR (terciles of FR in the 2 s before) are matched "
           "the same way. Here the Hz-matched difference is also positive (higher starting FR → somewhat larger "
           "calcium change for the same Hz increase): " +
           ", ".join(f"{r.duration_s:g} s d = {r.d:.2f} ({pf(r.wilcoxon_p_cells)})"
                     for r in d_df[(d_df["design"] == "within_cell") & (d_df["match_key"] == "dFR_hz")].itertuples()) +
           ". This is the opposite of what a % code predicts (a % code would give a smaller response from a higher "
           "starting rate), so it does not support %, but it shows that Hz alone does not explain everything (one possible "
           "reason, not tested here, is supralinear calcium summation at higher rates). The 5-s %-matched within-cell "
           "value is based on only 6 cells and should not be interpreted.", 9)
    d.new_page()

    d.h1("Files in this folder")
    for s in ("panel_r_hz_vs_pct.svg / .csv / panel_r_per_layout.csv — left panel; r in each layout.",
              "panel_dAIC_detection.svg / panel_dAIC.csv / panel_dAIC_per_layout.csv — middle panel.",
              "panel_matched_effect_size.svg / .csv — right panel (across cells); the CSV also has within-cell rows.",
              "panel_matched_effect_size_within_cell.svg — supplementary within-cell version.",
              "figS5_summary_combined.svg — the three panels side by side (for layout only; use the separate SVGs).",
              "matched_combined/matched_<design>_<match>_<D>s.svg — per-cell ΔCa of the low and high side (averaged "
              "over layouts), lines connect the two sides of the same low-side cell; black = mean ± SEM. "
              "matched_<design>_<match>_overview.svg shows the three window lengths together. "
              "matched_per_cell_values.csv has the plotted values.",
              "Every figure is also saved as PNG (600 dpi) and PDF. Text: Arial, titles 8 pt, everything else 6 pt.",
              "Code: sst_figS5_pre2s_nonoverlap.py (analysis + figures) and sst_figS5_pre2s_explain_pdf.py (this PDF). "
              "Inputs (read only): baseline_pre2s/sst_fr_calcium_windows_with_pre2s.csv and "
              "matched_pre2s/C_nonoverlap_all_layouts/layout_k/sst_fr_calcium_matched_pairs.csv."):
        d.bullet(s)
    d.close()
print("[SAVED]", PDF)
