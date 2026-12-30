"""Write a PDF that explains each Fig. S5 summary panel and how its analysis was done.
Reads only the CSV/PNG outputs of sst_figS5_summary_panels.py (run that first). Read-only on the data."""
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
FIG = BASE / "figS5_summary_panels"
PDF = FIG / "figS5_summary_panels_EXPLAINED.pdf"
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})

r_df = pd.read_csv(FIG / "panel_r_hz_vs_pct.csv")
aic = pd.read_csv(FIG / "panel_dAIC.csv")
d_df = pd.read_csv(FIG / "panel_matched_effect_size.csv")


def pf(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3g}"


class Doc:
    W, H, M = 8.27, 11.69, 0.7  # A4 inches, margin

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

    def text(self, s, size=9, bold=False, width=105, gap=0.06, indent=0.0, color="#222222"):
        lh = size / 72 * 1.35
        lines = []
        for para in s.split("\n"):
            lines += textwrap.wrap(para, width - int(indent * 12)) or [""]
        for ln in lines:
            self._need(lh)
            self.fig.text((self.M + indent) / self.W, self.y / self.H, ln, fontsize=size, va="top",
                          weight="bold" if bold else "normal", color=color, family="monospace" if size < 0 else None)
            self.y -= lh
        self.y -= gap

    def h1(self, s):
        self.text(s, 14, True, gap=0.12)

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
        s = df.to_string(index=False)
        lh = 8 / 72 * 1.3
        for ln in s.split("\n"):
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
    d.h1("Fig. S5 summary panels: absolute (Hz) vs. relative (%) FR change — what each panel shows and how")
    d.text("SST cells, window lengths 0.5, 2 and 5 s. Source folder: " + str(BASE), 8, color="#666666")
    d.image(FIG / "figS5_summary_combined.png", d.W - 2 * d.M)

    d.h2("Question")
    d.text("Does the calcium change of an SST soma follow the absolute change in firing rate (Hz), or the change "
           "relative to the cell's ongoing rate (%)? If calcium tracks Hz, the same +5 Hz should give the same calcium "
           "change in a slow cell (where it is a large %) and in a fast cell (where it is a small %). The three panels "
           "test this in three independent ways: correlation strength (left), event prediction (middle) and a matched "
           "comparison between slow and fast cells (right).")

    d.h2("Common definitions (all panels)")
    d.bullet("Candidate windows: in each recording, windows of length D (0.5, 2, 5 s) slide along the trace with a step "
             "of D/2, so consecutive windows overlap by half. Masked/edge samples are excluded.")
    d.bullet("Calcium change (y in all panels) = auc_diff_per_s = [AUC of z-scored calcium in the current window − AUC "
             "in the immediately preceding window of the same length D] / D. Units: z (noise-SD units of dF/F).")
    d.bullet("FR change, absolute: dFR_hz = FR(current window) − FR(previous window), in Hz.")
    d.bullet("FR change, relative: pct_change = 100 × dFR_hz / FR(previous window). Windows with a previous-window FR "
             "below the minimum baseline are dropped because % is undefined there.")
    d.bullet("Colour code is the same everywhere: blue = absolute (Hz), orange = relative (%).")
    d.bullet("Statistics never treat windows as independent: CIs are bootstrapped over recordings/cells and tests use "
             "one value per cell, because overlapping windows share samples.")

    # ---------------- panel 1 ----------------
    d.new_page()
    d.h1("Left panel — Hz vs. % correlation")
    d.image(FIG / "panel_r_hz_vs_pct.png", 3.0)
    d.h2("What it shows")
    d.text("Pearson r between the calcium change and the FR change, computed once with the change in Hz (blue) and "
           "once with the change in % (orange), for each window length. Higher r = the FR measure explains more of "
           "the calcium change.")
    d.h2("How it was computed")
    d.bullet("All candidate windows of a given length are pooled across recordings; r is computed on the same windows "
             "for Hz and for % (rows missing either value dropped).")
    d.bullet(f"95% CI (vertical lines): {1000} bootstrap resamples over recordings — whole recordings are drawn with "
             "replacement and r is recomputed. Resampling recordings (not windows) keeps the correlated, overlapping "
             "windows of one recording together, so the CI is not artificially narrow.")
    d.bullet("p (grey, top): from the same bootstrap, the fraction of resamples in which r(Hz) − r(%) ≤ 0 "
             "(one-sided test that Hz correlates better). p<0.001 = no resample out of 1000 had r(%) ≥ r(Hz).")
    d.h2("Result")
    t = r_df[["duration_s", "n_windows", "n_recordings", "r_dFR_hz", "r_pct_change", "r_diff_hz_minus_pct",
              "r_diff_lo", "r_diff_hi", "p_boot_diff_le0"]].copy()
    t.columns = ["D (s)", "n win", "n rec", "r Hz", "r %", "r Hz−%", "CI lo", "CI hi", "p boot"]
    d.table(t.round(3))
    d.text("At every window length calcium correlates more strongly with the absolute FR change than with the "
           "relative change, and the difference is robust to resampling recordings. r grows with window length because "
           "longer windows average out spike-count noise and the calcium decay lag.")

    # ---------------- panel 2 ----------------
    d.new_page()
    d.h1("Middle panel — Detection model fit (ΔAIC)")
    d.image(FIG / "panel_dAIC_detection.png", 2.7)
    d.h2("What it shows")
    d.text("Which FR measure better predicts whether a window contains a detectable calcium increase. Bar height = "
           "AIC(% model) − AIC(Hz model). Positive = the Hz model fits better.")
    d.h2("How it was computed (Part 10 of SST_FR_calcium_per_cell_response.ipynb)")
    d.bullet("Event definition: within each recording and window length, the calcium change of every window is "
             "z-scored against all windows of that recording and length (recordings with < 10 windows dropped). "
             "Up-event = 1 if this z ≥ +2 SD, otherwise 0.")
    d.bullet("Two logistic regressions per window length, fit on exactly the same windows: "
             "P(up-event) ~ dFR_hz   and   P(up-event) ~ pct_change. Standard errors clustered by cell.")
    d.bullet("AIC = 2k − 2·log-likelihood (lower = better fit). Both models have the same number of parameters (k = 2), "
             "so ΔAIC is just the difference in fit. Rule of thumb: ΔAIC > 10 = strong support for the better model.")
    d.h2("Overlap correction (what is plotted)")
    d.bullet("Overlapping windows share samples, which inflates AIC (it treats every row as independent). The plotted "
             "values therefore use NON-OVERLAPPING windows only: a window is kept only if its full span (previous window "
             "+ current window) shares no samples with another kept window. Windows start every D/2 and a kept span is 2D, "
             "so there are exactly 4 possible layouts (keep windows 1,5,9..., 2,6,10..., 3,7,11..., 4,8,12...). "
             "Together the 4 layouts contain every window exactly once; the analysis is run in each and the "
             "MEAN ΔAIC over the 4 layouts is plotted.")
    d.bullet("95% CI (black lines): 500 bootstrap resamples of whole cells (each resample also draws one of the 4 layouts at random).")
    d.bullet("Two relative models are compared with the Hz model: raw % change (dark) and log2((FR_cur+1)/(FR_prev+1)) "
             "(light). The log ratio removes the extreme skew of %, so it is the fairer competitor.")
    d.bullet("Dotted line = ΔAIC 10 (rule of thumb for strong support).")
    d.h2("Result")
    ac = pd.read_csv(FIG / "panel_dAIC_corrected.csv")
    t = ac[["duration_s", "comparison", "n_nonoverlap_windows", "n_events_nonoverlap", "dAIC_all_windows",
            "dAIC_nonoverlap_mean", "ci_lo_cell_boot", "ci_hi_cell_boot", "frac_boot_le0"]].copy()
    t.columns = ["D (s)", "comparison", "n win", "events", "ΔAIC all win", "ΔAIC non-ovl", "CI lo", "CI hi", "p boot"]
    d.table(t.round(2))
    d.text("After removing overlap the ΔAIC values shrink 3-4 fold (as expected: each sample is no longer counted ~4 "
           "times) but stay positive at every window length and in every one of the 4 layouts (min-max in table). "
           "Against raw % the Hz model is clearly better (ΔAIC 17-41, cell-bootstrap CI excludes 0 at all lengths). "
           "Against the fairer log-ratio model the Hz model still fits better (ΔAIC 9-18); the CI excludes 0 at 0.5 s "
           "and just includes 0 at 2 s (96% of resamples > 0) and 5 s (90% > 0, only ~20 events).")
    d.h2("Caveats")
    d.bullet("Event counts in the non-overlapping data are small at 5 s (≈21 events), so that point is the least certain.")
    d.bullet("This panel is supporting evidence; the left and right panels make the main point.")

    # ---------------- panel 3 ----------------
    d.new_page()
    d.h1("Right panel — Matched windows (effect size d)")
    d.image(FIG / "panel_matched_effect_size.png", 3.0)
    d.h2("What it shows")
    d.text("Slow-firing and fast-firing SST cells are compared on windows where their FR changes are made equal — "
           "either equal in Hz (blue) or equal in % (orange). d is the difference in calcium change (fast − slow cells), "
           "in units of its spread across cells. d ≈ 0 = both groups respond the same.")
    d.text("Logic of the test:", 9, True, gap=0)
    d.bullet("Matched on Hz (blue): both groups get the same Hz increase, but for slow cells this is a ~5× larger % "
             "increase. If calcium followed %, slow cells should respond more (d < 0). If calcium follows Hz, d ≈ 0.")
    d.bullet("Matched on % (orange): both groups get the same % increase, but for fast cells this is a larger Hz "
             "increase. If calcium follows Hz, fast cells should respond more (d > 0). If calcium followed %, d ≈ 0.")
    d.h2("How it was computed (Part 9, cross-cell design)")
    d.bullet("Groups: each recording's mean FR over the whole trace. Low-FR group = bottom quartile of recordings; "
             "high-FR group = top quartile.")
    d.bullet("Only FR-increase windows with dFR ≥ 2.5 Hz are used (valid % and calcium change required).")
    d.bullet("Matching, per window length: low-FR windows are taken in random order and each is paired with the nearest "
             "unused high-FR window on the matching variable, within ±1 Hz (Hz matching) or ±5 percentage points "
             "(% matching). Unmatched windows are discarded.")
    d.bullet("For each pair: difference = calcium change (high-FR window) − calcium change (low-FR window).")
    d.bullet("Cell as the unit: pair differences are averaged per low-FR recording, giving one value per cell. "
             "d = mean / SD of these per-cell values. 95% CI (vertical line): 1000 bootstrap resamples of cells. "
             "p (coloured, top; blue row = Hz-matched, orange row = %-matched) = Wilcoxon signed-rank test of the "
             "per-cell values against 0. CI and p therefore use the same unit (cells), so they agree.")
    d.h2("Result")
    t = d_df[["match_key", "duration_s", "n_pairs", "n_cells", "mean_cell_diff", "d", "d_lo", "d_hi", "p_cells"]].copy()
    t["match_key"] = t["match_key"].map({"dFR_hz": "Hz", "pct_change": "%"})
    t.columns = ["matched", "D (s)", "pairs", "cells", "mean diff (z)", "d", "CI lo", "CI hi", "p cells"]
    d.table(t.round(3))
    hz = d_df[d_df["match_key"] == "dFR_hz"]
    pc = d_df[d_df["match_key"] == "pct_change"]
    d.text("Matched on Hz: no significant difference between fast and slow cells at any window length "
           f"({', '.join(pf(p) for p in hz['p_cells'])}); all CIs include 0. The small negative d values are not "
           "reliable. So a several-fold larger % change in slow cells does not produce a larger calcium change.")
    d.text("Matched on %: fast cells (larger Hz change) show a larger calcium change, significant at 2 s "
           f"({pf(pc.loc[pc['duration_s'] == 2.0, 'p_cells'].iloc[0])}), same direction but not significant at 5 s "
           f"({pf(pc.loc[pc['duration_s'] == 5.0, 'p_cells'].iloc[0])}; few cells/pairs), and absent at 0.5 s "
           "where calcium barely follows FR at all (see left panel, r ≈ 0.15).")
    d.text("Together: equal Hz → equal calcium; equal % → unequal calcium. Calcium follows the absolute FR change.")
    d.h2("Caveats")
    d.bullet("Few cells, especially at 5 s (pairs and cells in the table). Absence of a difference when matched on Hz is "
             "not proof of equality; the CI width shows the range of effects compatible with the data.")
    d.bullet("Bootstrap percentile CIs with ~12–20 cells are approximate; at 5 s (%-matched) the CI just excludes 0 "
             "while the Wilcoxon p = 0.09 — treat this point as a trend.")
    d.bullet("'Cell' here = one low-FR recording (the unit used by Part 9's test).")
    d.bullet("Robustness check already run (not plotted): Part 9 repeated with calcium and FR referenced to the 2 s "
             "before each window, on all windows and on non-overlapping windows only "
             "(BASE/matched_pre2s/comparison_original_vs_pre2s.csv). Hz-matched stayed non-significant in every "
             "version; %-matched at 2 s stayed significant.")

    d.h2("Files")
    d.text(f"Panels (separate SVG/PNG/PDF each) and CSVs: {FIG}\nCode: sst_figS5_summary_panels.py (panels), "
           "sst_figS5_explain_pdf.py (this document). Inputs: sst_fr_calcium_candidate_windows_with_signed_bins.csv, "
           "sst_fr_calcium_detection_model_comparison.csv, sst_fr_calcium_matched_pairs.csv, "
           "sst_fr_calcium_matched_pairs_summary.csv.", 8)
    d.close()
print("[SAVED]", PDF)
