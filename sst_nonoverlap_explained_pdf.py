"""Write NONOVERLAP_CORRECTION_EXPLAINED.pdf: how the non-overlapping-window correction works (with diagram).
Read-only on data; only writes the PDF and the diagram (SVG/PNG) into BASE."""
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
PDF = BASE / "NONOVERLAP_CORRECTION_EXPLAINED.pdf"
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})
LAY_COL = ["#1f4e8c", "#e08214", "#4daf4a", "#984ea3"]


# ---------------- diagram ----------------
def diagram(path):
    D, step, ref = 2.0, 1.0, 2.0          # example: 2-s windows, previous-window baseline (ref = D)
    starts = np.arange(2.0, 12.0, step)
    n_lay = int(np.ceil((D + ref) / step))
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.6), gridspec_kw={"height_ratios": [1.5, 1]})
    ax = axes[0]
    for i, s in enumerate(starts):
        k = i % n_lay
        ax.barh(i, ref, left=s - ref, height=0.6, color="#d9d9d9", edgecolor="none")
        ax.barh(i, D, left=s, height=0.6, color=LAY_COL[k], edgecolor="none")
        ax.text(s + D + 0.15, i, f"layout {k + 1}", va="center", fontsize=6, color=LAY_COL[k])
    ax.invert_yaxis()
    ax.set_yticks(range(len(starts)))
    ax.set_yticklabels([f"window {i + 1}" for i in range(len(starts))], fontsize=6)
    ax.set_xlim(-0.2, 15.5)
    ax.set_xlabel("Time (s)", fontsize=6)
    ax.tick_params(labelsize=6)
    ax.set_title("A. All windows (D = 2 s, a new window every 1 s). Grey = baseline period, colour = window.\n"
                 "Each window + its baseline spans 4 s, so it shares samples with the 3 windows before and after it.",
                 fontsize=8, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax = axes[1]
    for k in range(n_lay):
        for i, s in enumerate(starts):
            if i % n_lay == k:
                ax.barh(k, ref, left=s - ref, height=0.6, color="#d9d9d9", edgecolor="white", lw=0.8)
                ax.barh(k, D, left=s, height=0.6, color=LAY_COL[k], edgecolor="white", lw=0.8)
    ax.invert_yaxis()
    ax.set_yticks(range(n_lay))
    ax.set_yticklabels([f"layout {k + 1}" for k in range(n_lay)], fontsize=6)
    ax.set_xlim(-0.2, 15.5)
    ax.set_xlabel("Time (s)", fontsize=6)
    ax.tick_params(labelsize=6)
    ax.set_title("B. The same windows split into 4 layouts. Inside a layout no two spans share a sample;\n"
                 "together the 4 layouts contain every window once.", fontsize=8, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(str(path) + ".svg", bbox_inches="tight")
    fig.savefig(str(path) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


DIAG = BASE / "nonoverlap_layouts_diagram"
diagram(DIAG)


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
        self._need(lh * len(rows))
        for ln in rows:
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


lay = pd.DataFrame({
    "baseline": ["previous window"] * 3 + ["2 s before"] * 3,
    "D (s)": [0.5, 2, 5] * 2,
    "step (s)": [0.25, 1, 2.5] * 2,
    "span = baseline + D (s)": [1.0, 4.0, 10.0, 2.5, 4.0, 7.0],
    "layouts": [4, 4, 4, 10, 4, 3],
    "windows per layout": [7306, 1843, 714, 2872, 1843, 951],
    "in exactly 1 layout": ["97.9%", "95.1%", "98.2%", "97.9%", "95.1%", "98.2%"],
})

with PdfPages(PDF) as pdf:
    d = Doc(pdf)
    d.h1("Non-overlapping-window correction: what it does and why")
    d.text("SST FR–calcium analysis, window lengths 0.5, 2 and 5 s. Used in Fig. 4c, 4D and the Fig. S5 panels "
           "(both the previous-window and the 2-s-baseline versions).", 8, color="#666666")

    d.h2("1. The problem")
    d.bullet("Candidate windows of length D start every D/2, so neighbouring windows overlap by half.")
    d.bullet("Every measure also uses a baseline period just before the window: the previous window (length D) or "
             "the 2 s before the window. So one window plus its baseline covers the span [start − baseline, start + D).")
    d.bullet("Neighbouring spans share many samples. For example, with D = 2 s and the previous-window baseline, the span "
             "is 4 s long and a new window starts every 1 s, so each sample falls in 4 spans. The same calcium "
             "transient and the same spikes are counted several times.")
    d.bullet("Statistics that treat windows as independent then overstate the amount of data: p-values come out too "
             "small, confidence intervals too narrow, and model comparisons such as ΔAIC too large (ΔAIC scales with "
             "the number of windows).")

    d.h2("2. The rule: keep only windows whose spans do not touch")
    d.bullet("Within each recording, go through the windows in time order. Keep a window only if its span starts at or "
             "after the end of the span of the last kept window. Otherwise skip it.")
    d.bullet("Result: in the kept set no two windows share a single sample, neither in the window nor in the baseline. "
             "Each kept window is a separate piece of data.")

    d.h2("3. Layouts: the correction without throwing data away")
    d.bullet("The rule alone keeps only a fraction of the windows (1 in 4 for the previous-window baseline), and which "
             "fraction depends on where the chain starts. So the chain is started at every possible position: "
             "start offset = k × step (step = D/2), for k = 0 … n−1, with n = ceil(span / step). "
             "Each starting position gives one 'layout'.")
    d.bullet("Inside a layout, windows never overlap. Across layouts, the same window is not reused: together the "
             "layouts contain every window once (diagram, panel B). In the real data 95–98% of windows fall in exactly "
             "one layout; the rest fall in none or in two, because missing windows (masked frames, recording edges) "
             "shift the chain locally.")
    d.image(str(DIAG) + ".png", d.W - 2 * d.M)
    d.table(lay)
    d.new_page()

    d.h2("4. How results from the layouts are combined")
    d.bullet("Every statistic (r, slope, ΔAIC, logistic-model threshold, mean trace per bin, matched-pair difference) "
             "is computed separately in each layout, then averaged over layouts. The min–max over layouts is reported "
             "in the CSVs.")
    d.bullet("Per-cell tests: a value per cell is computed in each layout, averaged over layouts per cell, and then "
             "tested once across cells (Wilcoxon). Each cell contributes one number, so the cell is the unit of "
             "replication.")
    d.bullet("Confidence intervals: bootstrap over cells (or recordings for the r panel). In each resample one layout "
             "is drawn at random, so the CI includes both the variability between cells and the variability "
             "between layouts.")
    d.bullet("Why average and not pick one layout: one layout uses only 1/n of the data, and its result depends on an "
             "arbitrary starting point. Averaging uses all windows while every single analysis is overlap-free. "
             "The uncertainty is never computed as if overlapping windows were independent: it comes from "
             "the cell bootstrap or the per-cell test.")

    d.h2("5. What changed when the correction was applied")
    d.bullet("Correlations and slopes: essentially unchanged (non-overlapping r ≈ all-window r; slope ratio ≈ 1.00). "
             "Overlap inflated the apparent amount of data, not the size of the effect.")
    d.bullet("ΔAIC: much smaller after correction, because the inflated window count is gone; the Hz model still "
             "fits better than the % model at every window length.")
    d.bullet("Confidence intervals: wider, because they now reflect the true number of independent observations.")

    d.h2("6. Where it is used (folders under windows_0.5_2_5)")
    for s in ("fig4c_prevwin_nonoverlap / fig4c_pre2s_nonoverlap — mean trace per FR-change bin.",
              "fig4D_prevwin_nonoverlap / fig4D_pre2s_nonoverlap — |ΔFR| needed for a calcium event.",
              "figS5_prevwin_nonoverlap / figS5_pre2s_nonoverlap — r, ΔAIC and matched-pair panels.",
              "matched_prevwin/C_nonoverlap_all_layouts and matched_pre2s/C_nonoverlap_all_layouts — Part 9 matching "
              "run in each layout (layout_k folders) and combined (combined_over_layouts_summary.csv).",
              "nonoverlap_stats — Part 14: all-window vs non-overlapping slopes and r, per-cell slopes.",
              "Code: nonoverlap_subsample() — identical in the notebook (Part 14) and in all sst_fig*_nonoverlap.py "
              "scripts; this PDF: sst_nonoverlap_explained_pdf.py."):
        d.bullet(s)
    d.close()
print("[SAVED]", PDF)
