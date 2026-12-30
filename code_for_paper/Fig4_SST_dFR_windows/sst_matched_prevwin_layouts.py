"""Part 9 (matched windows) with the PREVIOUS-WINDOW measure on non-overlapping windows, for every layout.
Same harness as the 2-s version (run_layouts): notebook cell 22 is executed unchanged on each layout's windows.
Layout: a window is kept if its span [start - D, start + D) (previous window + window) does not touch the last kept
span; offsets k * D/2, k = 0..3 (4 layouts at every D). Read-only on data.
Output: BASE/matched_prevwin/C_nonoverlap_all_layouts/layout_k + combined_over_layouts_summary.csv
"""
import ast
import json
import os
from pathlib import Path

os.environ["SST_DURATIONS"] = "0.5,2,5"
os.environ["SST_OUT_SUBDIR"] = "windows_0.5_2_5"
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
nb = json.load(open(HERE / "SST_FR_calcium_per_cell_response.ipynb", encoding="utf-8"))
SKIP = ("plot_", "fit_lines", "save_plot")


def _skip(node):
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if name.startswith(SKIP) or name in ("to_csv", "mkdir"):
                return True
    return False


def defs_only(s):
    keep = [n for n in ast.parse(s).body
            if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))
            or (isinstance(n, (ast.Assign, ast.AugAssign)) and not _skip(n))]
    return ast.unparse(ast.Module(body=keep, type_ignores=[]))


src = lambda i: "".join(nb["cells"][i]["source"])
g = {"__name__": "__main__"}
exec(compile(src(1), "cell1", "exec"), g)
for i in (3, 5, 12, 14, 16, 18):
    exec(compile(defs_only(src(i)), f"cell{i}_defs", "exec"), g)
exec("trace_mean_fr = {folder: float(np.nanmean(data['fr'])) for folder, data in cell_data.items()}\n"
     "events_df['trace_mean_FR_hz'] = events_df['folder'].map(trace_mean_fr)\n"
     "from matplotlib.colors import Normalize\nfrom matplotlib.cm import ScalarMappable\n", g)
cell22 = src(22)
assert '>= 2 * ra["duration_s"]' in cell22   # previous-window version of the cell, unchanged


def nonoverlap_subsample(df, D, ref_len, offset):
    """Identical to Part 14 (notebook)."""
    keep = []
    for _, gg in df.groupby("folder", sort=False):
        gg = gg.sort_values("window_start_time_s")
        t_first = gg["window_start_time_s"].iloc[0]
        last_end = -np.inf
        for idx, t in zip(gg.index, gg["window_start_time_s"].to_numpy()):
            if t < t_first + offset:
                continue
            if t - ref_len >= last_end - 1e-9:
                keep.append(idx)
                last_end = t + D
    return df.loc[keep]


ev = g["events_df"]
ev = ev[ev["auc_diff_per_s"].notna()].copy()
durs = [0.5, 2.0, 5.0]
STEP = 0.5
TILED = os.environ.get("NONOVERLAP_MODE", "strict") == "tiled"   # tiled: only windows must not overlap
SEL = (lambda D: 0.0) if TILED else (lambda D: D)
n_lay = {D: int(np.ceil((D + SEL(D)) / (D * STEP) - 1e-9)) for D in durs}   # strict: 4, tiled: 2 at every D
root = g["OUT_DIR"] / ("matched_prevwin_tiled" if TILED else "matched_prevwin") / "C_nonoverlap_all_layouts"
tables = []
for k in range(max(n_lay.values())):
    data = pd.concat([nonoverlap_subsample(ev[ev["duration_s"] == D], D, SEL(D), k * D * STEP) for D in durs])
    out = root / f"layout_{k}"
    out.mkdir(parents=True, exist_ok=True)
    g["events_df"], g["OUT_DIR"] = data, out
    print(f"\n######## layout {k}: {len(data)} windows ########")
    exec(compile(cell22, f"cell22_layout{k}", "exec"), g)
    tables.append(pd.read_csv(out / "sst_fr_calcium_matched_pairs.csv").assign(layout=k))

pairs = pd.concat(tables, ignore_index=True)
pairs["diff"] = pairs["auc_diff_per_s_high"] - pairs["auc_diff_per_s_low"]
rows = []
for (design, key, D), gg in pairs.groupby(["design", "match_key", "duration_s"]):
    cell = gg.groupby(["layout", "folder_low"])["diff"].mean().groupby("folder_low").mean()
    rows.append({"design": design, "match_key": key, "duration_s": D, "n_layouts": gg["layout"].nunique(),
                 "mean_pairs_per_layout": len(gg) / gg["layout"].nunique(), "n_cells": len(cell),
                 "mean_cell_diff": cell.mean(),
                 "d_cells": cell.mean() / cell.std(ddof=1) if len(cell) > 1 and cell.std(ddof=1) > 0 else np.nan,
                 "wilcoxon_p_cells": wilcoxon(cell).pvalue if len(cell) >= 5 and np.any(cell != 0) else np.nan})
comb = pd.DataFrame(rows)
comb.to_csv(root / "combined_over_layouts_summary.csv", index=False)
pd.set_option("display.width", 250)
print(comb.round(4).to_string(index=False))
print("[SAVED]", root)
