# NEW_CELL: SST_CLUSTER_PROPERTY_SUMMARY
# Cluster-level property summary (box + overlaid scatter for each cell)
# Uses lag-fixed correlation metrics from sst_corr_summary_df.

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Requires prior execution of NEW_CELL: SST_CORR_ANLSYS_FIVE_PANEL_SUMMARY
# so that sst_corr_summary_df exists.
if 'sst_corr_summary_df' not in globals() or not isinstance(sst_corr_summary_df, pd.DataFrame):
    raise RuntimeError('Run NEW_CELL: SST_CORR_ANLSYS_FIVE_PANEL_SUMMARY first (sst_corr_summary_df is missing).')

# --- cluster mapping from main SST calcium-clustering output ---
CLUSTER_CSV_PATH = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\clustering\final\sst_calcium_trace_clusters_clean.csv"
CLUSTER_COL = 'hier_cluster'

if not os.path.isfile(CLUSTER_CSV_PATH):
    raise RuntimeError(f"Cluster CSV not found: {CLUSTER_CSV_PATH}")

clu = pd.read_csv(CLUSTER_CSV_PATH)
path_col = next((c for c in ['folder', 'Link', 'cell_path', 'trace_path'] if c in clu.columns), None)
if path_col is None:
    raise RuntimeError("Cluster CSV has no path column (expected folder/Link/cell_path/trace_path).")
if CLUSTER_COL not in clu.columns:
    raise RuntimeError(f"Cluster CSV missing '{CLUSTER_COL}' column: {CLUSTER_CSV_PATH}")

def _norm_cell_path(path_like):
    path = str(path_like).strip()
    if os.path.basename(path).lower().endswith(('.csv', '.pkl', '.tif', '.html', '.svg', '.png', '.pdf')):
        path = os.path.dirname(path)
    return os.path.normcase(os.path.normpath(path))

md2 = clu[[path_col, CLUSTER_COL]].copy()
md2 = md2.rename(columns={path_col: 'folder', CLUSTER_COL: 'cluster'})
md2['folder_key'] = md2['folder'].map(_norm_cell_path)
md2['cluster'] = pd.to_numeric(md2['cluster'], errors='coerce')
md2 = md2[np.isfinite(md2['cluster'])].copy()
md2['cluster'] = md2['cluster'].astype(int).astype(str)
md2 = md2.drop_duplicates(subset=['folder_key'], keep='first')

# merge with existing correlation summary
cdf = sst_corr_summary_df.copy()
cdf['folder'] = cdf['folder'].astype(str).str.strip()
cdf['folder_key'] = cdf['folder'].map(_norm_cell_path)
cdf = cdf.merge(md2[['folder_key', 'cluster']], on='folder_key', how='left')
cdf['cluster'] = cdf['cluster'].astype(str).str.strip().replace({'': 'unknown', 'nan': 'unknown', 'None': 'unknown'})

# metrics for requested panels
METRICS = [
    ('basic_corr_r_lagfixed', 'Basic correlation (lag-fixed)'),
    ('optimal_corr_r_lagfixed', 'Optimal correlation (lag-fixed)'),
    ('basic_mean_fr_hz', 'Mean FR (Hz)'),
    ('basic_std_fr_hz', 'FR STD (Hz)'),
]

# cluster order: known labels first (if numeric-like then numeric order), else alphabetical
clusters = sorted([x for x in cdf['cluster'].dropna().unique().tolist()])

def _cluster_sort_key(x):
    s = str(x)
    try:
        return (0, float(s))
    except Exception:
        return (1, s.lower())
clusters = sorted(clusters, key=_cluster_sort_key)

fig = make_subplots(
    rows=2,
    cols=2,
    horizontal_spacing=0.10,
    vertical_spacing=0.16,
    subplot_titles=[m[1] for m in METRICS],
)

rng = np.random.default_rng(0)

for panel_idx, (col, title_txt) in enumerate(METRICS, start=1):
    r = 1 if panel_idx <= 2 else 2
    c = 1 if panel_idx % 2 == 1 else 2

    for cl in clusters:
        sub = cdf[cdf['cluster'].astype(str) == str(cl)].copy()
        vals = pd.to_numeric(sub[col], errors='coerce').to_numpy(float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue

        fig.add_trace(
            go.Box(
                x=[str(cl)] * int(vals.size),
                y=vals,
                name=str(cl),
                boxpoints='all',
                jitter=0.42,
                pointpos=0,
                marker=dict(size=6, opacity=0.78, line=dict(color='rgba(0,0,0,0.45)', width=0.6)),
                line=dict(width=1.6),
                showlegend=False,
                boxmean=True,
            ),
            row=r,
            col=c,
        )

    fig.update_xaxes(title_text='cluster', row=r, col=c)
    fig.update_yaxes(title_text=title_txt, row=r, col=c)

fig.update_layout(
    template='plotly_white',
    width=1400,
    height=980,
    title=f'SST cluster property summary | cluster_col={CLUSTER_COL} | n_cells={len(cdf)}',
)
fig.update_xaxes(showgrid=True, gridcolor='rgba(0,0,0,0.16)', zeroline=False)
fig.update_yaxes(showgrid=True, gridcolor='rgba(0,0,0,0.16)', zeroline=False)
fig.show()

# Save
OUT_DIR_CLUSTER = OUT_DIR if ('OUT_DIR' in globals() and OUT_DIR is not None) else r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\BasicCorr"
os.makedirs(OUT_DIR_CLUSTER, exist_ok=True)
OUT_STEM_CLUSTER = f'sst_cluster_property_summary_sigma{SIGMA_BASIC_TARGET:.2f}' if 'SIGMA_BASIC_TARGET' in globals() else 'sst_cluster_property_summary'

p_html = os.path.join(OUT_DIR_CLUSTER, OUT_STEM_CLUSTER + '.html')
p_svg = os.path.join(OUT_DIR_CLUSTER, OUT_STEM_CLUSTER + '.svg')
p_csv = os.path.join(OUT_DIR_CLUSTER, OUT_STEM_CLUSTER + '_table.csv')

fig.write_html(p_html, include_plotlyjs='cdn')
try:
    fig.write_image(p_svg)
except Exception as e:
    print('SVG save skipped:', e)

cols_keep = ['folder', 'cluster', 'population', 'basic_corr_r_lagfixed', 'optimal_corr_r_lagfixed', 'basic_mean_fr_hz', 'basic_std_fr_hz']
for cc in cols_keep:
    if cc not in cdf.columns:
        cdf[cc] = np.nan
cdf[cols_keep].to_csv(p_csv, index=False)

print('Saved:')
print(' ', p_html)
print(' ', p_svg)
print(' ', p_csv)
