"""Builds code_for_paper/ : copies only (originals untouched)."""
import json, re, shutil, ast
from pathlib import Path
SRC = Path(__file__).parent
DST = SRC / "code_for_paper"
MOD = DST / "shared_modules"

# figure -> (scripts to copy, {notebook: cell indices (code cells)})
MAP = {
 "Fig1_Fig3_example_traces": ([], {"forFigure": [0,1,2,3,4,6,7,8,9]}),
 "Fig2_pyr_events": (["pyr_review_fig2_capture.py","pyr_review_fig2_stats.py"], {}),
 "Fig4_SST_dFR_windows": (["sst_fig4c_pre2s_nonoverlap.py","sst_fig4D_pre2s_nonoverlap.py","sst_matched_prevwin_layouts.py"],
                          {"SST_FR_calcium_per_cell_response": [15,16]}),
 "Fig5_lag_corr_pyr": (["run_model_compare_no_lag_v9.py","pyr_v9_vs_legacy_fr_check.py"], {}),
 "Fig6_features_and_CS_removal": (["sst_pyr_property_interactions.py","compare_cell_clustered_inference.py",
        "pyr_removed_slope_interactions.py","sst_fig6D_plateau_fit.py","pyr_review_fig6_random_removal.py",
        "pyr_review_fig6_fast_null.py","pyr_review_fig6_summary.py"],
        {"SST_Pyr_direct_comparison": list(range(0,14)), "Pyr_suite2p_2": [0,20,21,23,24]}),
 "FigS1_brain_states": (["pyr_review_S1BC_state_stats.py"], {"pyr_brainS_charectrizaion": list(range(0,13))}),
 "FigS2_SST_abs_vs_rel_dFR": (["sst_figS5_final_prevwin.py","sst_figS5_final_scatter.py","sst_r_hz_bootstrap_ci.py",
        "sst_r_hz_shift_null.py","sst_review_S2D_mouse_stats.py"], {}),
 "FigS3_pyr_event_rates": (["pyr_figS2_event_rate_panels.py","pyr_figS2_fr_sd_vs_mean.py"], {}),
 "FigS4_SST_corr_controls": (["sst_review_S4_mouse_stats.py","sst_review_S4GH_dropone.py","sst_review_S4D_fourstate.py",
        "sst_length_control.py"], {}),
 "FigS5_CS_rate_and_calcium": (["pyr_cs_calcium_sustain.py","pyr_cs_sustain_regime.py","pyr_cs_sustain_regime_sigma.py",
        "pyr_cs_leadlag.py","pyr_cs_transition_permutation.py","pyr_cs_claims_figure_data.py",
        "pyr_review_S5D_same44.py","pyr_review_S5_lag_sensitivity.py","pyr_review_S5_lag167_panels.py",
        "pyr_review_S5_lag167_panels.py"], {"CS_claims_figure_v3": list(range(0,6))}),
 "Methods_spike_detection": (["qixin_spike_detection_9.py","calcium_transient_gui.py"],
        {"complex_spike_detection_9": [0,1,3,4,5,6]}),
}
SHARED = ["pyr_event_cal3_pipeline.py","pyr_suite2p_based.py","Calciumdetection.py","spike_index_utils.py","AnalasysFunction.py"]

def nb_to_py(nb, idx, title):
    cells = [c for c in json.load(open(SRC/f"{nb}.ipynb",encoding="utf-8"))["cells"] if c["cell_type"]=="code"]
    out = [f"# Cleaned export of {nb}.ipynb (code cells {idx}; outputs stripped). Original notebook unchanged.\n# {title}\n"]
    for i in idx:
        src="".join(cells[i]["source"])
        src="\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%","!")))
        out.append(f"\n# %% ---- {nb} cell {i} ----\n{src}\n")
    return "".join(out)

def nb_to_ipynb(nb, idx):
    d=json.load(open(SRC/f"{nb}.ipynb",encoding="utf-8"))
    code=[c for c in d["cells"] if c["cell_type"]=="code"]
    new=[]
    for i in idx:
        c=code[i]; c["outputs"]=[]; c["execution_count"]=None; new.append(c)
    d["cells"]=new
    return d

def local_imports(p, local):
    try: tree=ast.parse(p.read_text(encoding="utf-8",errors="ignore"))
    except SyntaxError: return set()
    names=set()
    for n in ast.walk(tree):
        if isinstance(n,ast.Import): names|={a.name.split(".")[0] for a in n.names}
        elif isinstance(n,ast.ImportFrom) and n.module: names.add(n.module.split(".")[0])
    return {x for x in names if x in local}

if DST.exists(): shutil.rmtree(DST)
MOD.mkdir(parents=True)
local={p.stem for p in SRC.glob("*.py")}
placed={}   # module stem -> where
manifest=[]
for fig,(scripts,nbs) in MAP.items():
    d=DST/fig; d.mkdir()
    for s in dict.fromkeys(scripts):
        if (SRC/s).exists(): shutil.copy2(SRC/s,d/s); placed[Path(s).stem]=fig; manifest.append((fig,s,"script"))
        else: manifest.append((fig,s,"MISSING"))
    for nb,idx in nbs.items():
        (d/f"{nb}_cleaned.py").write_text(nb_to_py(nb,idx,fig),encoding="utf-8")
        json.dump(nb_to_ipynb(nb,idx),open(d/f"{nb}_cleaned.ipynb","w",encoding="utf-8"),indent=1)
        manifest.append((fig,f"{nb}.ipynb cells {idx}","notebook"))
# transitive local imports -> shared_modules
queue=[DST/f/s for f in MAP for s in DST.joinpath(f).glob("*.py")]
for s in SHARED:
    if (SRC/s).exists(): queue.append(SRC/s)
seen=set()
while queue:
    p=queue.pop()
    for m in local_imports(p,local):
        if m in seen or m in placed: continue
        seen.add(m); shutil.copy2(SRC/f"{m}.py",MOD/f"{m}.py"); queue.append(SRC/f"{m}.py")
for s in SHARED:
    if (SRC/s).exists() and not (MOD/s).exists(): shutil.copy2(SRC/s,MOD/s)
lines=["# code_for_paper","","Copies only; originals in the parent folder are unchanged.",
"Run scripts with `shared_modules/` and the figure's own folder on PYTHONPATH.","",
"Data are read from Z:\\Adam-Lab-Shared\\Data\\Michal_Rubin\\... (read-only). Pyramidal DB: Dendrites\\PyrAll.csv.",
"Fig S5 scripts: set `CS_ISO=relaxed` before running.","","| Figure folder | Source | Type |","|---|---|---|"]
lines+= [f"| {a} | {b} | {c} |" for a,b,c in manifest]
lines+=["","shared_modules/ holds local modules imported by the above:",", ".join(sorted(p.name for p in MOD.glob('*.py')))]
(DST/"README.md").write_text("\n".join(lines),encoding="utf-8")
print(len(manifest),"items;",len(list(MOD.glob('*.py'))),"shared modules")
print([m for m in manifest if m[2]=="MISSING"])
