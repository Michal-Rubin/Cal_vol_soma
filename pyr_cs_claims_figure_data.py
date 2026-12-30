"""Data for the 'claims' figure (relaxed kernel rule, pyr_event_cal3 z). READ-ONLY on the source data.
Saves to <relaxed folder>/claims_figure/claims_data.pkl:
  - example candidates: z-calcium trace, rolling floor, CS / simple-spike times, motor bins
  - transition-aligned traces (CS rate, floor, ...) from Part 2 (one dict per transition) + GRID
"""
import os, sys, pickle
import numpy as np, pandas as pd
os.environ["CS_ISO"] = "relaxed"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyr_cs_calcium_sustain as m

OUT = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_z_relaxed/claims_figure"
os.makedirs(OUT, exist_ok=True)
CANDIDATES = [("rugc41-rw__fov9__cell0", "motor"), ("rugc42-wh__fov16__cell0", "motor"),
              ("rugc42__fov7__cell0", "motor"), ("rugc46-r__fov1__cell0", "awake")]

cells = m.load_all()
print("loaded", len(cells), "recordings; isolation rule:", m.ISO_PRE, m.ISO_POST, m.SS_ISO)
kern, stas = m.part1b_kernels(cells)          # sets c['A'], c['tau'] (needed by part 2)
trans, store, ctrl = m.part2(cells)
print("transitions:", len(trans), " traces stored:", len(store))

ex = {}
for c in cells:
    if (c["cid"], c["brain_state"]) in CANDIDATES:
        sr = c["cal_sr"]
        z = (c["cal"] - c["base"]) / c["noise"]
        floor = (pd.Series(c["cal"]).rolling(int(2 * sr), center=True, min_periods=int(sr)).quantile(m.FLOOR_PCT / 100).to_numpy() - c["base"]) / c["noise"]
        ex[(c["cid"], c["brain_state"])] = dict(cal_z=z, floor_z=floor, cal_sr=sr, cs_t=c["cs_t"], ss_t=c["ss_t"], vol_sr=c["vol_sr"],
                                                  motor_bin=c["motor_bin"], T=c["T"], is_motor=c["is_motor"], noise=c["noise"])
        print("example saved:", c["cid"], c["brain_state"], "T=%.0f s" % c["T"], "CS=%d" % c["cs_t"].size)
with open(os.path.join(OUT, "claims_data.pkl"), "wb") as f:
    pickle.dump(dict(examples=ex, store=store, GRID=m.GRID, BIN=m.BIN, PRE_WIN=m.PRE_WIN, POST_WIN=m.POST_WIN, LATE_WIN=m.LATE_WIN), f)
print("saved", os.path.join(OUT, "claims_data.pkl"))
