"""Permutation test for the motor<->rest transition effects (replaces the random-time control). READ-ONLY on the data.

Null hypothesis: CS rate and calcium floor are unrelated to the timing of the motor/rest boundaries.
Method: for each motor recording the motor/rest label vector is shifted circularly in time (>= 10 s, steps of 0.5 s) relative
to the neural data; this keeps the slow fluctuations and the bout structure of both signals but breaks their alignment.
For every shift the transitions are re-detected and the post-minus-pre changes (CS rate, floor, simple-spike rate) are re-computed with
exactly the same routine as the real analysis (pyr_cs_calcium_sustain.part2). The group statistics are re-computed for 20000 random
combinations of one shift per cell (cells are shifted independently).

Statistics (cell = unit: transitions are averaged within a cell, then across cells):
  signed change  = mean over transitions of (+1 for motor->rest, -1 for rest->motor) x (post - pre)   [CS rate, floor, simple spikes]
  per-kind change = mean (post - pre) separately for motor->rest and rest->motor
  coupling       = Pearson r and OLS slope of change in floor vs change in CS rate over all transitions pooled
Two-sided p = (1 + #{|null| >= |observed|}) / (N + 1).
"""
import os, sys, pickle
import numpy as np, pandas as pd
os.environ["CS_ISO"] = "relaxed"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyr_cs_calcium_sustain as m
m.N_CTRL_PER_TRANS = 0           # no random-time control inside part2 (not needed here)

OUT = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_z_relaxed/claims_figure"
MIN_SHIFT_S, STEP_S, NPERM = float(os.environ.get("CS_MIN_SHIFT", "10")), 0.5, 20000
SUFFIX = "" if MIN_SHIFT_S == 10.0 else "_minshift" + f"{MIN_SHIFT_S:g}"
rng = np.random.default_rng(0)

cells = [c for c in m.load_all() if c["is_motor"] and c["motor_bin"] is not None]
print("motor recordings:", len(cells))


def chunks_from(mb, vsr):
    ch = np.flatnonzero(np.diff(mb) != 0) + 1
    bounds, start = [], 0
    for ci in ch:
        bounds.append((start, int(ci) - 1)); start = int(ci)
    bounds.append((start, len(mb) - 1))
    bounds = m.merge_short(bounds, int(round(vsr)))
    return [{"brain_state": "motor" if np.mean(mb[a:b + 1]) >= 0.5 else "rest", "v0": a, "v1": b} for a, b in bounds if b >= a]


def transitions(c, k):
    """transitions of cell c when the motor labels are rolled by k samples; array (n, 4): sign, d_cs, d_floor, d_ss"""
    mb = np.roll(c["motor_bin"], k) if k else c["motor_bin"]
    c2 = dict(c); c2["chunks"] = chunks_from(mb, c["vol_sr"]); c2["motor_bin"] = mb
    tr = m.part2([c2])[0]
    if len(tr) == 0:
        return np.zeros((0, 4))
    if k:                                                    # drop a spurious boundary created at the wrap-around point
        tr = tr[np.abs(tr["t0"] - k / c["vol_sr"]) > 1.0]
    tr = tr.dropna(subset=["cs_delta", "floor_delta", "ss_delta"])      # transitions whose pre/post window falls outside the recording are invalid
    if len(tr) == 0:
        return np.zeros((0, 4))
    sign = np.where(tr["kind"] == "offset", 1.0, -1.0)
    return np.c_[sign, tr["cs_delta"], tr["floor_delta"], tr["ss_delta"]]


obs, nulls = {}, {}
for c in cells:
    N, vsr = len(c["motor_bin"]), c["vol_sr"]
    obs[c["cid"]] = transitions(c, 0)
    ks = list(range(int(MIN_SHIFT_S * vsr), N - int(MIN_SHIFT_S * vsr), int(round(STEP_S * vsr))))
    nulls[c["cid"]] = [transitions(c, k) for k in ks]
    print(c["cid"], "observed transitions:", len(obs[c["cid"]]), " shifts:", len(ks), flush=True)


def stats_from(arrs):
    """arrs: list (one per cell) of (n,4) arrays -> dict of group statistics"""
    out = {}
    cell = [a for a in arrs if len(a)]
    for j, name in ((1, "cs"), (2, "floor"), (3, "ss")):
        out["signed_" + name] = np.mean([np.mean(a[:, 0] * a[:, j]) for a in cell]) if cell else np.nan
        for sg, kn in ((1, "offset"), (-1, "onset")):
            v = [np.mean(a[a[:, 0] == sg, j]) for a in cell if np.any(a[:, 0] == sg)]
            out[f"{kn}_{name}"] = np.mean(v) if v else np.nan
    allr = np.vstack(cell) if cell else np.zeros((0, 4))
    if len(allr) > 3 and np.std(allr[:, 1]) > 0 and np.std(allr[:, 2]) > 0:
        out["r"] = np.corrcoef(allr[:, 1], allr[:, 2])[0, 1]
        out["slope"] = np.polyfit(allr[:, 1], allr[:, 2], 1)[0]
    else:
        out["r"] = out["slope"] = np.nan
    out["n_transitions"] = len(allr)
    return out


O = stats_from([obs[c["cid"]] for c in cells])
ids = [c["cid"] for c in cells]
group = {i: i.split("__")[0] for i in ids}                      # animal / session = the part of the cell id before "__"
groups = sorted(set(group.values()))
glen = {g: min(len(nulls[i]) for i in ids if group[i] == g) for g in groups}
alen = min(len(nulls[i]) for i in ids)
print("groups:", {g: [i for i in ids if group[i] == g] for g in groups})
schemes = {"independent_cells": [], "by_animal": [], "common_shift": []}
for _ in range(NPERM):                                           # A: every cell shifted independently
    schemes["independent_cells"].append(stats_from([nulls[i][rng.integers(len(nulls[i]))] for i in ids]))
for _ in range(NPERM):                                           # B: one shift per animal, shared by its cells (cells of an animal share behaviour and slow drive)
    j = {g: int(rng.integers(glen[g])) for g in groups}
    schemes["by_animal"].append(stats_from([nulls[i][j[group[i]]] for i in ids]))
for j in range(alen):                                            # C: one common shift for all cells (exhaustive)
    schemes["common_shift"].append(stats_from([nulls[i][j] for i in ids]))
rows, nullframes = [], {}
for sch, lst in schemes.items():
    Nl = pd.DataFrame(lst); nullframes[sch] = Nl
    for k, v in O.items():
        if k == "n_transitions": continue
        x = Nl[k].dropna().values
        rows.append(dict(scheme=sch, statistic=k, observed=v, null_mean=x.mean(), null_sd=x.std(), null_lo95=np.percentile(x, 2.5), null_hi95=np.percentile(x, 97.5),
                         p_two_sided=(1 + np.sum(np.abs(x) >= abs(v))) / (len(x) + 1), n_perm=len(x)))
S = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(S[S.statistic.isin(["signed_cs", "signed_floor", "offset_floor", "onset_floor", "signed_ss", "r", "slope"])].round(4).to_string(index=False))
print("observed transitions:", O["n_transitions"])
S.to_csv(os.path.join(OUT, "transition_permutation_summary" + SUFFIX + ".csv"), index=False)
with open(os.path.join(OUT, "transition_permutation" + SUFFIX + ".pkl"), "wb") as f:
    pickle.dump(dict(observed=O, nulls=nullframes, summary=S, obs_trans=obs, groups=group), f)
print("saved to", OUT)
