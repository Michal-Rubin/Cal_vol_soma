"""Does the CS-rate -> calcium-floor relation QUANTITATIVELY account for the floor change at motor<->rest transitions?
READ-ONLY on the data. Output: <relaxed folder>/claims_figure/transition_prediction/

1. Out-of-sample prediction: floor ~ CS-rate slope is fitted on stable-state windows (4 s windows lying entirely in motor or rest,
   demeaned per recording x state) of the OTHER recordings (leave-one-recording-out and leave-one-animal-out), then used to predict the
   floor change of each held-out transition from its observed CS-rate change. Compared with a state-only model (mean change of the
   training transitions of the same kind) and with 'no change'.
2. Uncertainty: bootstrap over recordings of the fraction of the signed floor change explained, the residual (observed - predicted)
   and the state coefficient (floor ~ CS rate + motor state per recording).
3. Predictions that never use the motor recordings: (a) slope fitted on all NON-motor recordings; (b) linear summation of a population
   single-CS kernel (median amplitude in z and tau of the kernel cells) convolved with the actual CS train.
"""
import os, sys, pickle
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.environ["CS_ISO"] = "relaxed"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyr_cs_calcium_sustain as m
m.N_CTRL_PER_TRANS = 0

ROOT = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_z_relaxed"
OUT = ROOT + "/claims_figure/transition_prediction"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1)
NBOOT = 10000

cells = m.load_all()
m.part1b_kernels(cells)
mot = [c for c in cells if c["is_motor"] and c["motor_bin"] is not None]
# population kernel in z units, from the kernel cells (non-motor or motor, whichever have one)
kc = [c for c in cells if np.isfinite(c.get("A", np.nan)) and np.isfinite(c.get("tau", np.nan))]
A_z, TAU = np.median([c["A"] / c["noise"] for c in kc]), np.median([c["tau"] for c in kc])
print(f"population kernel from {len(kc)} cells: A = {A_z:.2f} z, tau = {TAU:.2f} s")
for c in mot:
    c["A"], c["tau"] = A_z * c["noise"], TAU
trans, _, _ = m.part2(cells)
tt = trans.dropna(subset=["cs_delta", "floor_delta"]).reset_index(drop=True)
tt["animal"] = tt.cid.str.split("__").str[0]
tt["sign"] = np.where(tt.kind == "offset", 1.0, -1.0)
print("transitions:", len(tt), "recordings:", tt.cid.nunique(), "animals:", tt.animal.nunique())

# ---- stable-state windows ----
win = pd.read_csv(ROOT + "/part1_CS_rate_for_sustained_calcium/1C_4s_windows.csv")
rows = []
for c in mot:
    g = win[(win.cid == c["cid"]) & (win.cell_state == "motor")].copy()
    mb = np.nan_to_num(np.asarray(c["motor_bin"], float)); vs = c["vol_sr"]
    g["mf"] = [mb[int(t * vs):int((t + 4) * vs)].mean() for t in g.t0]
    g["st"] = np.where(g.mf >= 0.95, "motor", np.where(g.mf <= 0.05, "rest", "mixed")); g["rec"] = c["cid"]; rows.append(g)
W = pd.concat(rows); W = W[W.st != "mixed"].copy()
mot_ids = {c["cid"] for c in mot}
N = win[~win.cid.isin(mot_ids)].copy(); N["rec"] = N.cid; N["st"] = N.cell_state


def slope_of(D):
    d = D.copy()
    d["f"] = d.floor_z - d.groupby(["rec", "st"]).floor_z.transform("mean"); d["r"] = d.cs_rate - d.groupby(["rec", "st"]).cs_rate.transform("mean")
    return stats.linregress(d.r, d.f).slope


def frac_explained(T, pred):
    return float((T.sign * pred).mean() / (T.sign * T.floor_delta).mean())


# ---------------- 1. out-of-sample prediction ----------------
def cv(groupcol):
    out = []
    for g in sorted(tt[groupcol].unique()):
        te = tt[tt[groupcol] == g].copy(); tr = tt[tt[groupcol] != g]
        trw = W[~W.rec.isin(te.cid.unique())] if groupcol == "cid" else W[~W.rec.str.split("__").str[0].eq(g)]
        s = slope_of(trw)
        te["p_cs"] = s * te.cs_delta
        km = tr.groupby("kind").floor_delta.mean(); te["p_state"] = te.kind.map(km)
        te["p_zero"] = 0.0; te["slope_train"] = s
        out.append(te)
    return pd.concat(out)


def summarize(T, name):
    r = {}
    for k in ("p_zero", "p_state", "p_cs"):
        e = T.floor_delta - T[k]
        r[k] = dict(rmse=np.sqrt((e ** 2).mean()), r2_vs_zero=1 - (e ** 2).sum() / (T.floor_delta ** 2).sum(),
                    r2_vs_kindmean=1 - (e ** 2).sum() / ((T.floor_delta - T.groupby("kind").floor_delta.transform("mean")) ** 2).sum(),
                    frac_signed=frac_explained(T, T[k]) if k != "p_zero" else 0.0)
    # within-kind: does CS change explain the transition-to-transition variation left after the state-only model?
    res = T.floor_delta - T.p_state; x = T.cs_delta - T.groupby("kind").cs_delta.transform("mean")
    rr, pp = stats.pearsonr(x, res); r["within_kind_r"], r["within_kind_p"] = rr, pp
    r["within_kind_slope"] = stats.linregress(x, res).slope
    return r


res_loro, res_loao = cv("cid"), cv("animal")
SUM = {"leave-one-recording-out": summarize(res_loro, "loro"), "leave-one-animal-out": summarize(res_loao, "loao")}
tab = []
for nm, R in SUM.items():
    for k, lab in (("p_zero", "no change"), ("p_state", "state only (mean change of same kind)"), ("p_cs", "CS rate x within-state slope")):
        tab.append(dict(cv=nm, model=lab, **R[k]))
tab = pd.DataFrame(tab); tab.to_csv(OUT + "/1_out_of_sample_prediction.csv", index=False)
print(tab.round(3).to_string(index=False))
for nm, R in SUM.items():
    print(nm, "within-kind (CS change vs residual of state-only model): r = %.2f p = %.3f slope %.2f" % (R["within_kind_r"], R["within_kind_p"], R["within_kind_slope"]))
res_loro.to_csv(OUT + "/1_per_transition_loro.csv", index=False)

# ---------------- 2. bootstrap over recordings ----------------
recs = sorted(tt.cid.unique())
Wg = {r: W[W.rec == r] for r in recs}; Tg = {r: tt[tt.cid == r] for r in recs}


def stat_set(sel):
    Wb = pd.concat([Wg[r].assign(rec=f"{r}#{i}") for i, r in enumerate(sel)]); Tb = pd.concat([Tg[r] for r in sel])
    s = slope_of(Wb); pred = s * Tb.cs_delta
    obs = (Tb.sign * Tb.floor_delta).mean(); prd = (Tb.sign * pred).mean()
    return s, prd / obs, obs, obs - prd


boot = []
for _ in range(NBOOT):
    sel = list(rng.choice(recs, len(recs)))
    try: boot.append(stat_set(sel))
    except Exception: pass
boot = np.array(boot)
s0, f0, o0, d0 = stat_set(recs)
ci = lambda x: np.nanpercentile(x, [2.5, 97.5])
# animal-level resampling is degenerate with 3 animals; report leave-one-animal-out range of the in-sample fraction instead
loao = [stat_set([r for r in recs if r.split("__")[0] != a]) for a in sorted({r.split("__")[0] for r in recs})]
# per recording signed observed vs predicted
rec_tab = []
for r in recs:
    T = Tg[r]; rec_tab.append(dict(rec=r, n_trans=len(T), obs_signed_floor=(T.sign * T.floor_delta).mean(), pred_signed_floor=(T.sign * s0 * T.cs_delta).mean(),
                                   obs_signed_cs=(T.sign * T.cs_delta).mean()))
rec_tab = pd.DataFrame(rec_tab); rec_tab["resid"] = rec_tab.obs_signed_floor - rec_tab.pred_signed_floor
rec_tab.to_csv(OUT + "/2_per_recording_signed_change.csv", index=False)
resid_ci_t = stats.t.interval(0.95, len(rec_tab) - 1, rec_tab.resid.mean(), stats.sem(rec_tab.resid))
# state coefficient with CI
co = []
for r in recs:
    g = Wg[r]
    if g.st.nunique() == 2:
        X = np.c_[np.ones(len(g)), g.cs_rate, (g.st == "motor").astype(float)]; b = np.linalg.lstsq(X, g.floor_z.values, rcond=None)[0]; co.append(b)
co = np.array(co)
sc_ci = stats.t.interval(0.95, len(co) - 1, co[:, 2].mean(), stats.sem(co[:, 2]))
print(f"slope {s0:.2f} z/Hz, 95% CI {ci(boot[:, 0]).round(2)}; fraction explained {f0:.2f}, 95% CI {ci(boot[:, 1]).round(2)}; observed signed floor change {o0:.2f} z; residual {d0:.2f} z, CI {ci(boot[:, 3]).round(2)}")
print("residual per recording mean %.2f, t-CI %s; state coefficient mean %.2f, t-CI %s (n=%d)" % (rec_tab.resid.mean(), np.round(resid_ci_t, 2), co[:, 2].mean(), np.round(sc_ci, 2), len(co)))
print("leave-one-animal-out (slope, fraction, observed, residual):", np.round(loao, 2).tolist())

# ---------------- 3. predictions that never use the motor recordings ----------------
s_non = slope_of(N)
tt["p_nonmotor"] = s_non * tt.cs_delta
f_non = frac_explained(tt, tt.p_nonmotor)
r_non = stats.pearsonr(tt.p_nonmotor, tt.floor_delta)[0]
print(f"(a) slope from {N.rec.nunique()} non-motor recordings: {s_non:.2f} z/Hz -> fraction of signed floor change explained {f_non:.2f}, r with observed transitions {r_non:.2f}")
tb = tt.dropna(subset=["pred_delta", "cal_delta"])
f_ker_cal = float((tb.sign * tb.pred_delta).mean() / (tb.sign * tb.cal_delta).mean())
f_ker_fl = float((tb.sign * tb.pred_delta).mean() / (tb.sign * tb.floor_delta).mean())
r_ker = stats.pearsonr(tb.pred_delta, tb.cal_delta)[0]
print(f"(b) population kernel (A={A_z:.2f} z, tau={TAU:.2f} s) convolved with the CS train: signed change predicted/observed mean calcium {f_ker_cal:.2f}; vs floor {f_ker_fl:.2f}; r with observed mean-calcium change {r_ker:.2f}")
ind = pd.DataFrame([dict(model="slope from non-motor recordings", fraction_floor=f_non, r=r_non, slope_z_per_Hz=s_non),
                    dict(model="population-kernel summation (mean calcium)", fraction_floor=f_ker_cal, r=r_ker, slope_z_per_Hz=np.nan),
                    dict(model="population-kernel summation vs floor", fraction_floor=f_ker_fl, r=np.nan, slope_z_per_Hz=np.nan)])
ind.to_csv(OUT + "/3_independent_predictions.csv", index=False)

# ---------------- figure ----------------
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42})
RED, INK, MUTED = "#d62728", "#222222", "#8c8c8c"
R = res_loro
f, (a, b) = plt.subplots(1, 2, figsize=(100 / 25.4, 48 / 25.4), gridspec_kw=dict(wspace=0.45))
for kd, mk in (("offset", "o"), ("onset", "s")):
    q = R[R.kind == kd]; a.scatter(q.p_cs, q.floor_delta, s=9, marker=mk, color=RED, alpha=0.7, lw=0, label="motor→rest" if kd == "offset" else "rest→motor")
lim = [R[["p_cs", "floor_delta"]].min().min() - 0.3, R[["p_cs", "floor_delta"]].max().max() + 0.3]
a.plot(lim, lim, color=MUTED, lw=0.5, ls=":"); a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel("Predicted floor change (z)\n(CS-rate change × slope from other recordings)"); a.set_ylabel("Observed floor change (z)")
a.set_title("Held-out prediction"); a.legend(frameon=False, loc="upper left", handletextpad=0.2)
a.text(0.97, 0.05, f"R² vs kind-mean model {SUM['leave-one-recording-out']['p_cs']['r2_vs_kindmean']:.2f}", transform=a.transAxes, ha="right")
x = np.arange(len(rec_tab)); w = 0.38
b.bar(x - w / 2, rec_tab.obs_signed_floor, w, color=INK, label="observed"); b.bar(x + w / 2, rec_tab.pred_signed_floor, w, color=RED, label="predicted")
b.set_xticks(x); b.set_xticklabels([r.replace("__", "\n") for r in rec_tab.rec], rotation=90, fontsize=4); b.set_ylabel("Signed floor change (z)"); b.set_title("Per recording"); b.legend(frameon=False)
for ext in ("svg", "png", "pdf"): f.savefig(OUT + f"/transition_prediction.{ext}", dpi=200, bbox_inches="tight")
pickle.dump(dict(SUM=SUM, boot=boot, rec_tab=rec_tab, co=co, loao=loao, ind=ind), open(OUT + "/transition_prediction.pkl", "wb"))
print("saved to", OUT)
