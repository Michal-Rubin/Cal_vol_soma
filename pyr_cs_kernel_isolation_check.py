"""Part 1B sensitivity: stricter isolation of the single-CS kernel (also excluding simple spikes). Read-only; writes one CSV."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyr_cs_calcium_sustain as m

cells = m.load_all()
VARIANTS = [  # name, CS pre, CS post, SS window (pre, post) or None
    ("old: no CS in [-2,+3]", 2.0, 3.0, None),
    ("CS only [-1,+2]", 1.0, 2.0, None),
    ("A strict: no spike in [-1,+2]", 1.0, 2.0, (1.0, 2.0)),
    ("B relaxed: no spike in [-0.5,+1]", 0.5, 1.0, (0.5, 1.0)),
    ("C: no spike in [-0.5,+2]", 0.5, 2.0, (0.5, 2.0)),
]
rows = []
for name, a, b, ss in VARIANTS:
    m.ISO_PRE, m.ISO_POST, m.SS_ISO = a, b, ss
    kern, _ = m.part1b_kernels(cells)
    ok = kern[np.isfinite(kern.A) & (kern.A > 0)]
    rows.append(dict(variant=name, cells_with_kernel=len(ok), cells_ge1_iso=int((kern.n_iso >= 1).sum()),
                     total_iso_CS_used=int(kern.n_iso[kern.n_iso >= 3].sum()),
                     A_median=ok.A.median(), tau_median=ok.tau.median(),
                     rate_2sd_median=ok.rate_req_2sd_hz.median(), rate_halfA_median=ok.rate_req_halfA_hz.median()))
    print(rows[-1], flush=True)
out = os.path.join(m.OUT_DIR, "part1_CS_rate_for_sustained_calcium", "1B_isolation_sensitivity.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False)); print(out)
