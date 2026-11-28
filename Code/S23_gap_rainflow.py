"""Sensitivity of TC-eq to the treatment of long gaps. Reference: one rainflow sequence over the test period, joined across gaps.
Alternative: rainflow counted separately within each continuous segment, each with its own residual half-cycles (weight 0.5).
Applied identically to observations, the naive estimate and 30 closure members. Also records the gap statistics of the text."""
import json
import os

import numpy as np
import pandas as pd

from common import SPLITS, WORK
from m2lib import DAMAGE, rainflow, tc_damage

s5 = pd.read_pickle(os.path.join(WORK, "site5.pkl"))
tc = lambda y: tc_damage(*rainflow(y), DAMAGE["n"], DAMAGE["ea_tc"]) / 200.0


def joined(T):
    return tc(T[np.isfinite(T)])


def segmented(T, finite):
    edges = np.flatnonzero(np.diff(np.r_[0, finite.astype(int), 0]))
    return sum(tc(T[a:b]) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 4), int(len(edges) // 2)


out = {}
g = s5["Tm"].isna().astype(int)
run = (g.diff() != 0).cumsum()
ln = g.groupby(run).agg(["sum", "first"])
ln = ln[ln["first"] == 1]["sum"]
fill = s5["Tm"].interpolate(limit=6, limit_area="inside")
out["gaps"] = {"missing": int(g.sum()), "gaps": int(len(ln)), "short_gaps": int((ln <= 6).sum()), "short_records": int(ln[ln <= 6].sum()),
               "long_gaps": int((ln > 6).sum()), "long_records": int(ln[ln > 6].sum()), "longest_h": float(ln.max() / 12),
               "left_missing_after_fill": int(fill.isna().sum()), "sat_share": float((s5["RH_st"] >= 99.95).mean())}
for name in SPLITS:
    v = np.load(os.path.join(WORK, f"valid_series_{name}.npz"))
    obs, F, sims = v["obs"].astype(float), v["F"].astype(float), v["sims"].astype(float)
    fin = np.isfinite(obs)
    o_j, (o_s, nseg) = joined(obs), segmented(obs, fin)
    n_j, (n_s, _) = joined(np.where(fin, F, np.nan)), segmented(np.where(fin, F, 0.0), fin)
    cj = np.median([joined(np.where(fin, S, np.nan)) for S in sims])
    cs = np.median([segmented(np.where(fin, S, 0.0), fin)[0] for S in sims])
    out[name] = {"segments": nseg, "obs_change": o_s / o_j - 1, "joined": {"naive": n_j / o_j - 1, "closure": cj / o_j - 1},
                 "segmented": {"naive": n_s / o_s - 1, "closure": cs / o_s - 1}}
    print(name, out[name], flush=True)
json.dump(out, open(os.path.join(WORK, "stats_gaps.json"), "w"), indent=1)
print(out["gaps"])
