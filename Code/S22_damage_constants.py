"""Supplementary checks for the revision:
(1) sensitivity of TC-eq, and of the model-equivalent years per TC200 sequence, to the Coffin-Manson exponent n and the
    activation energy Ea,TC over the Table 2 ranges (observed test-year series at the site, scaled to the national median);
(2) physical consistency of simulated series: 5-min rates of change, temperatures below air temperature by day, and
    cycle counts, against the observations (test year, Year 1 -> Year 2)."""
import json
import os

import numpy as np
import pandas as pd

from common import SPLITS, WORK
from m2lib import RANGES, rainflow, tc_damage

v = np.load(os.path.join(WORK, "valid_series_fwd.npz"))
NA = json.load(open(os.path.join(WORK, "stats_national.json")))
s5 = pd.read_pickle(os.path.join(WORK, "site5.pkl"))
te = SPLITS["fwd"][1]
m = (s5.index >= te[0]) & (s5.index < te[1])
ta, day = s5["Ta_st"].values[m], s5["day"].values[m]
ta_e = s5["Ta"].values[m]               # ERA5 air temperature, the only one the simulation knows
obs, sims = v["obs"], v["sims"].astype(float)
days = len(obs) / 288

# (1) damage-constant sensitivity
r, mx, c = rainflow(obs[np.isfinite(obs)])
nom = tc_damage(r, mx, c, 2.2, 0.12)
grid = {}
for n_ in (RANGES["n"][0], 2.2, RANGES["n"][1]):
    for ea in (RANGES["ea_tc"][0], 0.12, RANGES["ea_tc"][1]):
        grid[f"n={n_:.1f},Ea={ea:.2f}"] = float(tc_damage(r, mx, c, n_, ea) / nom)
ratios = np.array(list(grid.values()))
tc_nat = NA["median_p10_p50_p90"]["TC-eq"][1]
sens = {"ratio_to_nominal": grid, "ratio_min": float(ratios.min()), "ratio_max": float(ratios.max()),
        "years_per_TC200_nominal": 1 / tc_nat, "years_per_TC200_min": float(1 / (tc_nat * ratios.max())),
        "years_per_TC200_max": float(1 / (tc_nat * ratios.min())),
        "n_only": [float(tc_damage(r, mx, c, x, 0.12) / nom) for x in RANGES["n"]],
        "ea_only": [float(tc_damage(r, mx, c, 2.2, x) / nom) for x in RANGES["ea_tc"]]}

# (2) physical consistency
def rates(T):
    d = np.abs(np.diff(T))
    return d[np.isfinite(d)]

ro = rates(obs)
rs = np.concatenate([rates(s) for s in sims])
below = lambda T, a=ta: float(np.mean((T < a - 1.0)[day & np.isfinite(T)]))
phys = {"dT5_p99_obs": float(np.quantile(ro, 0.99)), "dT5_p99_sim": float(np.quantile(rs, 0.99)),
        "dT5_p999_obs": float(np.quantile(ro, 0.999)), "dT5_p999_sim": float(np.quantile(rs, 0.999)),
        "dT5_max_obs": float(ro.max()), "dT5_max_sim_median": float(np.median([rates(s).max() for s in sims])),
        "Tmax_obs": float(np.nanmax(obs)), "Tmax_sim_median": float(np.median([np.nanmax(s) for s in sims])),
        "Tmin_obs": float(np.nanmin(obs)), "Tmin_sim_median": float(np.median([np.nanmin(s) for s in sims])),
        "share_day_below_air_minus1K_obs": below(obs),
        "share_day_below_air_minus1K_sim": float(np.median([below(s) for s in sims])),
        "share_day_below_era5air_minus1K_obs": below(obs, ta_e),
        "share_day_below_era5air_minus1K_sim": float(np.median([below(s, ta_e) for s in sims])),
        "test_days": days}
# (3) Sobol: stability of the factor ranking across base-sample sizes, and the bootstrap confidence of the indices
SB = json.load(open(os.path.join(WORK, "stats_sobol.json")))
G = ["parameters", "stochastic", "damage model"]
sob = {}
for m_ in ("TC", "DH"):
    order = lambda dct: tuple(sorted(G, key=lambda g: -dct[g]))
    same_full = [order(c[m_]["ST"]) == order(c[m_]["ST_N256"]) == order(c[m_]["ST_N512"]) for c in SB["cells"]]
    same_top = [order(c[m_]["ST"])[0] == order(c[m_]["ST_N256"])[0] == order(c[m_]["ST_N512"])[0] for c in SB["cells"]]
    sep = [c[m_]["ST"]["damage model"] - c[m_]["ST_conf"]["damage model"] >
           max(c[m_]["ST"]["parameters"] + c[m_]["ST_conf"]["parameters"], c[m_]["ST"]["stochastic"] + c[m_]["ST_conf"]["stochastic"])
           for c in SB["cells"]]
    sob[m_] = {"share_same_order": float(np.mean(same_full)), "share_same_top": float(np.mean(same_top)),
               "share_top_separated_by_ci": float(np.mean(sep)),
               "ST_ci95_halfwidth_median": {g: float(np.median([c[m_]["ST_conf"][g] for c in SB["cells"]])) for g in G}}
out = {"damage_sensitivity": sens, "physical": phys, "sobol_stability": sob}
json.dump(out, open(os.path.join(WORK, "stats_checks2.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
