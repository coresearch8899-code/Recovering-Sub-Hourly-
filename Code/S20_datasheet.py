"""Plausibility check of the calibrated Eq. (2) against the module datasheet (Canadian Solar CS7L-MS, HiKu7 mono PERC,
glass/EVA/back-sheet): steady state at NMOT conditions, areal heat capacity from the mass breakdown, and the absorptance
implied by the STC efficiency and the Pmax temperature coefficient."""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from common import WORK
from m2lib import _tend, eps_sky

PF = json.load(open(os.path.join(WORK, "stats_physics.json")))
DS = {"model": "CS7L-MS (HiKu7)", "cells": "120 half-cut mono-Si PERC", "glass_mm": 3.2, "mass_kg": 31.4,
      "dims_m": [2.172, 1.303, 0.035], "eff_stc": [0.203, 0.214], "gamma_pmax": -0.0034, "nmot": [41.0, 3.0],
      "t_max_rated": 85.0}
area = DS["dims_m"][0] * DS["dims_m"][1]

# areal heat capacity from a layer-by-layer mass budget (kg m-2, J kg-1 K-1); the frame and junction box take the remainder
layers = {"glass": (DS["glass_mm"] * 1e-3 * 2500, 840), "EVA": (2 * 0.45e-3 * 960, 2090), "Si": (0.17e-3 * 2330 * 0.93, 700),
          "back-sheet": (0.35, 1200)}
m_lam = sum(m for m, _ in layers.values())
m_frame = DS["mass_kg"] / area - m_lam
c_lam = sum(m * c for m, c in layers.values()) / 1e3
c_tot = c_lam + m_frame * 900 / 1e3

# absorptance net of electricity: front absorptance ~0.93 for glass/EVA/PERC, efficiency derated to operating temperature
def alpha_net(T, eff):
    return 0.93 * (1 - eff * (1 + DS["gamma_pmax"] * (T - 25)))

out = {"datasheet": DS, "area_m2": area, "areal_mass": DS["mass_kg"] / area, "C_laminate": c_lam, "C_module": c_tot, "nmot": {}}
for split in ("fwd", "rev"):
    th = PF[split]["theta"]
    p = np.array([th[k] for k in ("C", "alpha_m", "a_h", "b_h", "n_h", "eps_m")])
    res = {}
    for lab, eps in (("clear", float(eps_sky(np.array([2.0]), np.array([0.0]))[0])), ("eps_0.80", 0.80), ("eps_0.90", 0.90)):
        f = lambda T: _tend(T, 800.0, 20.0, 1.0, -20.0, 1013.0, eps, *p, 0.0)[0]
        res[lab] = {"eps_sky": eps, "T": brentq(f, 0, 120)}
    out["nmot"][split] = res
    out[split] = {"C_ratio": th["C"] / c_tot, "tau_datasheet_C_min": PF[split]["tau_r_day_median_min"] * c_tot / th["C"],
                  "alpha_fit": th["alpha_m"]}
out["alpha_net_range"] = [alpha_net(60, DS["eff_stc"][1]), alpha_net(40, DS["eff_stc"][0])]
s5 = pd.read_pickle(os.path.join(WORK, "site5.pkl"))
tm = s5["Tm"].dropna()
out["Tm_obs"] = {"max": float(tm.max()), "p999": float(tm.quantile(0.999)), "min": float(tm.min()), "share_above_70": float((tm > 70).mean())}
json.dump(out, open(os.path.join(WORK, "stats_datasheet.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
