"""Sensitivity to the data period of the companion-study constants. The sky-emissivity law, condensation efficiency and glass
emissivity used throughout are the posterior means fitted on the nights of Year 1. In the split Y1 -> Y2 they therefore come
from the training year; in the split Y2 -> Y1 they come from the test year. The reverse split is repeated here with the
posterior fitted on the nights of Year 2, so that no test-period information enters: Eq. (2) and the closure are refitted
and the test-year damage metrics are compared with the reference run."""
import importlib
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import closure as cl
import m2lib
from common import SPLITS, WORK, inp
from m2lib import metrics, simulate_phys

fit = importlib.import_module("S03_closure_fit")
s5, day, reg = fit.s5, fit.day, fit.reg
LABELS = ["TC-eq", "DH-eq", "ToW"]
name = "rev"
tr, te = SPLITS[name]
PHY = json.load(open(os.path.join(WORK, "stats_physics.json")))
th0 = np.array(list(PHY[name]["theta"].values()))
pr = pd.read_csv(inp("posterior_rev.csv"), index_col=0)["mean"]
pf = pd.read_csv(inp("posterior_fwd.csv"), index_col=0)["mean"]
keys = {"mu_a": "a", "mu_b": "b", "p": "p", "kappa": "kappa", "c_m": "c_m", "f_dew": "f_dew"}
const = {k: {"fwd": float(pf[k]), "rev": float(pr[k])} for k in list(keys) + ["eps_m"]}
for k, v in keys.items():
    m2lib.SKY[v] = float(pr[k])
eps = m2lib.eps_sky(s5["w"].values, s5["N"].values)
f_dew, eps_m = float(pr["f_dew"]), float(pr["eps_m"])

ph0 = pd.read_pickle(os.path.join(WORK, f"phys_{name}.pkl"))
v_e, td_e = ph0["v_e"].values, ph0["Td_e"].values
Tobs = s5["Tm"].values
trn = (s5.index >= tr[0]) & (s5.index < tr[1])
stn = dict(G=s5["poa_st"].values, Ta=s5["Ta_st"].values, v=s5["v_st"].values, Td=np.minimum(s5["Td_st"].values, s5["Ta_st"].values),
           p=s5["p_st"].values)
ftr = {k: np.where(trn, v, np.nan) for k, v in stn.items()}


def resid(x):
    T, _ = simulate_phys(ftr["G"], ftr["Ta"], ftr["v"], ftr["Td"], ftr["p"], eps, np.append(x, eps_m), f_dew, Tobs)
    r = T - Tobs
    return np.where(trn & np.isfinite(r), r, 0.0)[::2]


sol = least_squares(resid, th0[:5], bounds=([2, 0.4, 0, 0, 0.5], [40, 0.95, 40, 25, 1.2]), x_scale=[5, 0.1, 5, 2, 0.1], diff_step=1e-4, max_nfev=120)
th = np.append(sol.x, eps_m)
T_e, tau = simulate_phys(s5["poa"].values, s5["Ta"].values, v_e, td_e, s5["p"].values, eps, th, f_dew, Tobs)
T_cs, _ = simulate_phys(s5["poa_cs"].values, s5["Ta"].values, v_e, td_e, s5["p"].values, eps, th, f_dew, Tobs)
ph = pd.DataFrame({"T_e": T_e, "T_cs": T_cs, "tau": tau, "eta": Tobs - T_e, "v_e": v_e, "Td_e": td_e}, index=s5.index)
Xd, Xn = fit.site_design(ph)
F = pd.Series(T_e).interpolate(limit_direction="both").values
Fcs = pd.Series(T_cs).interpolate(limit_direction="both").values
dres = np.minimum(s5["Td_st"].values, s5["Ta_st"].values) - td_e
P, _ = fit.fit_split(trn, ph["eta"].values, tau, Xd, Xn, day, reg, F, Fcs, dres, hawkes_hess=False, ta=s5["Ta"].values)
m = (s5.index >= te[0]) & (s5.index < te[1])
obs = s5["Tm"].interpolate(limit=6, limit_area="inside").values
gap = ~np.isfinite(obs)
rain = np.zeros(int(m.sum()), bool)
M = lambda T, ta, td: np.array(metrics(np.where(gap, np.nan, T)[m], ta[m], td[m], rain))
o = M(obs, s5["Ta_st"].values, np.minimum(s5["Td_st"].values, s5["Ta_st"].values))
n_ = M(F, s5["Ta"].values, td_e)
Q = cl.prepare(P, F, Fcs, np.nan_to_num(Xd), np.nan_to_num(Xn), day, s5["Ta"].values, td_e)
sims = [M(cl.member_fast(P, Q, tau, reg, 1000 + j), s5["Ta"].values, cl.dew_fast(P, Q, 1000 + j)) for j in range(50)]
med = np.median(np.array(sims), 0)
VA = json.load(open(os.path.join(WORK, "stats_validation.json")))["rev"]
res = {"constants": const, "theta_alt": th.tolist(), "theta_ref": th0.tolist(),
       "alt": {"naive": dict(zip(LABELS, (n_ / o - 1).tolist())), "closure": dict(zip(LABELS, (med / o - 1).tolist()))},
       "ref": {"naive": {l: VA[l]["relerr_naive"] for l in LABELS}, "closure": {l: VA[l]["relerr_closure"] for l in LABELS}}}
json.dump(res, open(os.path.join(WORK, "stats_companion_sens.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
