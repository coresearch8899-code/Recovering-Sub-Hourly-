"""Resolved physics (Section 2.3): calibrate Eq. (2) on the training year with the station's own 5-min
forcing, then drive it with ERA5 forcing to obtain F_phys and the closure target eta (Eq. 3).
Run for both splits."""
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from common import SPLITS, WORK, inp
from m2lib import SKY, map_dew, map_wind, simulate_phys

s5 = pd.read_pickle(os.path.join(WORK, "site5.pkl"))
QM = pickle.load(open(os.path.join(WORK, "qmaps.pkl"), "rb"))["maps"]
NAMES = ["C", "alpha_m", "a_h", "b_h", "n_h", "eps_m"]
LO = np.array([2.0, 0.40, 0.0, 0.0, 0.5, 0.78])
HI = np.array([40.0, 0.95, 40.0, 25.0, 1.2, 0.92])
X0 = np.array([11.0, 0.75, 10.0, 5.0, 0.8, 0.85])
_m1 = pd.read_csv(inp("posterior_fwd.csv"), index_col=0)
EPS_M_PRIOR = (float(_m1.loc["eps_m", "mean"]), float(_m1.loc["eps_m", "sd"]))
SIG_R = 1.2          # K, residual scale of the station-forced fit, so that the prior term is weighted as a MAP
Tobs = s5["Tm"].values
day = s5["day"].values
station = dict(G=s5["poa_st"].values, Ta=s5["Ta_st"].values, v=s5["v_st"].values,
               Td=np.minimum(s5["Td_st"].values, s5["Ta_st"].values), p=s5["p_st"].values)
eps = s5["eps"].values


def run(th, f):
    return simulate_phys(f["G"], f["Ta"], f["v"], f["Td"], f["p"], eps, th, SKY["f_dew"], Tobs)


def err(a, b, m):
    d = a[m] - b[m]
    d = d[np.isfinite(d)]
    return {"MBE": float(d.mean()), "RMSE": float(np.sqrt(np.mean(d ** 2))), "n": int(d.size)}


out = {}
for name, (tr, te) in SPLITS.items():
    trn = (s5.index >= tr[0]) & (s5.index < tr[1])
    tst = (s5.index >= te[0]) & (s5.index < te[1])
    ftr = {k: np.where(trn, v, np.nan) for k, v in station.items()}       # forcing outside the year -> reset

    def resid_full(x):
        T, _ = run(x, ftr)
        r = T - Tobs
        return np.where(trn & np.isfinite(r), r, 0.0)[::2]

    # free fit of all six parameters (reported): eps_m runs to its lower bound, because by day it trades
    # off against h_c; it is therefore fixed at the companion-study posterior mean, where it is identified
    free = least_squares(resid_full, X0, bounds=(LO, HI), x_scale=np.array([5, 0.1, 5, 2, 0.1, 0.03]), diff_step=1e-4)

    def resid(x5):
        return resid_full(np.append(x5, EPS_M_PRIOR[0]))

    t0 = time.time()
    fits = [least_squares(resid, x0[:5], bounds=(LO[:5], HI[:5]), x_scale=np.array([5, 0.1, 5, 2, 0.1]), diff_step=1e-4,
                          ftol=1e-12, xtol=1e-10, gtol=1e-10, max_nfev=400)
            for x0 in (X0, np.array([16.0, 0.85, 5.0, 9.0, 1.0, 0.85]))]
    sol = min(fits, key=lambda s: s.cost)
    J = sol.jac
    dof = max(int(np.count_nonzero(sol.fun)) - 5, 1)
    s2 = float(np.sum(sol.fun ** 2) / dof)
    try:
        se = np.append(np.sqrt(np.diag(np.linalg.inv(J.T @ J) * s2)), EPS_M_PRIOR[1])
    except np.linalg.LinAlgError:
        se = np.full(len(X0), np.nan)
    th = np.append(sol.x, EPS_M_PRIOR[0])
    starts = [dict(zip(NAMES, np.append(s.x, EPS_M_PRIOR[0]).round(3).tolist())) for s in fits]
    print("starts", starts, "costs", [round(s.cost, 1) for s in fits])
    print(name, "theta", dict(zip(NAMES, th.round(3))), "se", se.round(3), "%.0fs" % (time.time() - t0))

    # ERA5 forcing with train-year mappings
    wmap, dmap = QM[name]["wind"], QM[name]["dew"]
    v_e = map_wind(s5["ws10"].values, s5["regime"].values, day, wmap)
    td_e = map_dew(s5["Td_raw"].values, s5["Ta"].values, s5["regime"].values, day, dmap)
    fe = dict(G=s5["poa"].values, Ta=s5["Ta"].values, v=v_e, Td=td_e, p=s5["p"].values)
    T_st, _ = run(th, station)
    T_e, tau = run(th, fe)
    T_cs, _ = run(th, dict(fe, G=s5["poa_cs"].values))          # clear-sky envelope (Section 2.5.3)
    eta = Tobs - T_e
    res = {"theta": dict(zip(NAMES, th.tolist())), "se": dict(zip(NAMES, se.tolist())), "nfev": int(sol.nfev),
           "free_fit": dict(zip(NAMES, free.x.tolist())), "free_cost": float(free.cost), "fixed_cost": float(sol.cost),
           "starts": starts, "n_train_res": int(np.count_nonzero(sol.fun)),
           "station_train": err(T_st, Tobs, trn), "station_test": err(T_st, Tobs, tst),
           "station_test_day": err(T_st, Tobs, tst & day), "station_test_night": err(T_st, Tobs, tst & ~day),
           "era5_test": err(T_e, Tobs, tst), "era5_test_day": err(T_e, Tobs, tst & day), "era5_test_night": err(T_e, Tobs, tst & ~day),
           "tau_r_day_median_min": float(np.nanmedian(tau[day]) / 60), "tau_r_night_median_min": float(np.nanmedian(tau[~day]) / 60)}
    print(json.dumps({k: v for k, v in res.items() if k not in ("theta", "se")}, indent=0))
    out[name] = res
    pd.DataFrame({"T_st": T_st, "T_e": T_e, "T_cs": T_cs, "tau": tau, "eta": eta, "v_e": v_e, "Td_e": td_e}, index=s5.index) \
        .to_pickle(os.path.join(WORK, f"phys_{name}.pkl"))

json.dump(out, open(os.path.join(WORK, "stats_physics.json"), "w"), indent=1)
