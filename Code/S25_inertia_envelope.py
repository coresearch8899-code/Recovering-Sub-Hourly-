"""Post-registration sensitivity of the TC-eq results to two inputs estimated from the single station.
(1) Effective heat capacity C: C fixed at 0.7, 0.8, 1.0, 1.2 and 1.3 times its fitted value, the other physics parameters
    re-estimated on the training year with station forcing (as in S02_physics.py), ERA5 physics recomputed, and the closure refitted
    (GPD threshold held at the selected value); 30 members on the test period (validation seeds).
(2) Physical envelopes: the clear-sky ceiling and the air-temperature floor set at the 99th/1st, 99.5th/0.5th (as fitted) and
    99.9th/0.1th percentiles of the training year; 50 members, same seeds. Also the out-of-sample contact rate: the share of
    observed daytime test records above the ceiling or below the floor fitted on the training year."""
import importlib
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import wasserstein_distance

import closure as cl
from common import SPLITS, WORK
from m2lib import DAMAGE, SKY, map_dew, map_wind, rainflow, simulate_phys, tc_damage

fit = importlib.import_module("S03_closure_fit")
s5, day, reg = fit.s5, fit.day, fit.reg
QM = pickle.load(open(os.path.join(WORK, "qmaps.pkl"), "rb"))["maps"]
PH = json.load(open(os.path.join(WORK, "stats_physics.json")))
LO = np.array([0.40, 0.0, 0.0, 0.5])
HI = np.array([0.95, 40.0, 25.0, 1.2])
Tobs = s5["Tm"].values
eps = s5["eps"].values
station = dict(G=s5["poa_st"].values, Ta=s5["Ta_st"].values, v=s5["v_st"].values,
               Td=np.minimum(s5["Td_st"].values, s5["Ta_st"].values), p=s5["p_st"].values)
SCALES = (0.7, 0.8, 1.0, 1.2, 1.3)


def run(th, f):
    return simulate_phys(f["G"], f["Ta"], f["v"], f["Td"], f["p"], eps, th, SKY["f_dew"], Tobs)


def tc(T):
    r, mx, c = rainflow(T[np.isfinite(T)])
    return tc_damage(r, mx, c, DAMAGE["n"], DAMAGE["ea_tc"]) / 200.0


def ranges(T):
    r, _, c = rainflow(T[np.isfinite(T)])
    k = r >= 1.0
    return r[k], c[k]


out = {}
for name, (tr, te) in SPLITS.items():
    trn = (s5.index >= tr[0]) & (s5.index < tr[1])
    idx = np.flatnonzero((s5.index >= te[0]) & (s5.index < te[1]))
    sl = slice(idx[0], idx[-1] + 1)
    obs = s5["Tm"].iloc[sl].interpolate(limit=6, limit_area="inside").values
    gap = ~np.isfinite(obs)
    o_tc = tc(obs)
    r_o, c_o = ranges(obs)
    th0 = np.array(list(PH[name]["theta"].values()))
    ftr = {k: np.where(trn, v, np.nan) for k, v in station.items()}
    v_e = map_wind(s5["ws10"].values, s5["regime"].values, day, QM[name]["wind"])
    td_e = map_dew(s5["Td_raw"].values, s5["Ta"].values, s5["regime"].values, day, QM[name]["dew"])
    fe = dict(G=s5["poa"].values, Ta=s5["Ta"].values, v=v_e, Td=td_e, p=s5["p"].values)
    ph0 = pd.read_pickle(os.path.join(WORK, f"phys_{name}.pkl"))
    Xd, Xn = fit.site_design(ph0)
    dres = np.minimum(s5["Td_st"].values, s5["Ta_st"].values) - ph0["Td_e"].values
    tst = np.zeros(len(s5), bool)
    tst[sl] = True
    res = {"obs_tc": o_tc, "C_fitted": float(th0[0]), "inertia": {}, "envelope": {}}

    # (1) heat capacity
    for sc in SCALES:
        C = sc * th0[0]

        def resid(x4):
            T, _ = run(np.concatenate([[C], x4, [th0[5]]]), ftr)
            r = T - Tobs
            return np.where(trn & np.isfinite(r), r, 0.0)[::2]

        sol = least_squares(resid, th0[1:5], bounds=(LO, HI), x_scale=np.array([0.1, 5, 2, 0.1]), diff_step=1e-4, max_nfev=300)
        th = np.concatenate([[C], sol.x, [th0[5]]])
        T_st, _ = run(th, station)
        T_e, tau = run(th, fe)
        T_cs, _ = run(th, dict(fe, G=s5["poa_cs"].values))
        eta = Tobs - T_e
        P, _ = fit.fit_split(trn, eta, tau, Xd, Xn, day, reg, T_e, T_cs, dres, hawkes_hess=False,
                             threshold=pickle.load(open(os.path.join(WORK, f"closure_{name}.pkl"), "rb"))["u"], ta=s5["Ta"].values)
        F = pd.Series(T_e[sl]).interpolate(limit_direction="both").values
        Fcs = pd.Series(T_cs[sl]).interpolate(limit_direction="both").values
        Q = cl.prepare(P, F, Fcs, np.nan_to_num(Xd[sl]), np.nan_to_num(Xn[sl]), day[sl], s5["Ta"].values[sl], td_e[sl])
        sims = [np.where(gap, np.nan, cl.member_fast(P, Q, tau[sl], reg[sl], 1000 * (name == "rev") + j)) for j in range(30)]
        st = np.where(gap, np.nan, T_st[sl])
        cl_tc = np.array([tc(T) for T in sims])
        rmse = float(np.sqrt(np.nanmean((T_st[tst] - Tobs[tst]) ** 2)))
        res["inertia"][f"{sc:.1f}"] = {"C": float(C), "theta": th.tolist(), "station_RMSE_test": rmse, "train_cost": float(sol.cost),
                                       "tau_r_day_median_min": float(np.nanmedian(tau[day]) / 60),
                                       "relerr_station_physics": tc(st) / o_tc - 1, "relerr_naive": tc(np.where(gap, np.nan, F)) / o_tc - 1,
                                       "relerr_closure": float(np.median(cl_tc)) / o_tc - 1,
                                       "cycles_station_physics": float(ranges(st)[1].sum()), "cycles_naive": float(ranges(np.where(gap, np.nan, F))[1].sum()),
                                       "cycles_closure": float(np.median([ranges(T)[1].sum() for T in sims])), "cycles_obs": float(c_o.sum()),
                                       "nstar": float(P["nstar"]), "ceil": float(P["ceil"]), "floor": float(P["floor"])}
        print(name, "C x%.1f" % sc, {k: (round(v, 3) if isinstance(v, float) else None) for k, v in res["inertia"][f"{sc:.1f}"].items()
                                       if k != "theta"}, flush=True)

    # (2) envelopes, original physics and closure
    P0 = pickle.load(open(os.path.join(WORK, f"closure_{name}.pkl"), "rb"))
    eta0, F0, Fcs0, ta = ph0["eta"].values, ph0["T_e"].values, ph0["T_cs"].values, s5["Ta"].values
    m_c = trn & day & np.isfinite(eta0)
    m_f = m_c & np.isfinite(ta)
    F = pd.Series(F0[sl]).interpolate(limit_direction="both").values
    Fcs = pd.Series(Fcs0[sl]).interpolate(limit_direction="both").values
    xd, xn, dd = np.nan_to_num(Xd[sl]), np.nan_to_num(Xn[sl]), day[sl]
    dtest = dd & ~gap
    for lab, qc, qf in (("99.0/1.0", 0.99, 0.01), ("99.5/0.5", 0.995, 0.005), ("99.9/0.1", 0.999, 0.001)):
        ceil = float(np.quantile((eta0 + F0 - Fcs0)[m_c], qc))
        flo = float(np.quantile((eta0 + F0 - ta)[m_f], qf))
        P = dict(P0, ceil=ceil, floor=flo)
        Q = cl.prepare(P, F, Fcs, xd, xn, dd, ta[sl], ph0["Td_e"].values[sl])
        a, w = [], []
        for j in range(50):
            T = np.where(gap, np.nan, cl.member_fast(P, Q, ph0["tau"].values[sl], reg[sl], 1000 * (name == "rev") + j))
            a.append(tc(T))
            r_s, c_s = ranges(T)
            w.append(wasserstein_distance(r_o, r_s, c_o, c_s))
        res["envelope"][lab] = {"ceil": ceil, "floor": flo, "relerr_closure": float(np.median(a)) / o_tc - 1, "W1": float(np.median(w)),
                                "obs_above_ceiling_test": float(np.mean((obs > Fcs + ceil)[dtest])),
                                "obs_below_floor_test": float(np.mean((obs < ta[sl] + flo)[dtest]))}
        print(name, lab, {k: round(v, 4) for k, v in res["envelope"][lab].items()}, flush=True)
    out[name] = res
json.dump(out, open(os.path.join(WORK, "stats_inertia_envelope.json"), "w"), indent=1)
