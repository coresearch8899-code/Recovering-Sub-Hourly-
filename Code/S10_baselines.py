"""Three baseline analyses (Sections 2.8 and 3.3).
(A) Resolution versus reanalysis error. Experiments on the test periods, all with the physics parameters of the split:
    E0 observed T_m averaged to hourly means and interpolated back to 5 min (pure aggregation of the target);
    E1 Eq. (2) with the station's 5-min forcing;
    E2 Eq. (2) with station forcing averaged to hourly values and rebuilt to 5 min by exactly the chain used for ERA5
       (clear-sky index interpolation, Erbs-Perez transposition, linear interpolation of air temperature, dew point, wind);
    E3 the naive estimate (Eq. 2 with hourly ERA5);
    E4 the closure.
    E1->E2 isolates the loss from temporal resolution, E2->E3 the additional error of the reanalysis.
(B) Humidity independence. The saturated records (RH >= 99.95%) carry a substituted dew point, so observed DH-eq and ToW are
    partly reanalysis-based. DH-eq and ToW are evaluated on unsaturated records only, and the sensitivity of the observed values
    to the substitution is tested (T_d = T_a; T_d = T_a - 1 K; mapped ERA5 dew point).
(C) Damage-law dependence. Full closure, residual-only and naive estimates of TC-eq over the corners of the Table 4 ranges."""
import importlib
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

import closure as cl
import forcing
from common import SITE_LAT, SITE_LON, SPLITS, WORK
from m2lib import RANGES, SKY, metrics, rainflow, simulate_phys, tc_damage

fit = importlib.import_module("S03_closure_fit")
s5, day, reg = fit.s5, fit.day, fit.reg
LABELS = ["TC-eq", "DH-eq", "ToW"]
NMEM = 30
PH = json.load(open(os.path.join(WORK, "stats_physics.json")))

# ---------------- hourly station forcing rebuilt with the ERA5 chain ----------------
hours = pd.DatetimeIndex(sorted(s5["hour"].unique()))
ghi = s5["ghi_st"].interpolate(limit=24, limit_area="inside")
ctr = lambda c: s5[c].interpolate(limit=24, limit_area="inside").rolling(13, center=True, min_periods=7).mean().reindex(hours)
hst = pd.DataFrame({"ssrd": ghi.groupby(s5["hour"]).mean().reindex(hours), "t2m": ctr("Ta_st"), "ws10": ctr("v_st"),
                    "tcc": s5["N"].reindex(hours), "tcwv": s5["w"].reindex(hours), "sp": s5["p"].reindex(hours)})
hst["d2m"] = np.minimum(pd.Series(np.minimum(s5["Td_st"], s5["Ta_st"]), index=s5.index).interpolate(limit=24, limit_area="inside")
                        .rolling(13, center=True, min_periods=7).mean().reindex(hours), hst["t2m"])
hst = hst.interpolate(limit_direction="both")
t5 = s5.index[(s5.index >= hours[0]) & (s5.index <= hours[-1])]
fh, _, _ = forcing.build(hst, SITE_LAT, SITE_LON, times5=t5, alt=400.0)
fh = fh.reindex(s5.index).ffill().bfill()
print("hourly station forcing rebuilt", fh.shape, flush=True)


def ranges(T):
    r, _, c = rainflow(T[np.isfinite(T)])
    k = r >= 1.0
    return r[k], c[k]


out = {}
for name, (tr, te) in SPLITS.items():
    P = pickle.load(open(os.path.join(WORK, f"closure_{name}.pkl"), "rb"))
    ph = pd.read_pickle(os.path.join(WORK, f"phys_{name}.pkl"))
    Xd, Xn = fit.site_design(ph)
    th = np.array(list(PH[name]["theta"].values()))
    nan0 = np.full(len(s5), np.nan)
    nan0[0] = s5["Ta"].values[0]
    T_h, _ = simulate_phys(fh["poa"].values, fh["Ta"].values, fh["ws10"].values, np.minimum(fh["Td_raw"].values, fh["Ta"].values),
                           fh["p"].values, s5["eps"].values, th, SKY["f_dew"], nan0)
    m = (s5.index >= te[0]) & (s5.index < te[1])
    obs = s5["Tm"].interpolate(limit=6, limit_area="inside").values
    gap = ~np.isfinite(obs)
    ta_o, td_o = s5["Ta_st"].values, np.minimum(s5["Td_st"].values, s5["Ta_st"].values)
    ta_e, td_e = s5["Ta"].values, ph["Td_e"].values
    F = pd.Series(ph["T_e"].values).interpolate(limit_direction="both").values
    Fcs = pd.Series(ph["T_cs"].values).interpolate(limit_direction="both").values
    rain = np.zeros(int(m.sum()), bool)
    sat = (s5["RH_st"].values >= 99.95)

    def M(T, ta, td, extra=None):
        T2 = np.where(gap, np.nan, T)
        if extra is not None:
            T2 = np.where(extra, np.nan, T2)
        return np.array(metrics(T2[m], ta[m], td[m], rain))

    o = M(obs, ta_o, td_o)
    r_o, c_o = ranges(np.where(gap, np.nan, obs)[m])
    # E0: the observation itself, aggregated
    hm = pd.Series(obs, index=s5.index).groupby(s5["hour"]).transform("mean").values
    t_num = s5.index.values.astype("datetime64[s]").astype(np.int64).astype(float)
    hh = s5["hour"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    ux, ui = np.unique(hh, return_index=True)
    e0 = np.interp(t_num, ux - 1800.0, hm[ui])
    series = {"E0_obs_hourly": (e0, ta_o, td_o), "E1_station_5min": (ph["T_st"].values, ta_o, td_o),
              "E2_station_hourly": (T_h, fh["Ta"].values, np.minimum(fh["Td_raw"].values, fh["Ta"].values)),
              "E3_era5_naive": (F, ta_e, td_e)}
    res = {"obs": dict(zip(LABELS, o.tolist())), "cycles_obs": float(c_o.sum()), "A": {}}
    for k, (T, ta, td) in series.items():
        v = M(T, ta, td)
        r_s, c_s = ranges(np.where(gap, np.nan, T)[m])
        res["A"][k] = {"relerr": dict(zip(LABELS, (v / o - 1).tolist())), "cycles": float(c_s.sum()),
                       "W1": float(wasserstein_distance(r_o, r_s, c_o, c_s)),
                       "RMSE": float(np.sqrt(np.nanmean((np.where(gap, np.nan, T)[m] - np.where(gap, np.nan, obs)[m]) ** 2)))}
    # ---- closure members, for E4, (B) and (C)
    xd, xn = np.nan_to_num(Xd), np.nan_to_num(Xn)
    Q = cl.prepare(P, F, Fcs, xd, xn, day, ta_e, td_e)
    tau = ph["tau"].values
    Fb = F + cl.ou_mean(P, xd, xn, day, F, Fcs)
    b_all, b_uns, c_all, c_uns = [], [], [], []
    rr_full, rr_res = [], []
    for j in range(NMEM):
        s = 1000 * (name == "rev") + j
        T, S, Eou, _ = cl.member_fast(P, Q, tau, reg, s, return_parts=True)
        td_j = cl.dew_fast(P, Q, s)
        c_all.append(M(T, ta_e, td_j))
        c_uns.append(M(T, ta_e, td_j, sat))
        Tr = np.maximum(np.minimum(F + Eou, Q["cap"]), Q["floor"])
        rr_full.append(rainflow(np.where(gap, np.nan, T)[m][np.isfinite(np.where(gap, np.nan, T)[m])]))
        rr_res.append(rainflow(np.where(gap, np.nan, Tr)[m][np.isfinite(np.where(gap, np.nan, Tr)[m])]))
    med = np.median(np.array(c_all), 0)
    r_list = [ranges(np.where(gap, np.nan, cl.member_fast(P, Q, tau, reg, 1000 * (name == "rev") + j))[m]) for j in range(10)]
    w1s = [wasserstein_distance(r_o, a, c_o, b) for a, b in r_list]
    res["A"]["E4_closure"] = {"relerr": dict(zip(LABELS, (med / o - 1).tolist())), "cycles": float(np.median([b.sum() for _, b in r_list])),
                              "W1": float(np.median(w1s))}
    # ---- (B) humidity independence
    o_u = M(obs, ta_o, td_o, sat)
    n_u = M(F, ta_e, td_e, sat)
    b_u = M(Fb, ta_e, td_e, sat)
    c_u = np.median(np.array(c_uns), 0)
    res["B"] = {"share_sat_test": float(sat[m].mean()), "share_obs_ToW_hours_in_sat": float(((obs < td_o) & sat & m).sum() / max(((obs < td_o) & m).sum(), 1)),
                "unsaturated_only": {l: {"naive": float(n_u[i] / o_u[i] - 1), "bias_corr": float(b_u[i] / o_u[i] - 1), "closure": float(c_u[i] / o_u[i] - 1)}
                                     for i, l in zip((1, 2), LABELS[1:])},
                "all_records": {l: {"closure": float(med[i] / o[i] - 1), "naive": float(M(F, ta_e, td_e)[i] / o[i] - 1),
                                    "bias_corr": float(M(Fb, ta_e, td_e)[i] / o[i] - 1)} for i, l in zip((1, 2), LABELS[1:])}, "sensitivity": {}}
    for nm, td_sub in (("Td=Ta", s5["Ta_st"].values), ("Td=Ta-1K", s5["Ta_st"].values - 1.0), ("mapped ERA5", np.minimum(td_e, s5["Ta_st"].values))):
        tdx = np.where(sat, td_sub, td_o)
        ox = M(obs, ta_o, tdx)
        res["B"]["sensitivity"][nm] = {"obs_change": {l: float(ox[i] / o[i] - 1) for i, l in zip((1, 2), LABELS[1:])},
                                       "closure_relerr": {l: float(med[i] / ox[i] - 1) for i, l in zip((1, 2), LABELS[1:])},
                                       "naive_relerr": {l: float(M(F, ta_e, td_e)[i] / ox[i] - 1) for i, l in zip((1, 2), LABELS[1:])},
                                       "bias_corr_relerr": {l: float(M(Fb, ta_e, td_e)[i] / ox[i] - 1) for i, l in zip((1, 2), LABELS[1:])}}
    # ---- (C) TC-eq over the corners of the damage constants
    y = np.where(gap, np.nan, obs)[m]
    ro, mo, co = rainflow(y[np.isfinite(y)])
    y = np.where(gap, np.nan, F)[m]
    rn, mn_, cn = rainflow(y[np.isfinite(y)])
    grid = []
    for n_ in (RANGES["n"][0], 2.2, RANGES["n"][1]):
        for ea in (RANGES["ea_tc"][0], 0.12, RANGES["ea_tc"][1]):
            d0 = tc_damage(ro, mo, co, n_, ea)
            ef = np.median([tc_damage(*x, n_, ea) for x in rr_full]) / d0 - 1
            er = np.median([tc_damage(*x, n_, ea) for x in rr_res]) / d0 - 1
            grid.append({"n": n_, "Ea": ea, "full": float(ef), "residual": float(er), "naive": float(tc_damage(rn, mn_, cn, n_, ea) / d0 - 1)})
    res["C"] = {"grid": grid, "n_full_better": int(sum(abs(g["full"]) < abs(g["residual"]) for g in grid)), "n_cells": len(grid)}
    print(name, {k: (round(100 * v["relerr"]["TC-eq"], 1), v["cycles"], round(v["W1"], 2)) for k, v in res["A"].items()}, flush=True)
    print(name, "B", json.dumps(res["B"])[:900], flush=True)
    print(name, "C", res["C"]["n_full_better"], "of", res["C"]["n_cells"], [(g["n"], g["Ea"], round(100 * g["full"]), round(100 * g["residual"])) for g in grid], flush=True)
    out[name] = res
lm = pd.DatetimeIndex(s5.index + pd.Timedelta(hours=7)).to_period("M")
out["sat_share_month"] = {str(k): float(v) for k, v in pd.Series(s5["RH_st"].values >= 99.95).groupby(lm).mean().items()}
json.dump(out, open(os.path.join(WORK, "stats_baselines.json"), "w"), indent=1, default=float)
