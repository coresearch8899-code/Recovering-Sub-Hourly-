"""Component ablation (controls for Section 2.8): the full closure against (a) a covariate-modulated Poisson closure
(self-excitation removed, background refitted), (b) the residual alone (no shocks) and (c) the shocks alone (OU noise
replaced by its conditional mean level). Same test years, forcing and seeds as S06_validation.py."""
import importlib
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

import closure as cl
from common import SPLITS, WORK
from m2lib import DAMAGE, metrics, rainflow, tc_damage

fit = importlib.import_module("S03_closure_fit")
s5, day = fit.s5, fit.day
NMEM = 50
LABELS = ["TC-eq", "DH-eq", "ToW"]


def ranges(T):
    r, _, c = rainflow(T[np.isfinite(T)])
    k = r >= 1.0
    return r[k], c[k]


out = {}
for name, (tr, te) in SPLITS.items():
    P = pickle.load(open(os.path.join(WORK, f"closure_{name}.pkl"), "rb"))
    ph = pd.read_pickle(os.path.join(WORK, f"phys_{name}.pkl"))
    Xd, Xn = fit.site_design(ph)
    trn = (s5.index >= tr[0]) & (s5.index < tr[1])
    dres = np.minimum(s5["Td_st"].values, s5["Ta_st"].values) - ph["Td_e"].values
    _, E = fit.fit_split(trn, ph["eta"].values, ph["tau"].values, Xd, Xn, day, fit.reg, ph["T_e"].values, ph["T_cs"].values, dres,
                         hawkes_hess=False, threshold=P["u"])
    k = Xd.shape[1]
    pp, _ = cl.poisson_fit(E["D"], P["hawkes"][:k])
    Ppois = dict(P, hawkes=pp)
    # GPD threshold sensitivity: full refit of the closure with the threshold fixed 1.25 K below and above the selected u
    Pu = {}
    for du in (-1.25, 1.25):
        Pu[du], _ = fit.fit_split(trn, ph["eta"].values, ph["tau"].values, Xd, Xn, day, fit.reg, ph["T_e"].values,
                                  ph["T_cs"].values, dres, hawkes_hess=False, threshold=P["u"] + du, ta=s5["Ta"].values)

    idx = np.flatnonzero((s5.index >= te[0]) & (s5.index < te[1]))
    sl = slice(idx[0], idx[-1] + 1)
    obs = s5["Tm"].iloc[sl].interpolate(limit=6, limit_area="inside").values
    gap = ~np.isfinite(obs)
    F = pd.Series(ph["T_e"].values[sl]).interpolate(limit_direction="both").values
    Fcs = pd.Series(ph["T_cs"].values[sl]).interpolate(limit_direction="both").values
    tau, rg, dd = ph["tau"].values[sl], fit.reg[sl], day[sl]
    xd, xn = np.nan_to_num(Xd[sl]), np.nan_to_num(Xn[sl])
    rain = np.zeros(len(obs), bool)
    ta_o, td_o = s5["Ta_st"].values[sl], np.minimum(s5["Td_st"].values[sl], s5["Ta_st"].values[sl])
    ta_e, td_e = s5["Ta"].values[sl], ph["Td_e"].values[sl]
    o_ann = np.array(metrics(np.where(gap, np.nan, obs), ta_o, td_o, rain))
    r_o, c_o = ranges(np.where(gap, np.nan, obs))
    Q = cl.prepare(P, F, Fcs, xd, xn, dd, ta_e, td_e)
    Qp = cl.prepare(Ppois, F, Fcs, xd, xn, dd, ta_e, td_e)
    Qu = {du: cl.prepare(Pu[du], F, Fcs, xd, xn, dd, ta_e, td_e) for du in Pu}

    mon = pd.DatetimeIndex(s5.index[sl] + pd.Timedelta(hours=7)).to_period("M")
    groups = [np.flatnonzero(mon == mm) for mm in mon.unique()]
    full_mo = np.array([len(g) / 288 >= 25 for g in groups])
    o_mo = np.array(metrics(np.where(gap, np.nan, obs), ta_o, td_o, rain, groups))[:, 0]

    def bands(T):
        """TC-eq contributed by rainflow cycles in range bands (<1, 1-3, 3-10, >=10 K)."""
        rr, mx, cc = rainflow(T[np.isfinite(T)])
        out_ = []
        for lo, hi in ((0, 1), (1, 3), (3, 10), (10, 1e9)):
            k = (rr >= lo) & (rr < hi)
            out_.append(tc_damage(rr[k], mx[k], cc[k], DAMAGE["n"], DAMAGE["ea_tc"]) / 200.0)
        return out_

    o_band = bands(np.where(gap, np.nan, obs))
    VARS = ("full", "poisson", "no_shocks", "shocks_only", "u_minus", "u_plus", "no_envelope")
    runs = {v: {"ann": [], "w1": [], "band": [], "mo": []} for v in VARS}
    clip = {"above_ceiling": [], "below_floor": []}
    for j in range(NMEM):
        seed = 1000 * (name == "rev") + j
        td_j = cl.dew_fast(P, Q, seed)
        T, S, Eou, _ = cl.member_fast(P, Q, tau, rg, seed, return_parts=True)
        raw = F + S + Eou
        clip["above_ceiling"].append(float(np.mean((raw > Q["cap"])[dd])))
        clip["below_floor"].append(float(np.mean((raw < Q["floor"])[dd])))
        series = {"full": T, "poisson": cl.member_fast(Ppois, Qp, tau, rg, seed),
                  "no_shocks": np.maximum(np.minimum(F + Eou, Q["cap"]), Q["floor"]),
                  "shocks_only": np.maximum(np.minimum(F + S + Q["mean"], Q["cap"]), Q["floor"]),
                  "u_minus": cl.member_fast(Pu[-1.25], Qu[-1.25], tau, rg, seed),
                  "u_plus": cl.member_fast(Pu[1.25], Qu[1.25], tau, rg, seed),
                  "no_envelope": raw}
        for v, Tv in series.items():
            Tv = np.where(gap, np.nan, Tv)
            runs[v]["ann"].append(metrics(Tv, ta_e, td_j, rain))
            r_s, c_s = ranges(Tv)
            runs[v]["w1"].append(wasserstein_distance(r_o, r_s, c_o, c_s))
            if v in ("full", "no_shocks", "no_envelope", "poisson"):
                runs[v]["band"].append(bands(Tv))
                runs[v]["mo"].append(np.array(metrics(Tv, ta_e, td_j, rain, groups))[:, 0])
    res = {"obs": dict(zip(LABELS, o_ann.tolist())), "poisson_params": pp.tolist(),
           "u": {"selected": P["u"], "minus": P["u"] - 1.25, "plus": P["u"] + 1.25,
                 "xi": {"selected": float(P["gpd"][0]), "minus": float(Pu[-1.25]["gpd"][0]), "plus": float(Pu[1.25]["gpd"][0])},
                 "nstar": {"minus": float(Pu[-1.25]["nstar"]), "plus": float(Pu[1.25]["nstar"])}}}
    # paired (same seed) difference Hawkes minus Poisson, in percentage points of the observed value
    A_f, A_p = np.array(runs["full"]["ann"]), np.array(runs["poisson"]["ann"])
    dpp = 100 * (A_f - A_p) / o_ann
    w_d = np.array(runs["full"]["w1"]) - np.array(runs["poisson"]["w1"])
    res["hawkes_minus_poisson"] = {l: {"mean_pp": float(dpp[:, i].mean()), "q05_pp": float(np.quantile(dpp[:, i], 0.05)),
                                       "q95_pp": float(np.quantile(dpp[:, i], 0.95))} for i, l in enumerate(LABELS)}
    res["hawkes_minus_poisson"]["W1"] = {"mean": float(w_d.mean()), "q05": float(np.quantile(w_d, 0.05)), "q95": float(np.quantile(w_d, 0.95))}
    # full closure against the residual-only variant: paired differences, cycle-range bands and monthly errors
    A_r = np.array(runs["no_shocks"]["ann"])
    d_abs = 100 * (np.abs(A_f[:, 0] - o_ann[0]) - np.abs(A_r[:, 0] - o_ann[0])) / o_ann[0]
    d_w1 = np.array(runs["full"]["w1"]) - np.array(runs["no_shocks"]["w1"])
    q = lambda x: {"mean": float(np.mean(x)), "q05": float(np.quantile(x, 0.05)), "q95": float(np.quantile(x, 0.95))}
    res["full_minus_residual_only"] = {"abs_err_TC_pp": q(d_abs), "W1": q(d_w1)}
    BN = ["<1 K", "1-3 K", "3-10 K", ">=10 K"]
    res["bands"] = {"obs": dict(zip(BN, map(float, o_band)))}
    for v in ("full", "no_shocks", "no_envelope", "poisson"):
        b = np.median(np.array(runs[v]["band"]), 0)
        res["bands"][v] = dict(zip(BN, map(float, b)))
        M = np.median(np.array(runs[v]["mo"]), 0)
        e = (M - o_mo) / o_mo
        res.setdefault("monthly_TC", {})[v] = {"mape": float(np.mean(np.abs(e[full_mo]))), "bias": float(np.mean(e[full_mo])),
                                               "max_abs": float(np.max(np.abs(e[full_mo]))), "n_months": int(full_mo.sum())}
    res["clipping"] = {k: float(np.median(v)) for k, v in clip.items()}
    for v, d in runs.items():
        a = np.array(d["ann"])
        med = np.median(a, 0)
        res[v] = {"relerr": dict(zip(LABELS, ((med - o_ann) / o_ann).tolist())), "median": dict(zip(LABELS, med.tolist())),
                  "W1_median": float(np.median(d["w1"]))}
        print(name, v, {l: round(100 * res[v]["relerr"][l], 1) for l in LABELS}, "W1 %.2f" % res[v]["W1_median"])
    out[name] = res
json.dump(out, open(os.path.join(WORK, "stats_ablation.json"), "w"), indent=1)
