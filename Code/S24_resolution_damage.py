"""Three post-registration analyses on the test periods (no script or parameter file of the registration is changed).
(1) Resolution-damage curve: the observed 5-min T_m reduced to 10, 15, 20, 30 and 60 min, either as block means or as
    instantaneous samples, and interpolated back to 5 min; TC-eq relative error and number of rainflow cycles >= 1 K.
(2) Damage-weighted validation: 1-Wasserstein distance between the observed and simulated distributions of rainflow range,
    each cycle weighted by its TC-eq contribution (all cycles), for the naive and bias-corrected estimates and the closure
    variants of S07_ablation.py (50 members, same seeds).
(3) Complexity-performance: Hawkes against covariate-modulated Poisson onsets: log-likelihood, AIC, time-rescaling KS
    statistic on the training year, fitting time and simulation time per member."""
import importlib
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import wasserstein_distance

import closure as cl
from common import K0, KB, SPLITS, WORK
from m2lib import DAMAGE, rainflow, tc_damage

fit = importlib.import_module("S03_closure_fit")
s5, day = fit.s5, fit.day
AB = json.load(open(os.path.join(WORK, "stats_ablation.json")))
NMEM = 50
RES = (5, 10, 15, 20, 30, 60)


def cyc(T):
    """Rainflow cycles of a series (NaN removed): ranges, counts and TC-eq weights of each cycle."""
    r, mx, c = rainflow(T[np.isfinite(T)])
    d = c * (r / 125.0) ** DAMAGE["n"] * np.exp(DAMAGE["ea_tc"] / KB * (1.0 / 358.0 - 1.0 / (mx + K0)))
    return r, c, d


def summary(T, ref):
    r, c, d = cyc(T)
    k = r >= 1.0
    return {"tc": float(d.sum() / 200.0), "cycles": float(c[k].sum()),
            "W1": float(wasserstein_distance(ref[0][ref[0] >= 1], r[k], ref[1][ref[0] >= 1], c[k])),
            "W1_damage": float(wasserstein_distance(ref[0], r, ref[2], d))}


out = {}
for name, (tr, te) in SPLITS.items():
    P = pickle.load(open(os.path.join(WORK, f"closure_{name}.pkl"), "rb"))
    ph = pd.read_pickle(os.path.join(WORK, f"phys_{name}.pkl"))
    Xd, Xn = fit.site_design(ph)
    idx = np.flatnonzero((s5.index >= te[0]) & (s5.index < te[1]))
    sl = slice(idx[0], idx[-1] + 1)
    t = s5.index[sl]
    obs = s5["Tm"].iloc[sl].interpolate(limit=6, limit_area="inside").values
    gap = ~np.isfinite(obs)
    ref = cyc(obs)
    o_tc = ref[2].sum() / 200.0
    res = {"obs": {"tc": float(o_tc), "cycles": float(ref[1][ref[0] >= 1].sum())}}

    # (1) resolution-damage curve
    tn = t.values.astype("datetime64[s]").astype(np.int64).astype(float)
    curve = {}
    for kmin in RES:
        blk = (tn // (kmin * 60)).astype(np.int64)
        s = pd.Series(obs, index=blk)
        mean_ = s.groupby(level=0).mean()
        tcen = pd.Series(tn, index=blk).groupby(level=0).mean()
        first = pd.Series(np.arange(len(tn)), index=blk).groupby(level=0).min()
        ok = mean_.notna().values
        T_mean = np.interp(tn, tcen.values[ok], mean_.values[ok])
        samp = obs[first.values]
        ok2 = np.isfinite(samp)
        T_samp = np.interp(tn, tn[first.values][ok2], samp[ok2])
        e = {}
        for lab, T in (("block_mean", T_mean), ("instantaneous", T_samp)):
            sm = summary(np.where(gap, np.nan, T), ref)
            e[lab] = {"relerr": sm["tc"] / o_tc - 1, "cycles": sm["cycles"], "W1": sm["W1"], "W1_damage": sm["W1_damage"]}
        curve[str(kmin)] = e
        print(name, kmin, {k: round(100 * v["relerr"], 1) for k, v in e.items()}, flush=True)
    res["resolution_curve"] = curve

    # (2) damage-weighted validation, same members and seeds as S07_ablation.py
    F = pd.Series(ph["T_e"].values[sl]).interpolate(limit_direction="both").values
    Fcs = pd.Series(ph["T_cs"].values[sl]).interpolate(limit_direction="both").values
    tau, rg, dd = ph["tau"].values[sl], fit.reg[sl], day[sl]
    xd, xn = np.nan_to_num(Xd[sl]), np.nan_to_num(Xn[sl])
    ta_e, td_e = s5["Ta"].values[sl], ph["Td_e"].values[sl]
    Fb = F + cl.ou_mean(P, xd, xn, dd, F, Fcs)
    Ppois = dict(P, hawkes=np.array(AB[name]["poisson_params"]))
    Q = cl.prepare(P, F, Fcs, xd, xn, dd, ta_e, td_e)
    Qp = cl.prepare(Ppois, F, Fcs, xd, xn, dd, ta_e, td_e)
    det = {"naive": summary(np.where(gap, np.nan, F), ref), "bias_corrected": summary(np.where(gap, np.nan, Fb), ref)}
    runs = {v: [] for v in ("full", "poisson", "no_shocks", "shocks_only", "no_envelope")}
    for j in range(NMEM):
        seed = 1000 * (name == "rev") + j
        T, S, Eou, _ = cl.member_fast(P, Q, tau, rg, seed, return_parts=True)
        ser = {"full": T, "poisson": cl.member_fast(Ppois, Qp, tau, rg, seed),
               "no_shocks": np.maximum(np.minimum(F + Eou, Q["cap"]), Q["floor"]),
               "shocks_only": np.maximum(np.minimum(F + S + Q["mean"], Q["cap"]), Q["floor"]),
               "no_envelope": F + S + Eou}
        for v, Tv in ser.items():
            runs[v].append(summary(np.where(gap, np.nan, Tv), ref))
    dw = {k: {"relerr": v["tc"] / o_tc - 1, "W1": v["W1"], "W1_damage": v["W1_damage"]} for k, v in det.items()}
    for v, L in runs.items():
        a = {k: np.array([x[k] for x in L]) for k in ("tc", "W1", "W1_damage")}
        dw[v] = {"relerr": float(np.median(a["tc"]) / o_tc - 1), "W1": float(np.median(a["W1"])),
                 "W1_damage": float(np.median(a["W1_damage"])),
                 "W1_damage_q05_q95": np.quantile(a["W1_damage"], [0.05, 0.95]).tolist()}
    res["damage_weighted"] = dw
    print(name, {k: (round(100 * v["relerr"], 1), round(v["W1"], 2), round(v["W1_damage"], 2)) for k, v in dw.items()}, flush=True)

    # (3) complexity-performance on the training year
    trn = (s5.index >= tr[0]) & (s5.index < tr[1])
    dres = np.minimum(s5["Td_st"].values, s5["Ta_st"].values) - ph["Td_e"].values
    _, E = fit.fit_split(trn, ph["eta"].values, ph["tau"].values, Xd, Xn, day, fit.reg, ph["T_e"].values, ph["T_cs"].values, dres,
                         hawkes_hess=False, threshold=P["u"])
    D, k = E["D"], Xd.shape[1]
    t0 = time.perf_counter()
    hp, _, ll_h = cl.fit_hawkes(D, hess=False)
    t_h = time.perf_counter() - t0
    t0 = time.perf_counter()
    pp, ll_p = cl.poisson_fit(D, hp[:k])
    t_p = time.perf_counter() - t0
    ks = {}
    for lab, p in (("hawkes", hp), ("poisson", pp)):
        xi = cl.rescaled_times(p, D)
        ks[lab] = float(stats.kstest(xi, "expon").statistic)
    for lab, PP, QQ in (("hawkes", P, Q), ("poisson", Ppois, Qp)):
        cl.member_fast(PP, QQ, tau, rg, 0)                      # compiled before timing
    tim = {}
    for lab, PP, QQ in (("hawkes", P, Q), ("poisson", Ppois, Qp)):
        t0 = time.perf_counter()
        for j in range(10):
            cl.member_fast(PP, QQ, tau, rg, 500 + j)
        tim[lab] = (time.perf_counter() - t0) / 10
    res["complexity"] = {"n_params_onsets": {"hawkes": k + 3, "poisson": k}, "loglik": {"hawkes": float(ll_h), "poisson": float(ll_p)},
                         "AIC": {"hawkes": float(2 * (k + 3) - 2 * ll_h), "poisson": float(2 * k - 2 * ll_p)},
                         "LR_stat": float(2 * (ll_h - ll_p)), "KS_rescaled": ks,
                         "fit_seconds": {"hawkes": t_h, "poisson": t_p}, "sim_seconds_per_member": tim,
                         "n_events_train": int(D.n)}
    print(name, json.dumps(res["complexity"]), flush=True)
    out[name] = res
json.dump(out, open(os.path.join(WORK, "stats_resolution_damage.json"), "w"), indent=1)
