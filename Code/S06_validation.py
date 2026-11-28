"""Out-of-sample validation (Section 2.8) for both splits: observed, naive (F_phys from hourly ERA5),
bias-corrected naive (F_phys + OU mean level; ablation) and the 100-member closure ensemble."""
import importlib
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

import closure as cl
from common import SPLITS, U0, WORK
from m2lib import detect_events, metrics, rainflow

fit = importlib.import_module("S03_closure_fit")
s5 = fit.s5
day = fit.day
NMEM = 100
LABELS = ["TC-eq", "DH-eq", "ToW"]


def crps_ens(x, y):
    x = np.asarray(x)
    return float(np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :])))


def ranges(T):
    r, m, c = rainflow(T[np.isfinite(T)])
    k = r >= 1.0
    return r[k], c[k]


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
    F = ph["T_e"].values[sl].copy()
    F = pd.Series(F).interpolate(limit_direction="both").values
    tau = ph["tau"].values[sl]
    xd, xn = np.nan_to_num(Xd[sl]), np.nan_to_num(Xn[sl])
    dd, rg = day[sl], fit.reg[sl]
    # ToW without rain screening: precipitation is not available over the national domain (covariate parity)
    rain = np.zeros(len(t), bool)
    ta_o, td_o = s5["Ta_st"].values[sl], np.minimum(s5["Td_st"].values[sl], s5["Ta_st"].values[sl])
    ta_e, td_e = s5["Ta"].values[sl], ph["Td_e"].values[sl]
    mon = pd.DatetimeIndex(t + pd.Timedelta(hours=7)).to_period("M")
    months = mon.unique()
    groups = [np.flatnonzero(mon == m) for m in months]

    def eval_series(T, ta, td):
        T = np.where(gap, np.nan, T)
        ann = np.array(metrics(T, ta, td, rain))
        mo = metrics(T, ta, td, rain, groups)
        return ann, mo

    o_ann, o_mo = eval_series(obs, ta_o, td_o)
    n_ann, n_mo = eval_series(F, ta_e, td_e)
    Fcs = pd.Series(ph["T_cs"].values[sl]).interpolate(limit_direction="both").values
    Fb = F + cl.ou_mean(P, xd, xn, dd, F, Fcs)
    b_ann, b_mo = eval_series(Fb, ta_e, td_e)
    r_o, c_o = ranges(np.where(gap, np.nan, obs))
    m_ann, m_mo, w1, cnt_mo, exc_mo, sims = [], [], [], [], [], []
    q95 = np.quantile(fit.pickle.load(open(os.path.join(WORK, f"catalogue_{name}.pkl"), "rb"))["mag"], 0.95)
    Q = cl.prepare(P, F, Fcs, xd, xn, dd, ta_e, td_e)
    # predictive ensemble that also carries parameter uncertainty: member j uses bootstrap replicate j
    bpath = os.path.join(WORK, f"bootstrap_{name}.pkl")
    boots = pickle.load(open(bpath, "rb")) if os.path.exists(bpath) else []
    p_ann, p_mo = [], []
    for j in range(min(NMEM, len(boots))):
        Pb = dict(P, **boots[j])
        Qb = cl.prepare(Pb, F, Fcs, xd, xn, dd, ta_e, td_e)
        a, mo = eval_series(cl.member_fast(Pb, Qb, tau, rg, 5000 + j), ta_e, cl.dew_fast(Pb, Qb, 5000 + j))
        p_ann.append(a)
        p_mo.append(mo)
    for j in range(NMEM):
        T = cl.member_fast(P, Q, tau, rg, 1000 * (name == "rev") + j)
        td_j = cl.dew_fast(P, Q, 1000 * (name == "rev") + j)
        a, mo = eval_series(T, ta_e, td_j)
        m_ann.append(a)
        m_mo.append(mo)
        r_s, c_s = ranges(np.where(gap, np.nan, T))
        w1.append(wasserstein_distance(r_o, r_s, c_o, c_s))
        on, mg, _ = detect_events(T - F, dd, U0)
        cnt_mo.append([np.sum(np.isin(on, g)) for g in groups])
        exc_mo.append([np.sum(np.isin(on[mg > q95], g)) for g in groups])
        if j < 30:
            sims.append(T.astype(np.float32))
    m_ann, m_mo = np.array(m_ann), np.array(m_mo)
    r_n, c_n = ranges(np.where(gap, np.nan, F))
    r_b, c_b = ranges(np.where(gap, np.nan, Fb))
    on_o, mg_o, _ = detect_events(np.where(gap, np.nan, obs) - F, dd, U0)
    cnt_o = [np.sum(np.isin(on_o, g)) for g in groups]
    exc_o = [np.sum(np.isin(on_o[mg_o > q95], g)) for g in groups]

    res = {"n_months": len(months), "months": [str(m) for m in months]}
    for i, lab in enumerate(LABELS):
        ens = m_ann[:, i]
        lo5, lo25, med, hi75, hi95 = np.quantile(ens, [0.05, 0.25, 0.5, 0.75, 0.95])
        mo_o, mo_e = o_mo[:, i], m_mo[:, :, i]
        q = np.quantile(mo_e, [0.05, 0.25, 0.75, 0.95], axis=0)
        res[lab] = {"obs": float(o_ann[i]), "naive": float(n_ann[i]), "bias_corr": float(b_ann[i]),
                    "ens_median": float(med), "ens_mean": float(ens.mean()), "ens_q05": float(lo5), "ens_q95": float(hi95),
                    "ens_q25": float(lo25), "ens_q75": float(hi75),
                    "relerr_naive": float((n_ann[i] - o_ann[i]) / o_ann[i]),
                    "relerr_bias_corr": float((b_ann[i] - o_ann[i]) / o_ann[i]),
                    "relerr_closure": float((med - o_ann[i]) / o_ann[i]),
                    "in90": bool(lo5 <= o_ann[i] <= hi95), "rank": float(np.mean(ens < o_ann[i])),
                    "crps_annual": crps_ens(ens, o_ann[i]),
                    "mo_cov50": float(np.mean((mo_o >= q[1]) & (mo_o <= q[2]))),
                    "mo_cov90": float(np.mean((mo_o >= q[0]) & (mo_o <= q[3]))),
                    "mo_rank": np.mean(mo_e < mo_o[None, :], axis=0).tolist(),
                    "mo_obs": mo_o.tolist(), "mo_naive": n_mo[:, i].tolist(), "mo_bias_corr": b_mo[:, i].tolist(),
                    "mo_med": np.median(mo_e, 0).tolist(), "mo_q05": q[0].tolist(), "mo_q95": q[3].tolist(),
                    # months with a zero observed value (possible for ToW) are left out of the percentage error
                    "mo_mape_naive": float(np.mean((np.abs(n_mo[:, i] - mo_o) / mo_o)[mo_o > 0])),
                    "mo_mape_bias_corr": float(np.mean((np.abs(b_mo[:, i] - mo_o) / mo_o)[mo_o > 0])),
                    "mo_mape_closure": float(np.mean((np.abs(np.median(mo_e, 0) - mo_o) / mo_o)[mo_o > 0]))}
        if p_ann:
            pe, pm = np.array(p_ann)[:, i], np.array(p_mo)[:, :, i]
            pq = np.quantile(pm, [0.05, 0.25, 0.75, 0.95], axis=0)
            res[lab].update({"pred_median": float(np.median(pe)), "pred_q05": float(np.quantile(pe, 0.05)),
                             "pred_q95": float(np.quantile(pe, 0.95)), "pred_in90": bool(np.quantile(pe, 0.05) <= o_ann[i] <= np.quantile(pe, 0.95)),
                             "pred_mo_cov50": float(np.mean((mo_o >= pq[1]) & (mo_o <= pq[2]))),
                             "pred_mo_cov90": float(np.mean((mo_o >= pq[0]) & (mo_o <= pq[3]))),
                             "pred_mo_q05": pq[0].tolist(), "pred_mo_q95": pq[3].tolist(), "pred_mo_med": np.median(pm, 0).tolist(),
                             "pred_crps_annual": crps_ens(pe, o_ann[i])})
    res["W1"] = {"naive": float(wasserstein_distance(r_o, r_n, c_o, c_n)), "bias_corr": float(wasserstein_distance(r_o, r_b, c_o, c_b)),
                 "closure_median": float(np.median(w1)), "closure_q05": float(np.quantile(w1, 0.05)), "closure_q95": float(np.quantile(w1, 0.95))}
    res["cycles_ge1K"] = {"obs": float(c_o.sum()), "naive": float(c_n.sum()), "bias_corr": float(c_b.sum()),
                          "closure_median": float(np.median([ranges(s)[1].sum() for s in sims]))}
    cnt_mo, exc_mo = np.array(cnt_mo), np.array(exc_mo)
    res["shocks"] = {"obs_month": cnt_o, "sim_med_month": np.median(cnt_mo, 0).tolist(), "sim_q05": np.quantile(cnt_mo, 0.05, 0).tolist(),
                     "sim_q95": np.quantile(cnt_mo, 0.95, 0).tolist(), "obs_total": int(sum(cnt_o)), "sim_total_med": float(np.median(cnt_mo.sum(1))),
                     "exc_obs_month": exc_o, "exc_sim_med_month": np.median(exc_mo, 0).tolist(), "exc_threshold_K": float(q95),
                     "exc_obs_total": int(sum(exc_o)), "exc_sim_total_med": float(np.median(exc_mo.sum(1))),
                     "cov90_month": float(np.mean((np.array(cnt_o) >= np.quantile(cnt_mo, 0.05, 0)) & (np.array(cnt_o) <= np.quantile(cnt_mo, 0.95, 0))))}
    res["success"] = bool(all(abs(res[l]["relerr_closure"]) < abs(res[l]["relerr_naive"]) for l in LABELS) and all(res[l]["in90"] for l in LABELS))
    out[name] = res
    for l in LABELS:
        r = res[l]
        print(name, l, "obs %.4g naive %.4g bc %.4g ens %.4g [%.4g, %.4g] in90 %s | mo cov50 %.2f cov90 %.2f" %
              (r["obs"], r["naive"], r["bias_corr"], r["ens_median"], r["ens_q05"], r["ens_q95"], r["in90"], r["mo_cov50"], r["mo_cov90"]),
              "| pred [%.4g, %.4g] in90 %s cov90 %.2f" % (r.get("pred_q05", np.nan), r.get("pred_q95", np.nan), r.get("pred_in90"), r.get("pred_mo_cov90", np.nan)))
    print(name, "W1", res["W1"], "cycles", res["cycles_ge1K"], "shocks", res["shocks"]["obs_total"], res["shocks"]["sim_total_med"], "success", res["success"])
    np.savez_compressed(os.path.join(WORK, f"valid_series_{name}.npz"), t=t.values.astype("datetime64[m]").astype(np.int64), obs=obs, F=F, Fb=Fb,
                        Fst=ph["T_st"].values[sl], sims=np.array(sims), r_o=r_o, c_o=c_o, r_n=r_n, c_n=c_n, ann=m_ann, mo=m_mo, w1=np.array(w1))
json.dump(out, open(os.path.join(WORK, "stats_validation.json"), "w"), indent=1, default=float)
