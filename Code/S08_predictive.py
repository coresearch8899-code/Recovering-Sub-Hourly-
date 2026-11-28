"""Calibrated predictive intervals (Section 2.8). The stochastic + parameter ensemble omits the systematic error of the
reanalysis forcing and of the model structure. That error is represented by a multiplicative log-normal term whose
spread is estimated from the TRAINING year only: the closure is simulated in-sample, and the standard deviation of the
monthly log-ratio log(observed / ensemble median) gives sigma_m; its annual counterpart follows from the variance of a
12-month mean with the lag-1 autocorrelation of those residuals. The test-year ensemble (bootstrap parameters +
stochastic seeds) is then multiplied by exp(e), e ~ N(0, sigma^2), and coverage is evaluated on the test year.
Also writes the data-period table and a variance decomposition of the monthly predictive distribution."""
import importlib
import json
import os
import pickle

import numpy as np
import pandas as pd

import closure as cl
from common import SPLITS, WORK, inp
from m2lib import metrics

fit = importlib.import_module("S03_closure_fit")
s5, day = fit.s5, fit.day
LABELS = ["TC-eq", "DH-eq", "ToW"]
NMEM, NDRAW = 100, 20
rng = np.random.default_rng(2024)


def setup(name, period):
    ph = pd.read_pickle(os.path.join(WORK, f"phys_{name}.pkl"))
    Xd, Xn = fit.site_design(ph)
    idx = np.flatnonzero((s5.index >= period[0]) & (s5.index < period[1]))
    sl = slice(idx[0], idx[-1] + 1)
    t = s5.index[sl]
    obs = s5["Tm"].iloc[sl].interpolate(limit=6, limit_area="inside").values
    gap = ~np.isfinite(obs)
    F = pd.Series(ph["T_e"].values[sl]).interpolate(limit_direction="both").values
    Fcs = pd.Series(ph["T_cs"].values[sl]).interpolate(limit_direction="both").values
    d = dict(t=t, obs=obs, gap=gap, F=F, Fcs=Fcs, tau=ph["tau"].values[sl], rg=fit.reg[sl], dd=day[sl],
             xd=np.nan_to_num(Xd[sl]), xn=np.nan_to_num(Xn[sl]), rain=np.zeros(len(t), bool),
             ta_o=s5["Ta_st"].values[sl], td_o=np.minimum(s5["Td_st"].values[sl], s5["Ta_st"].values[sl]),
             ta_e=s5["Ta"].values[sl], td_e=ph["Td_e"].values[sl])
    mon = pd.DatetimeIndex(t + pd.Timedelta(hours=7)).to_period("M")
    d["months"] = mon.unique()
    d["groups"] = [np.flatnonzero(mon == m) for m in d["months"]]
    d["days_in_month"] = [len(g) / 288 for g in d["groups"]]
    return d


def evalT(d, T, td):
    T = np.where(d["gap"], np.nan, T)
    return np.array(metrics(T, d["ta_e"], td, d["rain"])), metrics(T, d["ta_e"], td, d["rain"], d["groups"])


def ensemble(d, P, seeds, boots=None):
    ann, mo = [], []
    Q = cl.prepare(P, d["F"], d["Fcs"], d["xd"], d["xn"], d["dd"], d["ta_e"], d["td_e"])
    for j, s in enumerate(seeds):
        Pj, Qj = P, Q
        if boots is not None:
            Pj = dict(P, **boots[j % len(boots)])
            Qj = cl.prepare(Pj, d["F"], d["Fcs"], d["xd"], d["xn"], d["dd"], d["ta_e"], d["td_e"])
        a, m = evalT(d, cl.member_fast(Pj, Qj, d["tau"], d["rg"], s), cl.dew_fast(Pj, Qj, s))
        ann.append(a)
        mo.append(m)
    return np.array(ann), np.array(mo)


def var_mean_ar1(sig, rho, n):
    k = np.arange(1, n)
    return sig ** 2 / n * (1 + 2 * np.sum((1 - k / n) * rho ** k))


out = {}
for name, (tr, te) in SPLITS.items():
    P = pickle.load(open(os.path.join(WORK, f"closure_{name}.pkl"), "rb"))
    boots = pickle.load(open(os.path.join(WORK, f"bootstrap_{name}.pkl"), "rb"))
    dtr, dte = setup(name, tr), setup(name, te)
    # ---- training year, in-sample: residual spread of the forcing/structure error
    o_tr = np.array(metrics(np.where(dtr["gap"], np.nan, dtr["obs"]), dtr["ta_o"], dtr["td_o"], dtr["rain"], dtr["groups"]))
    o_tr_ann = np.array(metrics(np.where(dtr["gap"], np.nan, dtr["obs"]), dtr["ta_o"], dtr["td_o"], dtr["rain"]))
    a_tr, mo_tr = ensemble(dtr, P, [3000 + j for j in range(50)])
    full_tr = np.array(dtr["days_in_month"]) >= 25           # partial months are excluded from the calibration
    # in-sample training-year errors of the three estimators: the pre-specified rule selects, per metric, the estimator
    # with the smallest training-year error, before any test-year quantity is examined
    n_tr_ann = np.array(evalT(dtr, dtr["F"], dtr["td_e"])[0])
    Fb_tr = dtr["F"] + cl.ou_mean(P, dtr["xd"], dtr["xn"], dtr["dd"], dtr["F"], dtr["Fcs"])
    b_tr_ann = np.array(evalT(dtr, Fb_tr, dtr["td_e"])[0])
    sel_rule = {}
    for i, lab in enumerate(LABELS):
        errs = {"naive": n_tr_ann[i] / o_tr_ann[i] - 1, "bias_corr": b_tr_ann[i] / o_tr_ann[i] - 1,
                "closure": np.median(a_tr[:, i]) / o_tr_ann[i] - 1}
        sel_rule[lab] = {"train_relerr": {k: float(v) for k, v in errs.items()}, "selected": min(errs, key=lambda k: abs(errs[k]))}
    cal, loo = {}, {}
    for i, lab in enumerate(LABELS):
        ok = full_tr & (o_tr[:, i] > 0) & (np.median(mo_tr[:, :, i], 0) > 0)
        r = np.log(o_tr[ok, i] / np.median(mo_tr[:, ok, i], 0))
        rho = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if ok.sum() > 3 else 0.0
        sig_m = float(np.std(r, ddof=1))
        sig_a = float(np.sqrt(var_mean_ar1(sig_m, max(rho, 0.0), 12)))
        cal[lab] = {"sigma_month": sig_m, "rho1": rho, "sigma_annual": sig_a, "bias_train_month_mean": float(r.mean()),
                    "n_months": int(ok.sum())}
        # nested leave-one-month-out check of the calibration within the training year
        idx_ok = np.flatnonzero(ok)
        hit, hit_s = [], []
        for kk, mi in enumerate(idx_ok):
            rr = np.delete(r, kk)
            s_, d_ = np.std(rr, ddof=1), rr.mean()
            samp = mo_tr[:, mi, i][:, None] * np.exp(s_ * rng.standard_normal((mo_tr.shape[0], NDRAW)))
            lo, hi = np.quantile(samp, [0.05, 0.95])
            hit.append(lo <= o_tr[mi, i] <= hi)
            lo, hi = np.quantile(samp * np.exp(d_), [0.05, 0.95])
            hit_s.append(lo <= o_tr[mi, i] <= hi)
        loo[lab] = {"cov90_zero_mean": float(np.mean(hit)), "cov90_shifted": float(np.mean(hit_s)), "n_months": int(len(hit))}
    # ---- test year: stochastic-only ensemble, bootstrap (parameter + stochastic) ensemble, calibrated predictive
    off = 1000 * (name == "rev")
    a_st, m_st = ensemble(dte, P, [off + j for j in range(NMEM)])
    a_bp, m_bp = ensemble(dte, P, [5000 + j for j in range(NMEM)], boots)
    o_ann = np.array(metrics(np.where(dte["gap"], np.nan, dte["obs"]), dte["ta_o"], dte["td_o"], dte["rain"]))
    o_mo = np.array(metrics(np.where(dte["gap"], np.nan, dte["obs"]), dte["ta_o"], dte["td_o"], dte["rain"], dte["groups"]))
    full_te = np.array(dte["days_in_month"]) >= 25
    res = {"calibration": cal, "loo_train": loo, "selection": sel_rule, "n_test_months": int(len(dte["months"])),
           "n_test_full_months": int(full_te.sum()), "test_days": float(len(dte["t"]) / 288), "train_days": float(len(dtr["t"]) / 288)}
    # test-year errors of the three estimators, for the selection rule
    n_te_ann = np.array(evalT(dte, dte["F"], dte["td_e"])[0])
    Fb_te = dte["F"] + cl.ou_mean(P, dte["xd"], dte["xn"], dte["dd"], dte["F"], dte["Fcs"])
    b_te_ann = np.array(evalT(dte, Fb_te, dte["td_e"])[0])
    for i, lab in enumerate(LABELS):
        est = {"naive": n_te_ann[i], "bias_corr": b_te_ann[i], "closure": float(np.median(a_st[:, i]))}
        sel_rule[lab]["test_relerr"] = {k: float(v / o_ann[i] - 1) for k, v in est.items()}
        sel_rule[lab]["test_relerr_selected"] = sel_rule[lab]["test_relerr"][sel_rule[lab]["selected"]]
    # attribution of the damp-heat and wetness errors (test year): observed module temperature with reanalysis air and dew
    # point, observed module temperature with the simulated dew point, simulated module temperature with station humidity
    Qd = cl.prepare(P, dte["F"], dte["Fcs"], dte["xd"], dte["xn"], dte["dd"], dte["ta_e"], dte["td_e"])
    obs_te = np.where(dte["gap"], np.nan, dte["obs"])
    att = {"obsTm_era5air_mappeddew": np.array(metrics(obs_te, dte["ta_e"], dte["td_e"], dte["rain"])),
           "obsTm_era5air_simdew": np.median([metrics(obs_te, dte["ta_e"], cl.dew_fast(P, Qd, 7000 + j), dte["rain"]) for j in range(30)], 0),
           "simTm_station_air_dew": np.median([metrics(np.where(dte["gap"], np.nan, cl.member_fast(P, Qd, dte["tau"], dte["rg"], 7000 + j)),
                                                       dte["ta_o"], dte["td_o"], dte["rain"]) for j in range(30)], 0)}
    res["attribution"] = {k: {l: float(v[i] / o_ann[i] - 1) for i, l in enumerate(LABELS)} for k, v in att.items()}
    for i, lab in enumerate(LABELS):
        sm, sa = cal[lab]["sigma_month"], cal[lab]["sigma_annual"]
        dm = cal[lab]["bias_train_month_mean"]
        pm = (m_bp[:, None, :, i] * np.exp(sm * rng.standard_normal((NMEM, NDRAW, m_bp.shape[1])))).reshape(-1, m_bp.shape[1])
        pa = (a_bp[:, i][:, None] * np.exp(sa * rng.standard_normal((NMEM, NDRAW)))).ravel()
        r = {}
        for tag, M, A in (("stochastic", m_st[:, :, i], a_st[:, i]), ("param_stoch", m_bp[:, :, i], a_bp[:, i]), ("calibrated", pm, pa),
                          ("calibrated_shift", pm * np.exp(dm), pa * np.exp(dm))):
            q = np.quantile(M, [0.05, 0.25, 0.75, 0.95], axis=0)
            f = full_te
            r[tag] = {"mo_cov50": float(np.mean((o_mo[f, i] >= q[1, f]) & (o_mo[f, i] <= q[2, f]))),
                      "mo_cov90": float(np.mean((o_mo[f, i] >= q[0, f]) & (o_mo[f, i] <= q[3, f]))),
                      "mo_width90_rel": float(np.median((q[3, f] - q[0, f]) / np.median(M[:, f], 0))),
                      "ann_q05": float(np.quantile(A, 0.05)), "ann_q95": float(np.quantile(A, 0.95)),
                      "ann_in90": bool(np.quantile(A, 0.05) <= o_ann[i] <= np.quantile(A, 0.95)),
                      "ann_width90_rel": float((np.quantile(A, 0.95) - np.quantile(A, 0.05)) / np.median(A)),
                      "mo_q05": q[0].tolist(), "mo_q95": q[3].tolist(), "mo_full": f.tolist()}
            if tag.startswith("calibrated"):
                # probability integral transform and central-interval reliability over complete test months
                r[tag]["pit"] = [float(np.mean(M[:, k] < o_mo[k, i])) for k in np.flatnonzero(f)]
                r[tag]["reliability"] = {f"{p:.1f}": float(np.mean([(np.quantile(M[:, k], 0.5 - p / 2) <= o_mo[k, i] <= np.quantile(M[:, k], 0.5 + p / 2))
                                                                     for k in np.flatnonzero(f)])) for p in np.arange(0.1, 0.91, 0.1)}
        # monthly variance decomposition on the log scale (full months)
        f = full_te
        v_st = float(np.mean(np.var(np.log(np.clip(m_st[:, f, i], 1e-12, None)), 0)))
        v_bp = float(np.mean(np.var(np.log(np.clip(m_bp[:, f, i], 1e-12, None)), 0)))
        r["var_share"] = {"stochastic": v_st / (v_bp + sm ** 2), "parameters": max(v_bp - v_st, 0) / (v_bp + sm ** 2),
                          "forcing_structure": sm ** 2 / (v_bp + sm ** 2)}
        r["obs_annual"] = float(o_ann[i])
        res[lab] = r
        print(name, lab, "sigma_m %.3f rho %.2f sigma_a %.3f bias %.3f" % (sm, cal[lab]["rho1"], sa, dm),
              {t: (round(r[t]["mo_cov50"], 2), round(r[t]["mo_cov90"], 2), r[t]["ann_in90"])
               for t in ("stochastic", "param_stoch", "calibrated", "calibrated_shift")},
              {k: round(v, 3) for k, v in r["var_share"].items()}, "loo", loo[lab], "sel", sel_rule[lab]["selected"],
              {k: round(100 * v, 1) for k, v in sel_rule[lab]["test_relerr"].items()}, flush=True)
    print(name, "attribution", {k: {l: round(100 * x, 1) for l, x in v.items()} for k, v in res["attribution"].items()}, flush=True)
    out[name] = res

# ---- data periods and record counts at each stage
st = pd.read_pickle(inp("station_5min_proc.pkl"))
per = {"raw_station": {"start": str(st.index.min()), "end": str(st.index.max()), "n": int(len(st))},
       "analysis": {"start": str(s5.index.min()), "end": str(s5.index.max()), "n": int(len(s5)),
                    "n_valid_Tm": int(s5["Tm"].notna().sum())}}
for nm, (a, b) in (("Year1", SPLITS["fwd"][0]), ("Year2", SPLITS["fwd"][1])):
    m = (s5.index >= a) & (s5.index < b)
    per[nm] = {"start": a, "end_exclusive": b, "n": int(m.sum()), "n_valid_Tm": int((m & s5["Tm"].notna()).sum()),
               "n_day_valid": int((m & s5["Tm"].notna() & s5["day"]).sum()), "days": float(m.sum() / 288)}
out["periods"] = per
json.dump(out, open(os.path.join(WORK, "stats_predictive.json"), "w"), indent=1, default=float)
print(json.dumps(per, indent=1))
