"""Predictive intervals with out-of-fold calibration (Section 2.8, 'Predictive intervals').
1. Fully cross-fitted out-of-fold (OOF) error within the training year: the training months are split into 4 contiguous blocks;
   for each block the whole pipeline is refitted on the other months (physics parameters of Eq. (2), wind and dew-point
   quantile maps, GPD threshold and marks, point process, OU residual and variance factor, envelopes, dew-point residual), and
   the held-out months are simulated (30 members). The regime classifier (unsupervised, ERA5 only) and the constants of the
   companion study are not refitted. From the OOF monthly log-ratios r = log(S_obs / S_closure)
   the bias delta (mean), the spread sigma (standard deviation) and the lag-1 autocorrelation rho are estimated.
2. Predictive distribution on the test period: each member of the parameter-stochastic ensemble (bootstrap replicate j,
   seed 5000 + j) is perturbed month by month with exp(delta + e_t), where e_t is
     (a) a stationary AR(1) series with (sigma, rho)  -- primary;
     (b) a circular block bootstrap (block length 3) of the de-meaned OOF residuals;
   the annual value is obtained by summing the perturbed months, so that monthly and annual intervals are consistent.
   (c) The earlier analytic annual form, exp(delta + N(0, sigma_ann^2)), is kept for comparison. Zero-mean forms (delta = 0)
   are evaluated as well, to separate the bias correction from the spread.
3. Scores: coverage (covered/total complete months, Wilson 95% interval and a moving-block bootstrap interval, block 3 months,
   because monthly errors are autocorrelated), mean relative width and the interval score (Gneiting and Raftery, 2007) of the
   50% and 90% intervals; annual containment, width and interval score.
4. The evaluation is repeated on the first 12 months of Year 2 (fwd split), to separate the effect of its extra length."""
import importlib
import json
import os
import pickle

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import least_squares

import closure as cl
from common import SPLITS, WORK
from m2lib import SKY, map_dew, map_wind, metrics, simulate_phys

fit = importlib.import_module("S03_closure_fit")
s5, day, reg = fit.s5, fit.day, fit.reg
LABELS = ["TC-eq", "DH-eq", "ToW"]
NMEM, NDRAW, NOOF = 100, 20, 30
rng = np.random.default_rng(31)


hc = pd.read_pickle(os.path.join(WORK, "site_cov_hourly_2023_2026.pkl"))
hs = s5[["v_st", "Td_st"]].groupby(s5["hour"]).mean().join(hc[["ws10", "d2m", "dayh"]], how="left")
hs["regime"] = s5.groupby("hour")["regime"].first().reindex(hs.index)
PHY = json.load(open(os.path.join(WORK, "stats_physics.json")))
Q99 = np.linspace(0.01, 0.99, 99)
LO5, HI5 = np.array([2.0, 0.40, 0.0, 0.0, 0.5]), np.array([40.0, 0.95, 40.0, 25.0, 1.2])
STATION = dict(G=s5["poa_st"].values, Ta=s5["Ta_st"].values, v=s5["v_st"].values,
               Td=np.minimum(s5["Td_st"].values, s5["Ta_st"].values), p=s5["p_st"].values)
LMON = pd.DatetimeIndex(s5.index + pd.Timedelta(hours=7)).to_period("M")
Tobs_all = s5["Tm"].values


def wilson(k, n, z=1.96):
    if n == 0:
        return [np.nan, np.nan]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def block_ci(hits, L=3, nboot=4000):
    """95% moving-block bootstrap interval of a coverage proportion (monthly hits, block length L)."""
    h = np.asarray(hits, float)
    n = len(h)
    if n < L + 1:
        return [np.nan, np.nan]
    g = np.random.default_rng(77)
    blocks = np.array([h[i:i + L] for i in range(n - L + 1)])
    k = int(np.ceil(n / L))
    v = blocks[g.integers(len(blocks), size=(nboot, k))].reshape(nboot, -1)[:, :n].mean(1)
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def iscore(lo, hi, y, alpha):
    return (hi - lo) + 2 / alpha * (lo - y) * (y < lo) + 2 / alpha * (y - hi) * (y > hi)


def setup(ph, Xd, Xn, period, win=None):
    m = (s5.index >= period[0]) & (s5.index < period[1])
    idx = np.flatnonzero(m)
    sl = slice(idx[0], idx[-1] + 1)
    t = s5.index[sl]
    obs = s5["Tm"].iloc[sl].interpolate(limit=6, limit_area="inside").values
    gap = ~np.isfinite(obs)
    if win is not None:                                   # evaluation window inside the period
        gap = gap | ~((t >= win[0]) & (t < win[1]))
    d = dict(t=t, obs=obs, gap=gap, F=pd.Series(ph["T_e"].values[sl]).interpolate(limit_direction="both").values,
             Fcs=pd.Series(ph["T_cs"].values[sl]).interpolate(limit_direction="both").values, tau=ph["tau"].values[sl],
             rg=reg[sl], dd=day[sl], xd=np.nan_to_num(Xd[sl]), xn=np.nan_to_num(Xn[sl]), rain=np.zeros(len(t), bool),
             ta_o=s5["Ta_st"].values[sl], td_o=np.minimum(s5["Td_st"].values[sl], s5["Ta_st"].values[sl]),
             ta_e=s5["Ta"].values[sl], td_e=ph["Td_e"].values[sl])
    mon = pd.DatetimeIndex(t + pd.Timedelta(hours=7)).to_period("M")
    keep = ~gap
    d["months"] = [mm for mm in mon.unique() if (keep & (mon == mm)).sum() > 0]
    d["groups"] = [np.flatnonzero(mon == mm) for mm in d["months"]]
    d["full"] = np.array([((mon == mm) & keep).sum() / 288 >= 25 for mm in d["months"]])
    return d


def obs_metrics(d):
    o = np.where(d["gap"], np.nan, d["obs"])
    return np.array(metrics(o, d["ta_o"], d["td_o"], d["rain"])), np.array(metrics(o, d["ta_o"], d["td_o"], d["rain"], d["groups"]))


def ensemble(d, P, seeds, boots=None):
    ann, mo = [], []
    Q = cl.prepare(P, d["F"], d["Fcs"], d["xd"], d["xn"], d["dd"], d["ta_e"], d["td_e"])
    for j, s in enumerate(seeds):
        Pj, Qj = P, Q
        if boots is not None:
            Pj = dict(P, **boots[j % len(boots)])
            Qj = cl.prepare(Pj, d["F"], d["Fcs"], d["xd"], d["xn"], d["dd"], d["ta_e"], d["td_e"])
        T = np.where(d["gap"], np.nan, cl.member_fast(Pj, Qj, d["tau"], d["rg"], s))
        td = cl.dew_fast(Pj, Qj, s)
        ann.append(metrics(T, d["ta_e"], td, d["rain"]))
        mo.append(metrics(T, d["ta_e"], td, d["rain"], d["groups"]))
    return np.array(ann), np.array(mo)


def ar1(n_series, n_t, sig, rho):
    e = np.empty((n_series, n_t))
    e[:, 0] = sig * rng.standard_normal(n_series)
    s_in = sig * np.sqrt(max(1 - rho ** 2, 1e-6))
    for t in range(1, n_t):
        e[:, t] = rho * e[:, t - 1] + s_in * rng.standard_normal(n_series)
    return e


def block_boot(n_series, n_t, resid, L=3):
    r = resid - resid.mean()
    n = len(r)
    out = np.empty((n_series, n_t))
    for s in range(n_series):
        seq = []
        while len(seq) < n_t:
            st = rng.integers(n)
            seq += [r[(st + k) % n] for k in range(L)]
        out[s] = seq[:n_t]
    return out


def score_block(o_mo, o_ann, M, A, full, alpha_list=(0.1, 0.5)):
    """M: (samples, months) predictive monthly values; A: (samples,) annual."""
    res = {}
    f = np.flatnonzero(full)
    for a in alpha_list:
        lo, hi = np.quantile(M, a / 2, axis=0), np.quantile(M, 1 - a / 2, axis=0)
        cov = (o_mo[f] >= lo[f]) & (o_mo[f] <= hi[f])
        k, n = int(cov.sum()), int(len(f))
        tag = f"{int(round(100 * (1 - a)))}"
        res[f"mo_cov{tag}"] = {"covered": k, "total": n, "share": k / n if n else np.nan, "wilson95": wilson(k, n), "block95": block_ci(cov)}
        res[f"mo_width{tag}_rel"] = float(np.mean((hi[f] - lo[f]) / o_mo[f]))
        res[f"mo_iscore{tag}_rel"] = float(np.mean(iscore(lo[f], hi[f], o_mo[f], a) / o_mo[f]))
        alo, ahi = np.quantile(A, a / 2), np.quantile(A, 1 - a / 2)
        res[f"ann_{tag}"] = {"lo": float(alo), "hi": float(ahi), "inside": bool(alo <= o_ann <= ahi),
                             "width_rel": float((ahi - alo) / o_ann), "iscore_rel": float(iscore(alo, ahi, o_ann, a) / o_ann)}
    res["mo_q05"], res["mo_q95"] = np.quantile(M, 0.05, axis=0).tolist(), np.quantile(M, 0.95, axis=0).tolist()
    res["pit"] = [float(np.mean(M[:, k] < o_mo[k])) for k in f]
    res["reliability"] = {f"{p:.1f}": float(np.mean([(np.quantile(M[:, k], 0.5 - p / 2) <= o_mo[k] <= np.quantile(M[:, k], 0.5 + p / 2))
                                                     for k in f])) for p in np.arange(0.1, 0.91, 0.1)}
    return res


def qm_pair(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return np.quantile(x[ok], Q99), np.quantile(y[ok], Q99)


def fold_pipeline(name, b, held, tr):
    """Refit the whole pipeline without the held-out months and simulate the training period."""
    trn_all = (s5.index >= tr[0]) & (s5.index < tr[1])
    mask = trn_all & ~np.isin(LMON, held)
    # quantile maps on the remaining hours
    hmon = pd.DatetimeIndex(hs.index + pd.Timedelta(hours=6)).to_period("M")
    htr = (hs.index >= tr[0]) & (hs.index < tr[1]) & ~np.isin(hmon, held)
    wmap, dmap = {}, {}
    for r in range(3):
        for dn in (True, False):
            sel = htr & (hs["regime"] == r) & (hs["dayh"] == dn)
            wmap[(r, dn)] = qm_pair(hs.loc[sel, "ws10"].values, hs.loc[sel, "v_st"].values)
            dmap[(r, dn)] = qm_pair(hs.loc[sel, "d2m"].values, hs.loc[sel, "Td_st"].values)
    v_e = map_wind(s5["ws10"].values, s5["regime"].values, day, wmap)
    td_e = map_dew(s5["Td_raw"].values, s5["Ta"].values, s5["regime"].values, day, dmap)
    # physics on the remaining months (station forcing), eps_m fixed
    th0 = np.array(list(PHY[name]["theta"].values()))
    eps = s5["eps"].values
    ftr = {k: np.where(mask, v, np.nan) for k, v in STATION.items()}

    def resid(x5):
        T, _ = simulate_phys(ftr["G"], ftr["Ta"], ftr["v"], ftr["Td"], ftr["p"], eps, np.append(x5, th0[5]), SKY["f_dew"], Tobs_all)
        r = T - Tobs_all
        return np.where(mask & np.isfinite(r), r, 0.0)[::2]

    sol = least_squares(resid, np.clip(th0[:5], LO5 + 1e-6, HI5 - 1e-6), bounds=(LO5, HI5), x_scale=np.array([5, 0.1, 5, 2, 0.1]),
                        diff_step=1e-4, max_nfev=60)
    th = np.append(sol.x, th0[5])
    fe = dict(Ta=s5["Ta"].values, v=v_e, Td=td_e, p=s5["p"].values)
    T_e, tau_ = simulate_phys(s5["poa"].values, fe["Ta"], fe["v"], fe["Td"], fe["p"], eps, th, SKY["f_dew"], Tobs_all)
    T_cs, _ = simulate_phys(s5["poa_cs"].values, fe["Ta"], fe["v"], fe["Td"], fe["p"], eps, th, SKY["f_dew"], Tobs_all)
    phk = pd.DataFrame({"T_e": T_e, "T_cs": T_cs, "tau": tau_, "eta": Tobs_all - T_e, "v_e": v_e, "Td_e": td_e}, index=s5.index)
    Xd, Xn = fit.site_design(phk)
    Ff = pd.Series(T_e).interpolate(limit_direction="both").values
    Fcsf = pd.Series(T_cs).interpolate(limit_direction="both").values
    dres = np.minimum(s5["Td_st"].values, s5["Ta_st"].values) - td_e
    Pk, _ = fit.fit_split(mask, phk["eta"].values, tau_, Xd, Xn, day, reg, Ff, Fcsf, dres, hawkes_hess=False, ta=s5["Ta"].values)
    d = setup(phk, Xd, Xn, tr)
    _, mo_k = ensemble(d, Pk, [40000 + 100 * b + j for j in range(NOOF)])
    return b, np.median(mo_k, axis=0), {"months": [str(x) for x in held], "u": Pk["u"], "nstar": Pk["nstar"], "theta": th.tolist()}


def main():
    out = {}
    jobs, DTR = [], {}
    for name, (tr, te) in SPLITS.items():
        ph = pd.read_pickle(os.path.join(WORK, f"phys_{name}.pkl"))
        Xd, Xn = fit.site_design(ph)
        DTR[name] = setup(ph, Xd, Xn, tr)
        blocks = np.array_split(np.arange(len(DTR[name]["months"])), 4)
        jobs += [(name, b, [DTR[name]["months"][k] for k in blk], tr, blk) for b, blk in enumerate(blocks)]
    res_jobs = Parallel(n_jobs=8, verbose=5)(delayed(fold_pipeline)(n_, b, h_, tr_) for n_, b, h_, tr_, _ in jobs)
    FOLD = {}
    for (n_, b, h_, tr_, blk), (b2, med, info) in zip(jobs, res_jobs):
        FOLD.setdefault(n_, {})[b] = (blk, med, info)
    for name, (tr, te) in SPLITS.items():
        P = pickle.load(open(os.path.join(WORK, f"closure_{name}.pkl"), "rb"))
        boots = pickle.load(open(os.path.join(WORK, f"bootstrap_{name}.pkl"), "rb"))
        ph = pd.read_pickle(os.path.join(WORK, f"phys_{name}.pkl"))
        Xd, Xn = fit.site_design(ph)
        dtr = setup(ph, Xd, Xn, tr)
        o_tr_ann, o_tr = obs_metrics(dtr)
        # ---------------- 1. fully cross-fitted out-of-fold monthly predictions within the training year ----------------
        nmo = len(dtr["months"])
        oof_med = np.full((nmo, 3), np.nan)
        oof_fold = {}
        for b, (blk, med, info) in FOLD[name].items():
            oof_med[blk] = med[blk]
            oof_fold[b] = info
        cal = {}
        for i, lab in enumerate(LABELS):
            ok = dtr["full"] & (o_tr[:, i] > 0) & (oof_med[:, i] > 0)
            r = np.log(o_tr[ok, i] / oof_med[ok, i])
            rho = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if ok.sum() > 3 else 0.0
            sig = float(np.std(r, ddof=1))
            k_ = np.arange(1, 12)
            sig_ann_analytic = float(np.sqrt(sig ** 2 / 12 * (1 + 2 * np.sum((1 - k_ / 12) * max(rho, 0) ** k_))))
            # OOF leave-one-month-out check of the interval rule within the training year (delta, sigma from other months)
            hit = []
            for kk, mi in enumerate(np.flatnonzero(ok)):
                rr = np.delete(r, kk)
                lo, hi = oof_med[mi, i] * np.exp(rr.mean() + np.array([-1.645, 1.645]) * np.std(rr, ddof=1))
                hit.append(lo <= o_tr[mi, i] <= hi)
            cal[lab] = {"delta": float(r.mean()), "sigma": sig, "rho1": rho, "n_months": int(ok.sum()), "resid": r.tolist(),
                        "sigma_ann_analytic": sig_ann_analytic,
                        "lomo_cov90": {"covered": int(np.sum(hit)), "total": len(hit), "wilson95": wilson(int(np.sum(hit)), len(hit))}}
        # ---------------- 2./3. test period (and the 12-month window for fwd) ----------------
        windows = {"test": None}
        if name == "fwd":
            windows["test_12m"] = (te[0], "2026-09-01")
        res = {"calibration": cal, "oof_folds": oof_fold}
        for wname, win in windows.items():
            dte = setup(ph, Xd, Xn, te, win)
            o_ann, o_mo = obs_metrics(dte)
            off = 1000 * (name == "rev")
            a_st, m_st = ensemble(dte, P, [off + j for j in range(NMEM)])
            a_bp, m_bp = ensemble(dte, P, [5000 + j for j in range(NMEM)], boots)
            n_ann = np.array(metrics(np.where(dte["gap"], np.nan, dte["F"]), dte["ta_e"], dte["td_e"], dte["rain"]))
            Fb = dte["F"] + cl.ou_mean(P, dte["xd"], dte["xn"], dte["dd"], dte["F"], dte["Fcs"])
            b_ann = np.array(metrics(np.where(dte["gap"], np.nan, Fb), dte["ta_e"], dte["td_e"], dte["rain"]))
            W = {"n_months": len(dte["months"]), "n_full_months": int(dte["full"].sum()), "days": float((~dte["gap"]).sum() / 288)}
            for i, lab in enumerate(LABELS):
                c = cal[lab]
                nt = m_bp.shape[1]
                base_m = np.repeat(m_bp[:, :, i], NDRAW, axis=0)               # (NMEM*NDRAW, months)
                base_a = np.repeat(a_bp[:, i], NDRAW)
                e_ar = ar1(len(base_m), nt, c["sigma"], max(c["rho1"], 0.0))
                e_bb = block_boot(len(base_m), nt, np.array(c["resid"]))
                e_an = rng.standard_normal(len(base_m)) * c["sigma_ann_analytic"]
                variants = {}
                for nm_, e, dl in (("ar1_full", e_ar, c["delta"]), ("ar1_zero", e_ar, 0.0), ("block_full", e_bb, c["delta"])):
                    Mv = base_m * np.exp(dl + e)
                    Av = base_a * Mv.sum(1) / np.clip(base_m.sum(1), 1e-12, None)
                    variants[nm_] = (Mv, Av)
                Mv_old = base_m * np.exp(c["delta"] + c["sigma"] * rng.standard_normal(base_m.shape))
                variants["analytic_full"] = (Mv_old, base_a * np.exp(c["delta"] + e_an))
                variants["param_stoch"] = (m_bp[:, :, i], a_bp[:, i])
                variants["stochastic"] = (m_st[:, :, i], a_st[:, i])
                W[lab] = {"obs": float(o_ann[i]), "naive": float(n_ann[i]), "bias_corr": float(b_ann[i]),
                          "closure_median": float(np.median(a_st[:, i])),
                          **{k: score_block(o_mo[:, i], o_ann[i], Mv, Av, dte["full"]) for k, (Mv, Av) in variants.items()}}
                v = W[lab]
                print(name, wname, lab, "delta %.3f sigma %.3f rho %.2f" % (c["delta"], c["sigma"], c["rho1"]),
                      {k: (v[k]["mo_cov90"]["covered"], v[k]["mo_cov90"]["total"], v[k]["ann_90"]["inside"], round(v[k]["mo_width90_rel"], 2))
                       for k in ("param_stoch", "ar1_zero", "ar1_full", "block_full", "analytic_full")}, flush=True)
            res[wname] = W
        out[name] = res

    json.dump(out, open(os.path.join(WORK, "stats_predictive_oof.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
