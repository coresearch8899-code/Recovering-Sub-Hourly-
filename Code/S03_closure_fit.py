"""Fit the stochastic closure on the training year (Sections 2.5-2.6) for both splits:
shock catalogue, GPD threshold and covariate-dependent scale, marked Hawkes process, OU residual,
and the goodness-of-fit diagnostics (time rescaling, GPD P-P/Q-Q, Ljung-Box)."""
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

import closure as cl
from common import SPLITS, U0, WORK
from m2lib import detect_events, shock_series

s5 = pd.read_pickle(os.path.join(WORK, "site5.pkl"))
hc = pd.read_pickle(os.path.join(WORK, "site_cov_hourly_2023_2026.pkl"))
K = pickle.load(open(os.path.join(WORK, "regime_model.pkl"), "rb"))["K"]
hrs = s5["hour"]
KC_SRC = os.environ.get("KC_SRC", "kc5")      # 5-min interpolated clear-sky index (default) or hourly
COV = dict(kc=s5["kc5"].values if KC_SRC == "kc5" else hc["kc_f"].reindex(hrs).values,
           N=s5["N"].values, w=s5["w"].values)
day = s5["day"].values
reg = np.nan_to_num(s5["regime"].values, nan=-1).astype(int)


def site_design(ph):
    return cl.design(COV["kc"], COV["N"], COV["w"], s5["sina"].values, reg, ph["v_e"].values, K)


def body_tables(mag, regs, u):
    body, off, ptail = [], [0], []
    for r in range(K):
        mr = mag[regs == r]
        b = np.sort(mr[mr < u])
        if len(b) == 0:
            b = np.sort(mag[mag < u])
        body.append(b)
        off.append(off[-1] + len(b))
        ptail.append(float(np.mean(mr >= u)) if len(mr) else float(np.mean(mag >= u)))
    return np.concatenate(body), np.array(off, np.int64), np.array(ptail)


def dur_tables(mag, dur):
    edges = np.quantile(mag, np.linspace(0, 1, 11))
    edges[0], edges[-1] = 0.0, 1e9
    pool, off = [], [0]
    for b in range(10):
        d = dur[(mag >= edges[b]) & (mag < edges[b + 1])]
        if len(d) == 0:
            d = dur
        pool.append(d)
        off.append(off[-1] + len(d))
    return edges, np.concatenate(pool).astype(np.int64), np.array(off, np.int64)


def floor_offset(train_mask, eta, F, ta, day_s):
    """Daytime lower envelope: 0.5th percentile of the observed module-minus-air difference (T_m = F + eta), training
    year only. A shaded module by day relaxes towards the air temperature; deeper simulated excursions are unphysical."""
    d = (eta + F - ta)[train_mask & day_s & np.isfinite(eta) & np.isfinite(ta)]
    return float(np.quantile(d, 0.005))


def fit_split(train_mask, eta, tau, Xd, Xn, day_s, reg_s, F, Fcs, dres, hawkes_hess=True, threshold=None, ta=None):
    """Fit all closure components on the steps flagged in train_mask. All arrays are in sample order
    (calendar order, or a block-bootstrap concatenation)."""
    xok = np.isfinite(Xd).all(1) & np.isfinite(Xn).all(1)
    train_mask = train_mask & xok
    on, mag, dur = detect_events(eta, day_s, U0)
    # at-risk indicator: no new onset can start while a drop is still developing
    busy = np.zeros(len(eta), bool)
    for s, d in zip(on, dur):
        busy[s + 1:s + d + 1] = True
    sel = train_mask[on]
    on_t, mag_t, dur_t = on[sel], mag[sel], dur[sel]
    # threshold
    if threshold is None:
        u, mrl = cl.select_threshold(mag_t, np.arange(U0, 12.01, 0.25))
    else:
        u, mrl = threshold, None
    ex = mag_t > u
    gpd, gpd_se = cl.fit_gpd(mag_t[ex] - u, Xd[on_t[ex]])
    body, boff, ptail = body_tables(mag_t, reg_s[on_t], u)
    dbin, dpool, doff = dur_tables(mag_t, dur_t)
    # Hawkes
    segmask = train_mask & day_s & np.isfinite(eta)
    D = cl.HawkesData(Xd, segmask, segmask & ~busy, on_t, mag_t)
    hp, hse, ll = cl.fit_hawkes(D, hess=hawkes_hess)
    k = Xd.shape[1]
    nstar = cl.branching_ratio(hp, k, mag_t)
    # OU residual on eta minus shock templates
    S = shock_series(len(eta), on, mag, dur, tau)
    et = eta - S
    fin = np.isfinite(et)
    nxt = np.concatenate([fin[1:], [False]])
    pair = train_mask & np.concatenate([train_mask[1:], [False]]) & fin & nxt
    dsame = np.concatenate([day_s[:-1] == day_s[1:], [False]])
    Yd, Yn = cl.ou_design(Xd, Xn, F, Fcs)
    pair &= np.isfinite(Yd).all(1) & np.isfinite(Yn).all(1)
    ou_d = cl.fit_ou(et, Yd, pair & day_s & dsame)
    ou_n = cl.fit_ou(et, Yn, pair & ~day_s & dsame)
    # template-residual covariance: the observed recoveries differ from the exponential templates, so
    # eta~ and S are negatively correlated, whereas they are simulated independently. The daytime OU
    # scale is therefore deflated so that Var(S) + c^2 Var(eta~) = Var(eta) on the training year.
    m = train_mask & day_s & fin
    c2 = (np.var(eta[m]) - np.var(S[m])) / np.var(et[m])
    ou_d["c_scale"] = float(np.sqrt(np.clip(c2, 0.25, 1.0)))
    ou_d["zs"] = ou_d["zs"].copy()
    ou_d["zs"][0] += np.log(ou_d["c_scale"])
    ou_n["c_scale"] = 1.0
    # clear-sky envelope: 99.5th percentile of the observed excess over F_cs by day (cloud enhancement)
    ceil = float(np.nanquantile((eta + F - Fcs)[train_mask & day_s & np.isfinite(eta)], 0.995))
    # dew-point companion residual (station minus mapped reanalysis dew point)
    fd = np.isfinite(dres)
    pdw = train_mask & np.concatenate([train_mask[1:], [False]]) & fd & np.concatenate([fd[1:], [False]])
    pdw &= np.isfinite(Yd).all(1) & np.isfinite(Yn).all(1)
    dew_d = cl.fit_ou(dres, Yd, pdw & day_s & dsame)
    dew_n = cl.fit_ou(dres, Yn, pdw & ~day_s & dsame)
    P = dict(ceil=ceil, dew_day=dew_d, dew_night=dew_n, hawkes=hp, hawkes_se=hse, ll=ll, nstar=nstar, gpd=gpd, gpd_se=gpd_se, u=float(u), p_tail=ptail, body=body,
             body_off=boff, dbin=dbin, dur_pool=dpool, dur_off=doff, ou_day=ou_d, ou_night=ou_n, K=K)
    if ta is not None:
        P["floor"] = floor_offset(train_mask, eta, F, ta, day_s)
    extra = dict(on=on, mag=mag, dur=dur, sel=sel, mrl=mrl, D=D, S=S, eta_t=et)
    return P, extra


if __name__ == "__main__":
    out = {}
    for name, (tr, te) in SPLITS.items():
        t0 = time.time()
        ph = pd.read_pickle(os.path.join(WORK, f"phys_{name}.pkl"))
        Xd, Xn = site_design(ph)
        trn = (s5.index >= tr[0]) & (s5.index < tr[1])
        tst = (s5.index >= te[0]) & (s5.index < te[1])
        eta = ph["eta"].values
        dres = np.minimum(s5["Td_st"].values, s5["Ta_st"].values) - ph["Td_e"].values
        P, E = fit_split(trn, eta, ph["tau"].values, Xd, Xn, day, reg, ph["T_e"].values, ph["T_cs"].values, dres,
                         ta=s5["Ta"].values)
        k = Xd.shape[1]
        on, mag, dur, sel = E["on"], E["mag"], E["dur"], E["sel"]
        # diagnostics
        inc = cl.rescaled_times(P["hawkes"], E["D"])
        ks = stats.kstest(inc, "expon")
        # covariate-modulated Poisson benchmark (no self-excitation)
        pp, ll_pois = cl.poisson_fit(E["D"], P["hawkes"][:k])
        inc_p = cl.rescaled_times(pp, E["D"])
        ks_p = stats.kstest(inc_p, "expon")
        lb = {}
        for nm, o in (("day", P["ou_day"]), ("night", P["ou_night"])):
            z = o["std_resid"]
            q = acorr_ljungbox(z, lags=[12, 24])
            lb[nm] = {"Q12": float(q["lb_stat"].iloc[0]), "Q24": float(q["lb_stat"].iloc[1]),
                      "p12": float(q["lb_pvalue"].iloc[0]), "acf1": float(np.corrcoef(z[:-1], z[1:])[0, 1]),
                      "max_abs_acf_1_24": float(max(abs(np.corrcoef(z[:-l], z[l:])[0, 1]) for l in range(1, 25))), "n": int(len(z))}
        # GPD P-P with covariate scale: probability integral transform of exceedances
        ex = mag[sel] > P["u"]
        y = mag[sel][ex] - P["u"]
        sig = np.exp(Xd[on[sel][ex]] @ P["gpd"][1:])
        pit = stats.genpareto.cdf(y, P["gpd"][0], scale=sig)
        ks_gpd = stats.kstest(pit, "uniform")
        # share of observed drops larger than the thermal excess over the air at onset (+1 K)
        exc_o = s5["Tm"].values[on[sel]] - s5["Ta_st"].values[on[sel]]
        share_over_excess = float(np.nanmean(mag[sel] > np.clip(exc_o, 0, None) + cl.EXCESS_MARGIN))
        r = {"n_events_train": int(sel.sum()), "n_events_test": int(tst[on].sum()), "u": P["u"],
             "share_over_excess": share_over_excess, "ceil": P["ceil"], "floor": P["floor"], "c_scale": P["ou_day"]["c_scale"],
             "skew_day": P["ou_day"]["skew"], "skew_night": P["ou_night"]["skew"],
             "n_exceed": int(ex.sum()), "share_exceed": float(ex.mean()),
             "mag_mean": float(mag[sel].mean()), "mag_median": float(np.median(mag[sel])), "mag_p95": float(np.quantile(mag[sel], 0.95)),
             "mag_max": float(mag[sel].max()), "dur_median_min": float(np.median(dur[sel]) * 5), "dur_p90_min": float(np.quantile(dur[sel], 0.9) * 5),
             "hawkes": P["hawkes"].tolist(), "hawkes_se": P["hawkes_se"].tolist(), "ll": P["ll"], "ll_poisson": float(ll_pois),
             "lr_stat": float(2 * (P["ll"] - ll_pois)), "nstar": P["nstar"],
             "alpha": float(np.exp(P["hawkes"][k])), "beta": float(np.exp(P["hawkes"][k + 1])), "gamma": float(P["hawkes"][k + 2]),
             "ks_hawkes": [float(ks.statistic), float(ks.pvalue)], "ks_poisson": [float(ks_p.statistic), float(ks_p.pvalue)],
             "n_inc": int(len(inc)), "gpd": P["gpd"].tolist(), "gpd_se": P["gpd_se"].tolist(), "ks_gpd": [float(ks_gpd.statistic), float(ks_gpd.pvalue)],
             "p_tail": P["p_tail"].tolist(),
             "ou_day": {"phi": P["ou_day"]["phi"], "kappa_per_h": P["ou_day"]["kappa_per_h"], "zm": P["ou_day"]["zm"].tolist(), "zs": P["ou_day"]["zs"].tolist()},
             "ou_night": {"phi": P["ou_night"]["phi"], "kappa_per_h": P["ou_night"]["kappa_per_h"], "zm": P["ou_night"]["zm"].tolist(), "zs": P["ou_night"]["zs"].tolist()},
             "ljungbox": lb, "eta_sd_day": float(np.nanstd(eta[trn & day])), "eta_t_sd_day": float(np.nanstd(E["eta_t"][trn & day])),
             "seconds": time.time() - t0}
        print(name, json.dumps({kk: v for kk, v in r.items() if kk not in ("hawkes_se", "gpd_se")}, indent=0, default=float))
        out[name] = r
        pickle.dump(P, open(os.path.join(WORK, f"closure_{name}.pkl"), "wb"))
        pickle.dump({"on": on, "mag": mag, "dur": dur, "sel": sel, "mrl": E["mrl"], "inc": inc, "inc_pois": np.array(inc_p),
                     "pit": pit, "S": E["S"], "eta_t": E["eta_t"], "z_day": P["ou_day"]["std_resid"], "z_night": P["ou_night"]["std_resid"]},
                    open(os.path.join(WORK, f"catalogue_{name}.pkl"), "wb"))
    json.dump(out, open(os.path.join(WORK, "stats_closure.json"), "w"), indent=1, default=float)
