"""Transfer tests without new data (Section 2.8, 'Transfer tests').
(C1) Leave-one-climate-state-out cross-validation: the closure is refitted on all data except one season (cool Nov-Feb,
     hot Mar-May, rainy Jun-Oct, both years) or one cloud regime (R1-R3), and evaluated on the held-out days only. National
     cells differ from the site through their covariates, so withholding a climate state imitates spatial transfer.
(C2) Out-of-envelope days: on the Year 1 -> Year 2 test year, days with more than 10% of their hours outside the Year 1
     Mahalanobis envelope (the flag used for national cells) are compared with the remaining days.
Damage is summed over local days (rainflow per day) for observations, naive and closure alike."""
import importlib
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

import closure as cl
from common import SPLITS, WORK
from m2lib import metrics, rainflow

fit = importlib.import_module("S03_closure_fit")
nat = importlib.import_module("S12_national")
s5, day, reg = fit.s5, fit.day, fit.reg
NMEM = 30
LABELS = ["TC-eq", "DH-eq", "ToW"]
ph = pd.read_pickle(os.path.join(WORK, "phys_fwd.pkl"))
Xd, Xn = fit.site_design(ph)
eta, tau, F, Fcs = ph["eta"].values, ph["tau"].values, ph["T_e"].values, ph["T_cs"].values
F = pd.Series(F).interpolate(limit_direction="both").values
Fcs = pd.Series(Fcs).interpolate(limit_direction="both").values
dres = np.minimum(s5["Td_st"].values, s5["Ta_st"].values) - ph["Td_e"].values
obs = s5["Tm"].interpolate(limit=6, limit_area="inside").values
gap = ~np.isfinite(obs)
ta_o, td_o = s5["Ta_st"].values, np.minimum(s5["Td_st"].values, s5["Ta_st"].values)
ta_e, td_e = s5["Ta"].values, ph["Td_e"].values
rain = np.zeros(len(s5), bool)
lday = (s5.index + pd.Timedelta(hours=7)).normalize()
month = (s5.index + pd.Timedelta(hours=7)).month
xd, xn = np.nan_to_num(Xd), np.nan_to_num(Xn)
# daily regime label (as used by the closure)
day_reg = pd.Series(reg, index=lday).groupby(level=0).agg(lambda s: np.bincount(s[s >= 0], minlength=3).argmax() if (s >= 0).any() else -1)


def per_day(T, ta, td, mask):
    """Sum of TC-eq, DH-eq, ToW over the local days in mask (rainflow per day), plus pooled cycle ranges >= 1 K."""
    T = np.where(gap, np.nan, T)
    days = pd.unique(lday[mask])
    groups = [np.flatnonzero((lday == d) & mask) for d in days]
    groups = [g for g in groups if len(g) > 200]
    M = metrics(T, ta, td, rain, groups)
    rr, cc = [], []
    for g in groups:
        y = T[g]
        r_, _, c_ = rainflow(y[np.isfinite(y)])
        rr.append(r_[r_ >= 1])
        cc.append(c_[r_ >= 1])
    return M.sum(0), np.concatenate(rr), np.concatenate(cc), len(groups)


def fold(name, test_mask):
    trn = ~test_mask & np.isfinite(eta)
    P, _ = fit.fit_split(trn, eta, tau, Xd, Xn, day, reg, F, Fcs, dres, hawkes_hess=False, ta=ta_e)
    Q = cl.prepare(P, F, Fcs, xd, xn, day, ta_e, td_e)
    o, r_o, c_o, nd = per_day(obs, ta_o, td_o, test_mask)
    n_, r_n, c_n, _ = per_day(F, ta_e, td_e, test_mask)
    sims, w1 = [], []
    for j in range(NMEM):
        T = cl.member_fast(P, Q, tau, reg, 20000 + j)
        a, r_s, c_s, _ = per_day(T, ta_e, cl.dew_fast(P, Q, 20000 + j), test_mask)
        sims.append(a)
        w1.append(wasserstein_distance(r_o, r_s, c_o, c_s))
    med = np.median(np.array(sims), 0)
    res = {"n_days": nd, "u": P["u"], "nstar": P["nstar"],
           "relerr_naive": dict(zip(LABELS, ((n_ - o) / o).tolist())), "relerr_closure": dict(zip(LABELS, ((med - o) / o).tolist())),
           "W1_naive": float(wasserstein_distance(r_o, r_n, c_o, c_n)), "W1_closure": float(np.median(w1))}
    print(name, nd, {l: (round(100 * res["relerr_naive"][l], 1), round(100 * res["relerr_closure"][l], 1)) for l in LABELS},
          "W1 %.2f -> %.2f" % (res["W1_naive"], res["W1_closure"]), flush=True)
    return res


out = {"seasons": {}, "regimes": {}}
valid = np.isfinite(eta) | np.isfinite(obs)
for nm, months in (("cool (Nov-Feb)", (11, 12, 1, 2)), ("hot (Mar-May)", (3, 4, 5)), ("rainy (Jun-Oct)", (6, 7, 8, 9, 10))):
    out["seasons"][nm] = fold(nm, np.isin(month, months) & valid)
for r in range(3):
    held = day_reg.index[day_reg.values == r]
    out["regimes"][f"R{r + 1}"] = fold(f"R{r + 1}", np.isin(lday, held) & valid)

# (C2) out-of-envelope days on the fwd test year
v = np.load(os.path.join(WORK, "valid_series_fwd.npz"))
te = SPLITS["fwd"][1]
tm = (s5.index >= te[0]) & (s5.index < te[1])
hc = nat._site_hc
vd, vn, dh = nat.env_vectors(hc)
flag = np.zeros(len(hc), bool)
for nm, V, m_ in (("day", vd, dh), ("night", vn, ~dh)):
    mu, Ci, thr = nat.ENV[nm]
    x = V[m_] - mu
    flag[np.flatnonzero(m_)] = np.sqrt(np.einsum("ij,jk,ik->i", x, Ci, x)) > thr
hday = (hc.index - pd.Timedelta(hours=1) + pd.Timedelta(hours=7)).normalize()
share = pd.Series(flag, index=hday).groupby(level=0).mean()
flag_days = share.index[share.values > 0.10]
sims = v["sims"].astype(float)
full_obs = np.full(len(s5), np.nan)
c2 = {}
for nm, sel in (("outside (>10% of hours)", np.isin(lday, flag_days)), ("inside", ~np.isin(lday, flag_days))):
    mask = tm & sel & valid
    o, *_ = per_day(obs, ta_o, td_o, mask)
    n_, *_ = per_day(F, ta_e, td_e, mask)
    S = []
    for j in range(sims.shape[0]):
        T = np.full(len(s5), np.nan)
        T[np.flatnonzero(tm)[:sims.shape[1]]] = sims[j]
        a, *_ = per_day(T, ta_e, td_e, mask)
        S.append(a)
    med = np.median(np.array(S), 0)
    c2[nm] = {"n_days": int(len(pd.unique(lday[mask]))), "relerr_naive_TC": float((n_[0] - o[0]) / o[0]),
              "relerr_closure_TC": float((med[0] - o[0]) / o[0])}
    print("C2", nm, c2[nm], flush=True)
out["envelope_days"] = c2
out["share_days_outside"] = float(np.mean(share.loc[pd.unique(lday[tm])].values > 0.10))
json.dump(out, open(os.path.join(WORK, "stats_transfer_cv.json"), "w"), indent=1)
