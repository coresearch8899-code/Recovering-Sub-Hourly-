"""National upscaling (Section 2.9): radiative-cooling potential, clear-sky emissivity
and dew potential on the ERA5 Thailand grid."""
import json
import os
import pickle

import numpy as np
import pandas as pd
import pvlib
import xarray as xr

from common import DATA, SIGMA, WORK, esat
from model import EPS_B

TH = os.path.join(DATA, "ERA5_SingleLevels_Hourly_2021_2025-20261016T062349Z-1-001", "ERA5_SingleLevels_Hourly_2021_2025")
BB = os.path.join(DATA, "ERA5_Hourly_2021_2025_N26_W92_S14_E106-20261020T085104Z-1-001", "ERA5_Hourly_2021_2025_N26_W92_S14_E106")
NDRAW = 40
rng = np.random.default_rng(5)

post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
pm = {k: np.mean(post[k], axis=0) for k in ["eps_m", "a_h", "b_h", "n_h", "p", "kappa", "a_r", "b_r", "c_m"]}
draws = rng.choice(len(post["eps_m"]), NDRAW, replace=False)
pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
qe, qs = np.load(os.path.join(WORK, "qm_dewpoint.npy"))
tcwv = np.load(os.path.join(WORK, "tcwv_TH.npy"), mmap_mode="r")
tcwv_t = pd.DatetimeIndex(np.load(os.path.join(WORK, "tcwv_TH_time.npy")))
tpos = pd.Series(np.arange(len(tcwv_t)), index=tcwv_t)


# ---------- daily regimes 2021-2026 at the site ----------
rm = pickle.load(open(os.path.join(WORK, "regime_model.pkl"), "rb"))
site_daily = pd.read_pickle(os.path.join(WORK, "regimes_daily.pkl"))["regime"]
rows = []
for y in range(2021, 2023):
    for mth in range(1, 13):
        ym = f"{y}{mth:02d}"
        u = xr.open_dataset(os.path.join(BB, "u850", f"era5_u850_N26W92S14E106_{ym}.nc"))["u850"].sel(latitude=20.0, longitude=100.0)
        v = xr.open_dataset(os.path.join(BB, "v850", f"era5_v850_N26W92S14E106_{ym}.nc"))["v850"].sel(latitude=20.0, longitude=100.0)
        c = xr.open_dataset(os.path.join(TH, "tcc", f"era5_tcc_TH_{ym}.nc"))["tcc"].sel(latitude=20.0, longitude=100.0)
        t = pd.DatetimeIndex(u["time"].values)
        w = tcwv[tpos.reindex(t).values.astype(int), 4, 12]
        rows.append(pd.DataFrame({"u850": u.values, "v850": v.values, "tcwv": w, "tcc": c.values}, index=t))
f = pd.concat(rows)
f.index = f.index + pd.Timedelta(hours=7)
d = f.resample("1D").mean().dropna()
lab = rm["gmm"].predict(rm["scaler"].transform(d[rm["feat"]].values))
reg_early = pd.Series([rm["remap"][l] for l in lab], index=d.index)
regime_day = pd.concat([reg_early, site_daily]).sort_index()
regime_day = regime_day[~regime_day.index.duplicated(keep="last")].astype(int)

# ---------- inversion index conditional on (w, N) at the site ----------
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
h = hr.loc[hr["night"] & hr[["dTinv", "tcwv", "tcc"]].notna().all(axis=1)]
A = np.column_stack([np.ones(len(h)), h["tcwv"], h["tcc"], h["tcwv"] * h["tcc"]])
beta, *_ = np.linalg.lstsq(A, h["dTinv"].values, rcond=None)
s_inv = float(np.std(h["dTinv"].values - A @ beta))
r2_inv = float(1 - np.var(h["dTinv"].values - A @ beta) / np.var(h["dTinv"].values))
print("dTinv | w,N: beta", beta.round(3), "resid sd", round(s_inv, 2), "R2", round(r2_inv, 3))
# low-cloud share is not in the national files: marginalised the same way
hl = h.loc[h["lcc"].notna()]
Al = np.column_stack([np.ones(len(hl)), hl["tcwv"], hl["tcc"], hl["tcwv"] * hl["tcc"]])
beta_l, *_ = np.linalg.lstsq(Al, hl["lcc"].values, rcond=None)
s_l = float(np.std(hl["lcc"].values - Al @ beta_l))
print("lcc | w,N: beta", beta_l.round(3), "resid sd", round(s_l, 3))

def neff(w, tc, c_m, noise=0.0):
    l = np.clip(beta_l[0] + beta_l[1] * w + beta_l[2] * tc + beta_l[3] * w * tc + noise, 0, None)
    l = np.minimum(l, tc)
    return l + c_m * (tc - l)


lat = np.arange(21.0, 4.99, -0.25)
lon = np.arange(97.0, 106.01, 0.25)
LAT = np.radians(lat)[:, None]


def night_mask(times):
    doy = times.dayofyear.values
    dec = pvlib.solarposition.declination_spencer71(doy)
    eot = pvlib.solarposition.equation_of_time_spencer71(doy)
    hours = times.hour.values + times.minute.values / 60
    ha = np.radians((hours[:, None] - 12) * 15 + lon[None, :] + eot[:, None] / 4)      # (t, lon)
    cosz = (np.sin(LAT)[None] * np.sin(dec)[:, None, None]
            + np.cos(LAT)[None] * np.cos(dec)[:, None, None] * np.cos(ha)[:, None, :])
    return np.degrees(np.arccos(np.clip(cosz, -1, 1))) > 100.0


def eps_allsky(w, N, dT, a, b, p, kappa):
    ecl = 1 - (1 + w) * np.exp(-np.sqrt(np.clip(a + b * w, 1e-6, None)))
    Np = np.clip(N, 0, 1) ** p
    return ecl * (1 - Np) + Np * (1 + kappa * dT), ecl


def qmap(x):
    y = np.interp(x, qe, qs)
    y = np.where(x < qe[0], x + (qs[0] - qe[0]), y)
    return np.where(x > qe[-1], x + (qs[-1] - qe[-1]), y)


def ts_dry(Ta, eps, eps_m, h_c):
    T = Ta.copy()
    for _ in range(5):
        f = (eps_m * SIGMA * (Fs * (T ** 4 - eps * Ta ** 4) + (1 - Fs) * (T ** 4 - Ta ** 4))
             + EPS_B * SIGMA * (T ** 4 - Ta ** 4) + h_c * (T - Ta))
        T = T - f / (4 * (eps_m + EPS_B) * SIGMA * T ** 3 + h_c)
    return T


ym_list = [f"{y}{m:02d}" for y in range(2021, 2026) for m in range(1, 13)]
prc_m = np.full((len(ym_list), 65, 37), np.nan, np.float32)
prc_sd = np.full_like(prc_m, np.nan)
eps_mm = np.full_like(prc_m, np.nan)
dew_qm = np.zeros((5, 65, 37), np.float32)
dew_raw = np.zeros((5, 65, 37), np.float32)
hc_ref = pm["a_h"] + pm["b_h"] * 1.0 ** pm["n_h"]
for i, ym in enumerate(ym_list):
    t2 = xr.open_dataset(os.path.join(TH, "2t", f"era5_2t_TH_{ym}.nc"))["2t"].values.astype(np.float64)
    d2 = xr.open_dataset(os.path.join(TH, "2d", f"era5_2d_TH_{ym}.nc"))["2d"].values.astype(np.float64) - 273.15
    tc = xr.open_dataset(os.path.join(TH, "tcc", f"era5_tcc_TH_{ym}.nc"))["tcc"].values.astype(np.float64)
    times = pd.DatetimeIndex(xr.open_dataset(os.path.join(TH, "2t", f"era5_2t_TH_{ym}.nc"))["time"].values)
    w = tcwv[tpos.reindex(times).values.astype(int)].astype(np.float64)
    night = night_mask(times)
    r = regime_day.reindex((times + pd.Timedelta(hours=7)).normalize()).ffill().bfill().values.astype(int)
    mu_dT = beta[0] + beta[1] * w + beta[2] * tc + beta[3] * w * tc
    eps, _ = eps_allsky(w, neff(w, tc, pm["c_m"]), mu_dT, pm["a_r"][r][:, None, None], pm["b_r"][r][:, None, None], pm["p"], pm["kappa"])
    nn = night.sum(0)
    prc = SIGMA * t2 ** 4 * (1 - eps)
    prc_m[i] = np.where(night, prc, 0).sum(0) / nn
    eps_mm[i] = np.where(night, eps, 0).sum(0) / nn
    acc = []
    for j in draws:
        dT = mu_dT + s_inv * rng.standard_normal(mu_dT.shape)
        e_j, _ = eps_allsky(w, neff(w, tc, post["c_m"][j], s_l * rng.standard_normal(w.shape)), dT, post["a_r"][j][r][:, None, None], post["b_r"][j][r][:, None, None],
                            post["p"][j], post["kappa"][j])
        acc.append(np.where(night, SIGMA * t2 ** 4 * (1 - e_j), 0).sum(0) / nn)
    prc_sd[i] = np.std(acc, axis=0)
    # dew potential: reference module, wind fixed at 1 m s-1
    Ts = ts_dry(t2, eps, pm["eps_m"], hc_ref) - 273.15
    Ta_c = t2 - 273.15
    Td_q = np.minimum(qmap(d2), Ta_c)
    yi = int(ym[:4]) - 2021
    dew_qm[yi] += (night & (Ts < Td_q)).sum(0)
    dew_raw[yi] += (night & (Ts < d2)).sum(0)
    print(ym, "P_rc site cell %.1f W m-2" % prc_m[i, 4, 12], flush=True)

# ---------- clear-sky emissivity maps to October 2026 (tcwv only) ----------
mon = tcwv_t.to_period("M")
ecl_months = mon.unique().sort_values()
ecl_m = np.full((len(ecl_months), 65, 37), np.nan, np.float32)
for i, mo in enumerate(ecl_months):
    idx = np.flatnonzero(mon == mo)
    times = tcwv_t[idx]
    w = tcwv[idx].astype(np.float64)
    r = regime_day.reindex((times + pd.Timedelta(hours=7)).normalize()).ffill().bfill().values.astype(int)
    _, ecl = eps_allsky(w, np.zeros_like(w), 0.0, pm["a_r"][r][:, None, None], pm["b_r"][r][:, None, None], pm["p"], 0.0)
    night = night_mask(times)
    ecl_m[i] = np.where(night, ecl, 0).sum(0) / night.sum(0)

np.savez(os.path.join(WORK, "national.npz"), lat=lat, lon=lon, ym=np.array(ym_list), prc=prc_m, prc_sd=prc_sd,
         eps=eps_mm, dew_qm=dew_qm, dew_raw=dew_raw, ecl=ecl_m, ecl_months=np.array([str(m) for m in ecl_months]))
json.dump({"beta_inv": beta.tolist(), "s_inv": s_inv, "r2_inv": r2_inv, "beta_lcc": beta_l.tolist(), "s_lcc": s_l, "ndraw": NDRAW,
           "regime_share_2021_2025": regime_day.loc["2021":"2025"].value_counts(normalize=True).sort_index().to_dict()},
          open(os.path.join(WORK, "stats_national.json"), "w"), indent=1)
print("saved")

