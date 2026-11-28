"""External validation at an independent site (Level A): NIST Roof array 1, Gaithersburg, MD (39.14 N; Koppen Cfa).
Protocol, fixed before the evaluation:
  1. Eq. (2) is calibrated on 2015 with the station's own 5-min forcing (plane-of-array irradiance, air temperature, wind;
     ERA5 dew point and pressure, since the station has no humidity sensor), exactly as at the Thai site; eps_m is fixed.
  2. Everything else is transferred unchanged from the Thai calibration (split Y1 -> Y2): closure parameters, wind and
     dew-point quantile maps, regime classifier, envelopes and damage model. Nothing in the closure is refitted.
  3. 2016 is the test year: observed TC-eq against the naive (hourly-ERA5 physics) and the closure ensemble (50 members),
     for the year and for the warm season (May-Sep), together with the 1-Wasserstein distance of rainflow ranges.
  4. A second variant also transfers the Thai physics parameters (no local calibration at all).
Damp heat and time of wetness are not evaluated, because the station has no humidity measurement."""
import importlib
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import wasserstein_distance

import closure as cl
import forcing
from common import NIST, WORK
from m2lib import SKY, clearsky, map_dew, map_wind, metrics, poa, rainflow, simulate_phys

IN = NIST
LAT, LON, TILT, AZIM, TZ = 39.1354, -77.2156, 10.0, 180.0, -5
nat = importlib.import_module("S12_national")
P, QM, RM = nat.P, nat.QM, nat.RM
TH_THAI = nat.TH_PHYS.copy()
EPS_M = TH_THAI[5]
NMEM = 50

# ---------------- station data: units, time zone, quality control, 5-min means ----------------
raw = pd.read_pickle(os.path.join(IN, "nist_roof_1min_2015_2016.pkl"))
rtd = raw[[c for c in raw.columns if c.startswith("rtd_c_avg")]].where(lambda d: (d > -35) & (d < 95))
# drop sensors that disagree persistently with the others (median absolute deviation from the row median)
dev = rtd.sub(rtd.median(1), axis=0).abs().median()
good = dev.index[dev < 3.0]
tm = rtd[good].median(1)
# plane-of-array irradiance: channel 2214 is in W m-2 (channel 2208 is a raw sensor signal, about 1/100 of it)
g = raw["irradiance_poa_o_2214"].astype(float).where(lambda s: (s > -20) & (s < 1500)).clip(lower=0)
ta = raw["temperature_ambient_o_2218"].where(lambda s: (s > -40) & (s < 50))
ws = raw["wind_speed_o_2218"].where(lambda s: (s >= 0) & (s < 40))
# time zone of the logger: shift (h) that best aligns measured POA with clear-sky POA computed in UTC (clear days)
idx = raw.index[(raw.index.month.isin([5, 6, 7, 8])) & (raw.index.year == 2016)][::5]
best = None
for off in (-6, -5, -4, 0):
    t_utc = pd.DatetimeIndex(idx) - pd.Timedelta(hours=off)
    sp_, cs_ = clearsky(t_utc, LAT, LON, 150.0)
    pc = poa(pd.Series(cs_["ghi"].values, t_utc), sp_, t_utc, TILT, AZIM)
    r = np.corrcoef(np.nan_to_num(g.loc[idx].values), np.nan_to_num(pc))[0, 1]
    best = (r, off) if best is None or r > best[0] else best
OFF = best[1]
st = pd.DataFrame({"Tm": tm, "G": g, "Ta": ta, "v": ws})
st.index = st.index - pd.Timedelta(hours=OFF)       # -> UTC
st5 = st.resample("5min").mean()
st5 = st5.loc["2015-01-01 05:00":"2016-12-31 23:55"]
print("RTD sensors kept", list(good), "| clock offset (h)", OFF, "r=%.3f" % best[0], "| 5-min rows", len(st5), flush=True)

# ---------------- ERA5 forcing and covariates (identical code to the Thai national cells) ----------------
h = pd.read_pickle(os.path.join(IN, "era5_openmeteo_2015_2016.pkl")).astype(float)
f5, hc, alt = forcing.build(h, LAT, LON, times5=st5.index, tilt=TILT, azim=AZIM, tz_offset=TZ)
d = forcing.daily_features(hc, tz_offset=TZ).pipe(lambda x: x.fillna(x.mean()))
lab = RM["gmm"].predict(RM["scaler"].transform(d.values))
rser = pd.Series([RM["remap"][int(l)] for l in lab], index=d.index)
key = (forcing.hour_of(st5.index) - pd.Timedelta(hours=1) + pd.Timedelta(hours=TZ)).normalize()
reg = rser.reindex(key).ffill().bfill().values.astype(int)
day = f5["day"].values
ta_e = f5["Ta"].values
td_e = map_dew(f5["Td_raw"].values, ta_e, reg, day, QM["dew"])
v_e = map_wind(f5["ws10"].values, reg, day, QM["wind"])
Tobs = st5["Tm"].values
nanT = np.where(np.isfinite(Tobs), Tobs, np.nan)

# ---------------- step 1: local calibration of Eq. (2) on 2015 (station forcing) ----------------
y15 = st5.index.year == 2015
y16 = st5.index.year == 2016
fst = dict(G=st5["G"].values, Ta=st5["Ta"].values, v=st5["v"].values, Td=np.minimum(f5["Td_raw"].values, st5["Ta"].values),
           p=f5["p"].values)


def run(th, f):
    return simulate_phys(f["G"], f["Ta"], f["v"], f["Td"], f["p"], f5["eps"].values, th, SKY["f_dew"], nanT)


def resid(x5):
    ftr = {k: np.where(y15, v, np.nan) for k, v in fst.items()}
    T, _ = run(np.append(x5, EPS_M), ftr)
    r = T - Tobs
    return np.where(y15 & np.isfinite(r), r, 0.0)[::2]


sol = least_squares(resid, TH_THAI[:5], bounds=([2, 0.4, 0, 0, 0.5], [40, 0.95, 40, 25, 1.2]), x_scale=[5, 0.1, 5, 2, 0.1],
                    diff_step=1e-4, max_nfev=300)
TH_LOC = np.append(sol.x, EPS_M)
T_st, _ = run(TH_LOC, fst)
rm = lambda a, m: float(np.sqrt(np.nanmean((a[m] - Tobs[m]) ** 2)))
print("local theta", TH_LOC.round(3), "station RMSE 2016 %.2f K" % rm(T_st, y16 & np.isfinite(Tobs)), flush=True)


def evaluate(th, tag):
    fe = dict(G=f5["poa"].values, Ta=ta_e, v=v_e, Td=td_e, p=f5["p"].values)
    F, tau = run(th, fe)
    Fcs, _ = run(th, dict(fe, G=f5["poa_cs"].values))
    F = pd.Series(F).interpolate(limit_direction="both").values
    Fcs = pd.Series(Fcs).interpolate(limit_direction="both").values
    Xd, Xn = cl.design(f5["kc5"].values, f5["N"].values, f5["w"].values, f5["sina"].values, reg, v_e, RM["K"])
    Q = cl.prepare(P, F, Fcs, np.nan_to_num(Xd), np.nan_to_num(Xn), day, ta_e, td_e)
    gap = ~np.isfinite(Tobs)
    rain = np.zeros(len(Tobs), bool)
    out = {"era5_RMSE_2016": rm(F, y16 & ~gap)}
    sims = [np.where(gap, np.nan, cl.member_fast(P, Q, tau, reg, 30000 + j)) for j in range(NMEM)]
    for per, m in (("2016", y16), ("warm season May-Sep 2016", y16 & np.isin(st5.index.month, [5, 6, 7, 8, 9]))):
        mloc = (pd.DatetimeIndex(st5.index) + pd.Timedelta(hours=TZ)).normalize()
        days = pd.unique(mloc[m])
        groups = [np.flatnonzero((mloc == dd) & m) for dd in days]
        groups = [gg for gg in groups if len(gg) > 200]

        def tc(T):
            T = np.where(gap, np.nan, T)
            return float(np.sum([metrics(T, ta_e, td_e, rain, [gg])[0][0] for gg in groups]))

        def ranges(T):
            rr, cc = [], []
            for gg in groups:
                y = T[gg]
                r_, _, c_ = rainflow(y[np.isfinite(y)])
                rr.append(r_[r_ >= 1])
                cc.append(c_[r_ >= 1])
            return np.concatenate(rr), np.concatenate(cc)

        o, nv = tc(Tobs), tc(F)
        s = np.array([tc(T) for T in sims])
        r_o, c_o = ranges(np.where(gap, np.nan, Tobs))
        r_n, c_n = ranges(np.where(gap, np.nan, F))
        w1 = []
        for T in sims[:20]:
            r_s, c_s = ranges(T)
            w1.append(wasserstein_distance(r_o, r_s, c_o, c_s))
        out[per] = {"n_days": len(groups), "TC_obs": o, "relerr_naive": nv / o - 1, "relerr_closure": float(np.median(s)) / o - 1,
                    "closure_q05": float(np.quantile(s, 0.05)) / o - 1, "closure_q95": float(np.quantile(s, 0.95)) / o - 1,
                    "W1_naive": float(wasserstein_distance(r_o, r_n, c_o, c_n)), "W1_closure": float(np.median(w1)),
                    "cycles_obs": float(c_o.sum()), "cycles_naive": float(c_n.sum())}
        print(tag, per, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[per].items()}, flush=True)
    return out


res = {"site": {"lat": LAT, "lon": LON, "tilt": TILT, "azimuth": AZIM, "koppen": "Cfa", "module": "Sharp NU-U235F2, mono-Si",
                "clock_offset_h": OFF, "rtd_sensors": list(map(str, good))},
       "theta_local": TH_LOC.tolist(), "station_RMSE_2016": rm(T_st, y16 & np.isfinite(Tobs)),
       "local_physics": evaluate(TH_LOC, "local physics"), "thai_physics": evaluate(TH_THAI, "Thai physics")}
vd, vn, dh = nat.env_vectors(hc)
flag = np.zeros(len(hc), bool)
for nm, V, m_ in (("day", vd, dh), ("night", vn, ~dh)):
    mu, Ci, thr = nat.ENV[nm]
    x = V[m_] - mu
    ok = np.isfinite(x).all(1)
    dd = np.full(len(x), np.inf)
    dd[ok] = np.sqrt(np.einsum("ij,jk,ik->i", x[ok], Ci, x[ok]))
    flag[np.flatnonzero(m_)] = dd > thr
res["share_hours_outside_envelope_2016"] = float(flag[hc.index.year == 2016].mean())
res["max_share_outside_thai_cells"] = float(np.nanmax(np.load(os.path.join(WORK, "national.npz"))["mahal"].mean(1)))
# consistency of the Open-Meteo ERA5 archive with the ERA5 files used in Thailand (site box, March 2025, no downscaling)
import requests
r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params={
    "latitude": 20.0, "longitude": 100.0, "start_date": "2025-03-01", "end_date": "2025-03-31", "models": "era5", "elevation": "nan",
    "wind_speed_unit": "ms", "timezone": "GMT",
    "hourly": "temperature_2m,dew_point_2m,shortwave_radiation,cloud_cover,wind_speed_10m,total_column_integrated_water_vapour"}).json()
om = pd.DataFrame(r["hourly"]).assign(time=lambda x: pd.to_datetime(x["time"])).set_index("time")
ours = pd.read_pickle(os.path.join(WORK, "site_cov_hourly_2023_2026.pkl"))
jj = om.join(ours, how="inner")
chk = {}
for a, b, sc in (("shortwave_radiation", "ssrd", 1.0), ("temperature_2m", "t2m", 1.0), ("dew_point_2m", "d2m", 1.0),
                 ("cloud_cover", "tcc", 0.01), ("total_column_integrated_water_vapour", "tcwv", 0.1), ("wind_speed_10m", "ws10", 1.0)):
    x, y = jj[a].astype(float) * sc, jj[b].astype(float)
    ok = x.notna() & y.notna()
    chk[b] = {"r": float(np.corrcoef(x[ok], y[ok])[0, 1]), "mean_diff": float((x[ok] - y[ok]).mean())}
res["openmeteo_check"] = chk
print("open-meteo check", chk)
res["regime_share_2016"] = (np.bincount(reg[y16], minlength=3) / y16.sum()).tolist()
json.dump(res, open(os.path.join(WORK, "stats_external_nist.json"), "w"), indent=1, default=float)
print("outside envelope %.2f" % res["share_hours_outside_envelope_2016"], "regimes", res["regime_share_2016"])
