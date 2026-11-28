"""Station pre-processing: solar geometry, tilt inference, dew point, derivative,
hourly aggregation and merging with ERA5 (Section 2.3)."""
import json
import os

import numpy as np
import pandas as pd
import pvlib
from scipy.signal import savgol_filter

from common import (CLOCK_CORR_MIN, SITE_ALT, SITE_LAT, SITE_LON, TZ_OFFSET_H, WORK, dewpoint)

st = pd.read_pickle(os.path.join(WORK, "station_5min.pkl"))
era = pd.read_pickle(os.path.join(WORK, "era5_site_hourly.pkl"))
st.index = st.index - pd.Timedelta(hours=TZ_OFFSET_H) + pd.Timedelta(minutes=CLOCK_CORR_MIN)  # -> true UTC
st = st[~st.index.duplicated()]
st = st.reindex(pd.date_range(st.index[0].ceil("1h"), st.index[-1], freq="5min"))
st.index.name = "time_utc"
stats = {}

# --- clock check: centroid of mean diurnal GHI should sit near local solar noon ---
loc = pvlib.location.Location(SITE_LAT, SITE_LON, altitude=SITE_ALT)
sp = loc.get_solarposition(st.index, method="nrel_numpy")
st["sza"] = sp["zenith"].values
g = st["G_ghi"].groupby(st.index.hour * 60 + st.index.minute).mean()
centroid = (g * g.index).sum() / g.sum() / 60.0
sz = st["sza"].groupby(st.index.hour * 60 + st.index.minute).mean()
noon = sz.idxmin() / 60.0
stats["ghi_centroid_utc_h"] = round(float(centroid), 3)
stats["solar_noon_utc_h"] = round(float(noon), 3)
print("GHI centroid (UTC h) %.2f, solar noon (UTC h) %.2f" % (centroid, noon))

# --- tilt and azimuth by transposition fit on clear-sky 5-min samples ---
cs = loc.get_clearsky(st.index, model="ineichen")
day = (st["sza"] < 70) & st["G_ghi"].notna() & st["G_poa"].notna()
kc = st["G_ghi"] / cs["ghi"]
tcc5 = era["tcc"].reindex(st.index, method="nearest", tolerance=pd.Timedelta("31min"))
clear = day & kc.between(0.85, 1.10) & (tcc5 < 0.1)
sub = st.loc[clear]
erbs = pvlib.irradiance.erbs(sub["G_ghi"], sub["sza"], sub.index)
dni_extra = pvlib.irradiance.get_extra_radiation(sub.index)
saz = sp.loc[clear, "azimuth"]
# the two pyranometers need not share a calibration, so a free gain is fitted with
# each (tilt, azimuth) pair; the geometry then comes from the shape of the ratio
# clock already corrected; the residual shift is kept at zero (range left for checking)
best = (np.inf, None, None, None, None)
grid = []
obs = sub["G_poa"].values
for shift in [0]:
    spx = loc.get_solarposition(sub.index + pd.Timedelta(minutes=shift), method="nrel_numpy")
    zen, azs = pd.Series(spx["zenith"].values, sub.index), pd.Series(spx["azimuth"].values, sub.index)
    er = pvlib.irradiance.erbs(sub["G_ghi"], zen, sub.index)
    for tilt in np.arange(0, 25.5, 0.5):
        for azi in np.arange(0, 360, 5):
            poa = pvlib.irradiance.get_total_irradiance(
                tilt, azi, zen, azs, er["dni"], sub["G_ghi"], er["dhi"],
                dni_extra=dni_extra, model="perez", albedo=0.2)["poa_global"].values
            m = np.isfinite(poa)
            gain = float(np.sum(poa[m] * obs[m]) / np.sum(poa[m] ** 2))
            rmse = float(np.sqrt(np.mean((gain * poa[m] - obs[m]) ** 2)))
            grid.append((shift, tilt, azi, gain, rmse))
            if rmse < best[0]:
                best = (rmse, tilt, azi, gain, shift)
print("best (rmse, tilt, azimuth, gain, clock shift min):", best)
stats["clock_shift_min"] = int(best[4])
ratio = (sub["G_poa"] / sub["G_ghi"]).median()
# seasonal clear-sky ratio, the signature of a south-facing tilt
rat_m = (sub["G_poa"] / sub["G_ghi"]).groupby(sub.index.month).median()
hcen = sub.index.hour + sub.index.minute / 60
am_pm = float((sub.loc[hcen < 5.33, "G_poa"] / sub.loc[hcen < 5.33, "G_ghi"]).median()
              - (sub.loc[hcen > 5.33, "G_poa"] / sub.loc[hcen > 5.33, "G_ghi"]).median())
stats.update(tilt_fit=float(best[1]), azimuth_fit=float(best[2]), tilt_gain=round(best[3], 3),
             tilt_rmse=round(best[0], 1), n_clear_tilt=int(clear.sum()), poa_ghi_ratio_clear=round(float(ratio), 3),
             ratio_by_month={int(k): round(float(v), 3) for k, v in rat_m.items()}, ratio_am_minus_pm=round(am_pm, 3))
# clock check on clear samples only
gc = sub["G_ghi"].groupby(sub.index.hour * 60 + sub.index.minute).mean()
stats["ghi_centroid_clear_utc_h"] = round(float((gc * gc.index).sum() / gc.sum() / 60.0), 3)
pd.DataFrame(grid, columns=["shift", "tilt", "azimuth", "gain", "rmse"]).to_csv(os.path.join(WORK, "tilt_grid.csv"), index=False)
print("tilt fit:", best, "clear samples", int(clear.sum()), "POA/GHI", round(float(ratio), 3))

# --- dew point and derivative at 5 min ---
st["Td_st"] = dewpoint(st["Ta"], st["RH"])
st["sat"] = st["RH"] >= 99.95
Tm_f = st["Tm"].interpolate(limit=2)
seg = Tm_f.isna().cumsum()
dT = pd.Series(np.nan, index=st.index)
for _, s in Tm_f.groupby(seg):
    s = s.dropna()
    if len(s) >= 5:
        dT.loc[s.index] = savgol_filter(s.values, 5, 2, deriv=1, delta=300.0)
st["dTdt"] = dT                                         # K s-1
st["night"] = st["sza"] > 100.0

# --- hourly aggregation (interval ending at the stamp, same as ERA5 accumulations) ---
agg_cols = ["Tm", "Ta", "RH", "p", "v", "G_ghi", "G_poa", "Td_st", "dTdt"]
rs = st[agg_cols].resample("1h", label="right", closed="right")
hr = rs.mean()
hr["n_valid"] = st[["Tm", "Ta", "RH", "v"]].notna().all(axis=1).resample("1h", label="right", closed="right").sum()
hr["night"] = st["night"].resample("1h", label="right", closed="right").min().astype(bool)
hr["sat_frac"] = st["sat"].resample("1h", label="right", closed="right").mean()
hr["sza"] = st["sza"].resample("1h", label="right", closed="right").mean()

# ERA5: instantaneous fields -> interval mean of the two bounding analyses
inst = ["tcwv", "tcc", "lcc", "t2m", "d2m", "sp", "u10", "v10", "blh", "t925", "t850", "u850", "v850"]
e = era.copy()
e[inst] = 0.5 * (era[inst] + era[inst].shift(1))
hr = hr.join(e, how="left")
hr["t2m"] -= 273.15
hr["d2m"] -= 273.15
hr["dTinv"] = hr["t925"] - (hr["t2m"] + 273.15)
hr["ws10"] = np.hypot(hr["u10"], hr["v10"])

# rain screen: tp > 0.1 mm h-1 plus the two following hours
wet = hr["tp"] > 0.1
hr["rain_flag"] = wet | wet.shift(1, fill_value=False) | wet.shift(2, fill_value=False)

# --- dew-point substitution by quantile mapping of ERA5 d2m onto station Td ---
unsat = (hr["sat_frac"] == 0) & hr["Td_st"].notna() & hr["d2m"].notna()
q = np.linspace(0.005, 0.995, 199)
qe = np.quantile(hr.loc[unsat, "d2m"], q)
qs = np.quantile(hr.loc[unsat, "Td_st"], q)
np.save(os.path.join(WORK, "qm_dewpoint.npy"), np.vstack([qe, qs]))


def qmap(x):
    x = np.asarray(x, float)
    y = np.interp(x, qe, qs)
    lo, hi = x < qe[0], x > qe[-1]
    y[lo] = x[lo] + (qs[0] - qe[0])
    y[hi] = x[hi] + (qs[-1] - qe[-1])
    return y


hr["Td_qm"] = qmap(hr["d2m"])
hr["Td_raw"] = hr["d2m"]
hr["Td"] = np.where(hr["sat_frac"] > 0, np.minimum(hr["Td_qm"], hr["Ta"]), hr["Td_st"])
stats["dew_sat_share_5min"] = round(float(st["sat"].mean() * 100), 2)
stats["qm_mean_shift_K"] = round(float((hr.loc[unsat, "Td_st"] - hr.loc[unsat, "d2m"]).mean()), 2)

# 5-min dew point used in the state-space stage
td_h = hr["Td"].reindex(st.index).bfill(limit=11)
st["Td"] = np.where(st["sat"], np.minimum(td_h, st["Ta"]), st["Td_st"])

# --- station versus ERA5 wind ---
ok = hr["v"].notna() & hr["ws10"].notna()
stats["r_wind_station_era5"] = round(float(np.corrcoef(hr.loc[ok, "v"], hr.loc[ok, "ws10"])[0, 1]), 3)

hr["valid"] = (hr["n_valid"] >= 10) & hr[["Tm", "Ta", "v", "dTdt", "Td", "tcwv", "tcc", "strd", "dTinv"]].notna().all(axis=1)
hr["use"] = hr["valid"] & hr["night"] & ~hr["rain_flag"]
stats.update(hours_total=int(len(hr)), hours_night=int(hr["night"].sum()),
             hours_night_valid=int((hr["night"] & hr["valid"]).sum()),
             hours_rain_removed=int((hr["night"] & hr["valid"] & hr["rain_flag"]).sum()),
             hours_used=int(hr["use"].sum()))
print(json.dumps(stats, indent=1))
hr.to_pickle(os.path.join(WORK, "hourly.pkl"))
st.to_pickle(os.path.join(WORK, "station_5min_proc.pkl"))
json.dump(stats, open(os.path.join(WORK, "stats_preprocess.json"), "w"), indent=1)
