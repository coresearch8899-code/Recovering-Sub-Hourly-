"""Post-registration check of the physical envelopes at the external site (NIST roof, 2016): share of observed daytime
records above the clear-sky ceiling F_cs + delta_cs and below the air-temperature floor T_a + delta_a, with the Thai offsets
(closure_fwd) and the local physics of S16_nist_external.py; also the share of simulated (unclipped) member values beyond them.
Data preparation is identical to S16_nist_external.py."""
import importlib
import json
import os

import numpy as np
import pandas as pd

import closure as cl
import forcing
from common import NIST, WORK
from m2lib import SKY, map_dew, map_wind, metrics, simulate_phys

IN = NIST
LAT, LON, TILT, AZIM, TZ = 39.1354, -77.2156, 10.0, 180.0, -5
nat = importlib.import_module("S12_national")
P, QM, RM = nat.P, nat.QM, nat.RM
EXT = json.load(open(os.path.join(WORK, "stats_external_nist.json")))
TH_LOC = np.array(EXT["theta_local"])
OFF = EXT["site"]["clock_offset_h"]

raw = pd.read_pickle(os.path.join(IN, "nist_roof_1min_2015_2016.pkl"))
rtd = raw[[c for c in raw.columns if c.startswith("rtd_c_avg")]].where(lambda d: (d > -35) & (d < 95))
tm = rtd[EXT["site"]["rtd_sensors"]].median(1)
g = raw["irradiance_poa_o_2214"].astype(float).where(lambda s: (s > -20) & (s < 1500)).clip(lower=0)
ta = raw["temperature_ambient_o_2218"].where(lambda s: (s > -40) & (s < 50))
ws = raw["wind_speed_o_2218"].where(lambda s: (s >= 0) & (s < 40))
st = pd.DataFrame({"Tm": tm, "G": g, "Ta": ta, "v": ws})
st.index = st.index - pd.Timedelta(hours=OFF)
st5 = st.resample("5min").mean().loc["2015-01-01 05:00":"2016-12-31 23:55"]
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
fe = dict(G=f5["poa"].values, Ta=ta_e, v=v_e, Td=td_e, p=f5["p"].values)
run = lambda th, f: simulate_phys(f["G"], f["Ta"], f["v"], f["Td"], f["p"], f5["eps"].values, th, SKY["f_dew"], Tobs)
F, tau = run(TH_LOC, fe)
Fcs, _ = run(TH_LOC, dict(fe, G=f5["poa_cs"].values))
F = pd.Series(F).interpolate(limit_direction="both").values
Fcs = pd.Series(Fcs).interpolate(limit_direction="both").values
y16 = st5.index.year == 2016
m = y16 & day & np.isfinite(Tobs) & np.isfinite(ta_e)
res = {"n_day_records_2016": int(m.sum()), "ceil": P["ceil"], "floor": P["floor"],
       "obs_above_ceiling": float(np.mean((Tobs > Fcs + P["ceil"])[m])), "obs_below_floor": float(np.mean((Tobs < ta_e + P["floor"])[m]))}
for sm in ("summer May-Sep", "winter Nov-Feb"):
    mm = m & (np.isin(st5.index.month, [5, 6, 7, 8, 9]) if sm.startswith("summer") else np.isin(st5.index.month, [11, 12, 1, 2]))
    res[sm] = {"obs_above_ceiling": float(np.mean((Tobs > Fcs + P["ceil"])[mm])), "obs_below_floor": float(np.mean((Tobs < ta_e + P["floor"])[mm]))}
# how far the observations go beyond the envelopes (95th percentile of the excess, K)
exc = (Tobs - Fcs - P["ceil"])[m]
res["obs_excess_above_ceiling_p95_K"] = float(np.quantile(exc[exc > 0], 0.95)) if (exc > 0).any() else 0.0
Xd, Xn = cl.design(f5["kc5"].values, f5["N"].values, f5["w"].values, f5["sina"].values, reg, v_e, RM["K"])
Q = cl.prepare(P, F, Fcs, np.nan_to_num(Xd), np.nan_to_num(Xn), day, ta_e, td_e)
up, lo = [], []
for j in range(20):
    _, S, E, _ = cl.member_fast(P, Q, tau, reg, 30000 + j, return_parts=True)
    raw_ = F + S + E
    up.append(np.mean((raw_ > Q["cap"])[m]))
    lo.append(np.mean((raw_ < Q["floor"])[m]))
res["sim_clipped_above"], res["sim_clipped_below"] = float(np.median(up)), float(np.median(lo))

# local recalibration of the two envelope offsets only (99.5th / 0.5th percentiles of the 2015 observations), evaluated on 2016
# with the TC-eq definition of S16_nist_external.py (rainflow within local days, days with more than 200 records)
y15 = st5.index.year == 2015
m15 = y15 & day & np.isfinite(Tobs) & np.isfinite(ta_e)
loc = {"ceil": float(np.quantile((Tobs - Fcs)[m15], 0.995)), "floor": float(np.quantile((Tobs - ta_e)[m15], 0.005))}
gap = ~np.isfinite(Tobs)
mloc = (pd.DatetimeIndex(st5.index) + pd.Timedelta(hours=TZ)).normalize()
groups = [gg for gg in (np.flatnonzero((mloc == dd) & y16) for dd in pd.unique(mloc[y16])) if len(gg) > 200]


def tc_days(T):
    T = np.where(gap, np.nan, T)
    return float(np.sum([metrics(T, ta_e, td_e, np.zeros(len(T), bool), [gg])[0][0] for gg in groups]))


o = tc_days(Tobs)
for lab_, PP in (("thai_envelopes", P), ("local_envelopes", dict(P, **loc)), ("no_ceiling", dict(P, ceil=np.inf))):
    QQ = cl.prepare(PP, F, Fcs, np.nan_to_num(Xd), np.nan_to_num(Xn), day, ta_e, td_e)
    s = np.array([tc_days(cl.member_fast(PP, QQ, tau, reg, 30000 + j)) for j in range(50)])
    res[lab_] = {"relerr_closure": float(np.median(s)) / o - 1, "q05": float(np.quantile(s, 0.05)) / o - 1,
                 "q95": float(np.quantile(s, 0.95)) / o - 1}
res["local_offsets_2015"] = loc
res["obs_above_local_ceiling_2016"] = float(np.mean((Tobs > Fcs + loc["ceil"])[m]))
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(WORK, "stats_nist_envelope.json"), "w"), indent=1)
