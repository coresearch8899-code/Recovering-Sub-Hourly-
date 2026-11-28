"""Independent clock check: lag that best aligns measured GHI with the Ineichen
clear-sky GHI on clear days (no use of the POA sensor)."""
import os

import numpy as np
import pandas as pd
import pvlib

from common import SITE_ALT, SITE_LAT, SITE_LON, TZ_OFFSET_H, WORK

st = pd.read_pickle(os.path.join(WORK, "station_5min.pkl"))
st.index = st.index - pd.Timedelta(hours=TZ_OFFSET_H)
loc = pvlib.location.Location(SITE_LAT, SITE_LON, altitude=SITE_ALT)
g = st["G_ghi"]
res = []
for shift in range(-60, 61, 2):
    t = st.index + pd.Timedelta(minutes=shift)
    cs = pd.Series(loc.get_clearsky(t, model="ineichen")["ghi"].values, st.index)
    res.append((shift, cs))
# clear days: daily energy ratio and small 5-min variability, judged at zero shift
cs0 = res[30][1]
day = (g.index + pd.Timedelta(hours=TZ_OFFSET_H)).normalize()
kd = g.groupby(day).sum() / cs0.groupby(day).sum()
var = (g - cs0).abs().groupby(day).mean() / cs0.groupby(day).mean()
clear_days = kd[(kd > 0.75) & (var < 0.20)].index
m = day.isin(clear_days) & g.notna()
out = []
for shift, cs in res:
    d = g[m] - cs[m] * (g[m].sum() / cs[m].sum())
    out.append((shift, float(np.sqrt((d ** 2).mean()))))
o = pd.DataFrame(out, columns=["shift_min", "rmse"])
print("clear days:", len(clear_days))
print(o.loc[o["rmse"].idxmin()])
# symmetry check: half-energy time minus solar noon on clear days
sp = loc.get_solarposition(st.index[m], method="nrel_numpy")
half = []
for dd in clear_days:
    gd = g[day == dd].dropna()
    c = gd.cumsum() / gd.sum()
    t_half = c.index[np.searchsorted(c.values, 0.5)]
    z = loc.get_solarposition(pd.date_range(dd - pd.Timedelta(hours=TZ_OFFSET_H), periods=288, freq="5min"), method="nrel_numpy")["zenith"]
    half.append((t_half - z.idxmin()).total_seconds() / 60)
print("half-energy minus solar noon (min): median %.1f, IQR %.1f..%.1f" % tuple(np.percentile(half, [50, 25, 75])))
o.to_csv(os.path.join(WORK, "clock_check.csv"), index=False)
import json
q = np.percentile(half, [25, 50, 75])
json.dump({"clear_days": int(len(clear_days)), "best_shift_min": int(o.loc[o["rmse"].idxmin(), "shift_min"]),
           "half_energy_offset_min_q25_q50_q75": [float(x) for x in q]}, open(os.path.join(WORK, "stats_clock.json"), "w"), indent=1)



