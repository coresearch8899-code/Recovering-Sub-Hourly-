"""Site dataset at 5-min resolution (Section 2.2): station record, ERA5 forcing, clear-sky index,
monsoon regimes (GMM on tcwv, tcc and k_c; BIC) and the train-year quantile mappings."""
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from common import SITE_LAT, SITE_LON, SPLITS, WORK, Y1, Y2, inp
import forcing
from m2lib import map_wind

st = pd.read_pickle(inp("station_5min_proc.pkl"))     # UTC, logger clock corrected (-20 min)
era = pd.read_pickle(inp("era5_site_hourly.pkl"))
stats = {}

# ---------------- hourly ERA5 at the site, 2023-2026 ----------------
h = pd.DataFrame({"ssrd": era["ssrd"], "t2m": era["t2m"] - 273.15, "d2m": era["d2m"] - 273.15,
                  "ws10": np.hypot(era["u10"], era["v10"]), "tcc": era["tcc"], "tcwv": era["tcwv"],
                  "sp": era["sp"] / 100.0, "tp": era["tp"], "lcc": era["lcc"], "blh": era["blh"]})
h = h.loc["2023-01-01 01:00":]
f_all, hc_all, alt = forcing.build(h, SITE_LAT, SITE_LON, alt=400.0)
hc_all["lcc"] = 0.5 * (h["lcc"] + h["lcc"].shift(1)).bfill()
hc_all["blh"] = 0.5 * (h["blh"] + h["blh"].shift(1)).bfill()
print("forcing built", f_all.shape)

# ---------------- monsoon regimes (Section 2.2.3) ----------------
daily = forcing.daily_features(hc_all).dropna()
sc = StandardScaler().fit(daily.values)
X = sc.transform(daily.values)
bic, models = {}, {}
for k in range(1, 9):
    models[k] = GaussianMixture(k, covariance_type="full", n_init=10, random_state=42).fit(X)
    bic[k] = float(models[k].bic(X))
# BIC falls monotonically for this sample size; K is taken at the first elbow, i.e. the smallest K
# for which adding one more component gains less than a quarter of the previous BIC gain
gain = {k: bic[k - 1] - bic[k] for k in range(2, 9)}
K = min(k for k in range(2, 8) if gain[k + 1] < 0.25 * gain[k])
g = models[K]
lab = g.predict(X)
order = np.argsort([daily["kc"].values[lab == r].mean() for r in range(K)])[::-1]   # clearest first
remap = {int(o): i for i, o in enumerate(order)}
daily["regime"] = [remap[int(l)] for l in lab]
summ = daily.groupby("regime").agg(n=("kc", "size"), tcwv=("tcwv", "mean"), tcc=("tcc", "mean"), kc=("kc", "mean"))
months = daily.groupby([daily["regime"], daily.index.month]).size().unstack(fill_value=0)
print("BIC", {k: round(v) for k, v in bic.items()}, "K", K)
print(summ.round(3))
print(months)
pickle.dump({"scaler": sc, "gmm": g, "remap": remap, "K": K}, open(os.path.join(WORK, "regime_model.pkl"), "wb"))
stats["regimes"] = {"bic": bic, "K": K, "summary": summ.round(4).reset_index().to_dict("list"),
                    "months": {int(r): months.loc[r].to_dict() for r in months.index}}

# ---------------- 5-min site table over the station record ----------------
t5 = st.index[(st.index >= Y1[0]) & (st.index < Y2[1])]
f5 = f_all.reindex(t5)
hours = forcing.hour_of(t5)
s5 = pd.DataFrame({"Tm": st["Tm"].reindex(t5).values, "Ta_st": st["Ta"].reindex(t5).values, "v_st": st["v"].reindex(t5).values,
                   "Td_st": st["Td"].reindex(t5).values, "RH_st": st["RH"].reindex(t5).values, "p_st": st["p"].reindex(t5).values,
                   "poa_st": st["G_poa"].reindex(t5).values, "ghi_st": st["G_ghi"].reindex(t5).values}, index=t5)
s5 = s5.join(f5)
dkey = (hours - pd.Timedelta(hours=1) + pd.Timedelta(hours=7)).normalize()
s5["regime"] = daily["regime"].reindex(dkey).values
s5["rain"] = hc_all["rain"].reindex(hours).fillna(False).values.astype(bool)
s5["hour"] = hours
print("5-min table", s5.shape, "missing Tm", int(s5["Tm"].isna().sum()))

# ---------------- hourly station aggregates and quantile mappings ----------------
hs = s5[["Tm", "v_st", "Td_st", "RH_st", "ghi_st"]].groupby(s5["hour"]).mean()
hs = hs.join(hc_all, how="left")
hs["regime"] = daily["regime"].reindex((hs.index - pd.Timedelta(hours=1) + pd.Timedelta(hours=7)).normalize()).values
q = np.linspace(0.01, 0.99, 99)


def qm_fit(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return np.quantile(x[ok], q), np.quantile(y[ok], q)


maps = {}
for name, (tr, te) in SPLITS.items():
    trn = (hs.index >= tr[0]) & (hs.index < tr[1])
    wmap = {}
    for r in range(K):
        for dn in (True, False):
            sel = trn & (hs["regime"] == r) & (hs["dayh"] == dn)
            wmap[(r, dn)] = qm_fit(hs.loc[sel, "ws10"].values, hs.loc[sel, "v_st"].values)
    # dew point: all hours (saturated hours carry the companion-study substitution, capped at T_a),
    # conditioned on regime and day/night as for wind
    dmap = {}
    for r in range(K):
        for dn in (True, False):
            sel = trn & (hs["regime"] == r) & (hs["dayh"] == dn)
            dmap[(r, dn)] = qm_fit(hs.loc[sel, "d2m"].values, hs.loc[sel, "Td_st"].values)
    maps[name] = {"wind": wmap, "dew": dmap}
    # r between hourly ERA5 and rooftop wind, before and after mapping (test year)
    tst = (hs.index >= te[0]) & (hs.index < te[1])
    vm = map_wind(hs["ws10"].values, hs["regime"].values, hs["dayh"].values, wmap)
    ok = tst & np.isfinite(vm) & hs["v_st"].notna()
    stats[f"wind_{name}"] = {"r_raw": float(np.corrcoef(hs.loc[ok, "ws10"], hs.loc[ok, "v_st"])[0, 1]),
                             "mean_raw": float(hs.loc[ok, "ws10"].mean()), "mean_st": float(hs.loc[ok, "v_st"].mean()),
                             "mean_mapped": float(np.nanmean(vm[ok])),
                             "bias_raw": float((hs.loc[ok, "ws10"] - hs.loc[ok, "v_st"]).mean()),
                             "bias_mapped": float(np.nanmean(vm[ok] - hs.loc[ok, "v_st"].values))}
pickle.dump({"maps": maps, "q": q}, open(os.path.join(WORK, "qmaps.pkl"), "wb"))
stats["n_5min"] = int(len(s5))
stats["share_missing_Tm"] = float(s5["Tm"].isna().mean())
stats["n_days_y1"] = int(((s5.index >= Y1[0]) & (s5.index < Y1[1])).sum() / 288)
stats["n_days_y2"] = int(((s5.index >= Y2[0]) & (s5.index < Y2[1])).sum() / 288)
stats["kc_site_mean_day"] = float(hc_all.loc[hc_all["dayh"], "kc"].mean())
# ERA5 hourly GHI against station hourly GHI (daylight)
ok = hs["dayh"] & hs["ghi_st"].notna() & hs["ssrd"].notna()
stats["ghi_r"] = float(np.corrcoef(hs.loc[ok, "ssrd"], hs.loc[ok, "ghi_st"])[0, 1])
stats["ghi_bias"] = float((hs.loc[ok, "ssrd"] - hs.loc[ok, "ghi_st"]).mean())
stats["ghi_mean_st"] = float(hs.loc[ok, "ghi_st"].mean())
print(json.dumps({k: v for k, v in stats.items() if k != "regimes"}, indent=1))

s5.to_pickle(os.path.join(WORK, "site5.pkl"))
hs.to_pickle(os.path.join(WORK, "site_hourly.pkl"))
hc_all.to_pickle(os.path.join(WORK, "site_cov_hourly_2023_2026.pkl"))
daily.to_pickle(os.path.join(WORK, "regimes_daily.pkl"))
json.dump(stats, open(os.path.join(WORK, "stats_site.json"), "w"), indent=1, default=str)
