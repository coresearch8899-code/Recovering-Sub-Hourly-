"""Objective monsoon regimes from daily ERA5 (u850, v850, tcwv, tcc): GMM + BIC."""
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from common import WORK

hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
era = pd.read_pickle(os.path.join(WORK, "era5_site_hourly.pkl"))
feat = ["u850", "v850", "tcwv", "tcc"]
loc = era[feat].copy()
loc.index = loc.index + pd.Timedelta(hours=7)          # local calendar days
daily = loc.resample("1D").mean().dropna()
sc = StandardScaler().fit(daily.values)
X = sc.transform(daily.values)

bic = {}
models = {}
for k in range(1, 9):
    g = GaussianMixture(k, covariance_type="full", n_init=10, random_state=42).fit(X)
    bic[k] = g.bic(X)
    models[k] = g
print({k: round(v, 1) for k, v in bic.items()})
k_bic = min(bic, key=bic.get)
# accept the BIC choice only up to four regimes; beyond that the extra clusters split
# the same circulation state and lose a distinct physical reading
K = k_bic if k_bic <= 4 else 4
gmm = models[K]
lab = gmm.predict(X)
# order regimes by mean precipitable water (driest first)
order = np.argsort([daily["tcwv"].values[lab == r].mean() for r in range(K)])
remap = {old: new for new, old in enumerate(order)}
daily["regime"] = [remap[l] for l in lab]
summ = daily.groupby("regime").agg(n=("tcwv", "size"), u850=("u850", "mean"), v850=("v850", "mean"),
                                    tcwv=("tcwv", "mean"), tcc=("tcc", "mean"))
months = daily.groupby([daily["regime"], daily.index.month]).size().unstack(fill_value=0)
print("K_bic", k_bic, "K used", K)
print(summ.round(2))
print(months)
pickle.dump({"scaler": sc, "gmm": gmm, "remap": remap, "K": K, "feat": feat},
            open(os.path.join(WORK, "regime_model.pkl"), "wb"))
daily.to_pickle(os.path.join(WORK, "regimes_daily.pkl"))
json.dump({"bic": bic, "K_bic": k_bic, "K": K}, open(os.path.join(WORK, "stats_regimes.json"), "w"), indent=1)

# attach regime to hourly data (local calendar day)
day_local = (hr.index - pd.Timedelta(hours=1) + pd.Timedelta(hours=7)).normalize()
hr["regime"] = pd.Series(daily["regime"]).reindex(day_local).values
hr.to_pickle(os.path.join(WORK, "hourly.pkl"))
