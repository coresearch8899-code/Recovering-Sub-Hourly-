"""Diagnosing the sub-hourly gap (Section 2.4): variance decomposition, negative-binomial GLM of hourly
shock counts and a gradient-boosting upper bound with month-blocked cross-validation."""
import json
import os
import pickle

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_poisson_deviance, r2_score
from sklearn.model_selection import GroupKFold

from common import SPLITS, WORK

s5 = pd.read_pickle(os.path.join(WORK, "site5.pkl"))
hc = pd.read_pickle(os.path.join(WORK, "site_cov_hourly_2023_2026.pkl"))
ph = pd.read_pickle(os.path.join(WORK, "phys_fwd.pkl"))
cat = pickle.load(open(os.path.join(WORK, "catalogue_fwd.pkl"), "rb"))
K = pickle.load(open(os.path.join(WORK, "regime_model.pkl"), "rb"))["K"]
out = {}

# ---------------- (a) variance decomposition ----------------
df = pd.DataFrame({"obs": s5["Tm"].values, "F": ph["T_e"].values, "Fst": ph["T_st"].values, "hour": s5["hour"].values,
                   "regime": s5["regime"].values, "day": s5["day"].values}, index=s5.index).dropna()
g = df.groupby("hour")
for c in ("obs", "F", "Fst"):
    df[c + "_hm"] = g[c].transform("mean")
    df[c + "_dev"] = df[c] - df[c + "_hm"]
rows = []
for r in list(range(K)) + ["all"]:
    for dn, lab in ((True, "day"), (False, "night")):
        d = df[(df["day"] == dn) & ((df["regime"] == r) if r != "all" else True)]
        hm = d.groupby("hour")[["obs_hm", "F_hm", "Fst_hm"]].first()
        v_tot = d["obs"].var()
        v_hm = hm["obs_hm"].var()
        v_wh = d["obs_dev"].var()
        rows.append({"regime": r, "period": lab, "var_total": v_tot, "share_within": v_wh / v_tot,
                     "R2_hourly_era5": 1 - (hm["obs_hm"] - hm["F_hm"]).var() / v_hm,
                     "R2_within_era5": 1 - (d["obs_dev"] - d["F_dev"]).var() / v_wh,
                     "R2_within_station": 1 - (d["obs_dev"] - d["Fst_dev"]).var() / v_wh,
                     "sd_within_obs": d["obs_dev"].std(), "sd_within_F": d["F_dev"].std()})
vd = pd.DataFrame(rows)
print(vd.round(3))
out["variance"] = vd.to_dict("list")

# ---------------- hourly shock counts (daylight hours) ----------------
on, mag, dur = cat["on"], cat["mag"], cat["dur"]
cnt = pd.Series(0, index=hc.index)
c = pd.Series(1, index=s5["hour"].values[on]).groupby(level=0).sum()
cnt.loc[c.index] = c.values
H = pd.DataFrame({"n": cnt}).join(hc[["kc", "tcc", "tcwv", "t2m", "d2m", "ws10", "sina", "dayh"]])
H["sd_within"] = df.loc[df["day"]].groupby("hour")["obs_dev"].std().reindex(H.index)
H["regime"] = s5.groupby("hour")["regime"].first().reindex(H.index)
H = H.loc[(H.index >= SPLITS["fwd"][0][0]) & (H.index < SPLITS["fwd"][1][1]) & H["dayh"] & (H["sina"] > 0.09)].dropna()
H["kc2"] = H["kc"] * (1 - H["kc"])
for r in range(1, K):
    H[f"R{r + 1}"] = (H["regime"] == r).astype(float)
cols = ["kc", "kc2", "tcc", "tcwv", "t2m", "d2m", "ws10", "sina"] + [f"R{r + 1}" for r in range(1, K)]
y1 = H.index < SPLITS["fwd"][0][1]
y2 = ~y1
X = sm.add_constant(H[cols].values)

# (b) negative-binomial GLM (dispersion from the NB2 maximum-likelihood fit)
nb = sm.NegativeBinomial(H.loc[y1, "n"].values, X[y1]).fit(disp=0, maxiter=500)
alpha = float(nb.params[-1])
glm = sm.GLM(H.loc[y1, "n"].values, X[y1], family=sm.families.NegativeBinomial(alpha=alpha)).fit()
mu2 = glm.predict(X[y2])
fam = sm.families.NegativeBinomial(alpha=alpha)
dev_null2 = fam.deviance(H.loc[y2, "n"].values, np.full(y2.sum(), H.loc[y1, "n"].mean()))
dev2 = fam.deviance(H.loc[y2, "n"].values, mu2)
out["nb_glm"] = {"alpha": alpha, "explained_deviance_train": float(1 - glm.deviance / glm.null_deviance),
                 "explained_deviance_test": float(1 - dev2 / dev_null2), "n_hours_train": int(y1.sum()),
                 "mean_count": float(H["n"].mean()), "var_count": float(H["n"].var()),
                 "share_zero": float((H["n"] == 0).mean()), "params": dict(zip(["const"] + cols, glm.params.tolist())),
                 "pvalues": dict(zip(["const"] + cols, glm.pvalues.tolist()))}
print("NB GLM", {k: v for k, v in out["nb_glm"].items() if k not in ("params", "pvalues")})

# (c) gradient-boosting upper bound, month-blocked cross-validation over both years
groups = H.index.to_period("M").astype(str)
gkf = GroupKFold(n_splits=len(np.unique(groups)))
pred_n = np.zeros(len(H))
pred_s = np.zeros(len(H))
Xg = H[cols].values
for tr, te in gkf.split(Xg, groups=groups):
    m1 = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
    pred_n[te] = m1.fit(Xg[tr], H["n"].values[tr]).predict(Xg[te])
    m2 = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
    pred_s[te] = m2.fit(Xg[tr], H["sd_within"].values[tr]).predict(Xg[te])
d_null = mean_poisson_deviance(H["n"].values, np.full(len(H), H["n"].mean()))
d_gb = mean_poisson_deviance(H["n"].values, np.clip(pred_n, 1e-6, None))
out["gbr"] = {"explained_deviance_cv": float(1 - d_gb / d_null), "R2_within_sd_cv": float(r2_score(H["sd_within"], pred_s)),
              "n_folds": int(len(np.unique(groups))), "n_hours": int(len(H))}
# share of the hourly count variance that is irreducible for a Poisson process with the fitted mean
out["gbr"]["poisson_ceiling"] = float(1 - np.mean(np.clip(pred_n, 1e-6, None)) / H["n"].var())
print("GBR", out["gbr"])
json.dump(out, open(os.path.join(WORK, "stats_diagnostics.json"), "w"), indent=1, default=float)
H.assign(pred_gb=pred_n, pred_sd=pred_s).to_pickle(os.path.join(WORK, "diag_hourly.pkl"))
