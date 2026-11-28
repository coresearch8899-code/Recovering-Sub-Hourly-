"""National indicators (Sections 2.7.4 and 2.9): ensemble medians and 90% intervals, TMMSI, naive bias,
interannual variability, extrapolation mask, rooftop-exposure sensitivity and Dirichlet weight sensitivity."""
import json
import os

import numpy as np
from scipy.stats import spearmanr

from common import WORK

D = np.load(os.path.join(WORK, "national.npz"))
cells, lat, lon, years = D["cells"], D["lat"], D["lon"], D["years"]
mem, naive, sens, mah = D["mem"], D["naive"], D["sens"], D["mahal"]       # mem: (cell, year, member, metric)
nC = len(cells)
clat, clon = lat[cells[:, 0]], lon[cells[:, 1]]
LAB = ["TC-eq", "DH-eq", "ToW"]

# estimator selection (Section 2.8): the training-year rule selected the bias-corrected estimate for ToW and the closure for
# TC-eq and DH-eq. The ToW members are therefore centred on the bias-corrected value of each cell-year, keeping the
# ensemble spread for the intervals and for TMMSI.
mem = mem.astype(float).copy()
tow_c = np.median(mem[..., 2], axis=2).mean(1)        # closure ToW, kept for the estimator sensitivity
med_c = np.median(mem, axis=2).mean(1)
if "bc" in D.files:
    mem[..., 2] += (D["bc"][..., 2] - np.median(mem[..., 2], axis=2))[:, :, None]
med_cy = np.median(mem, axis=2)                       # (cell, year, metric)
med = med_cy.mean(1)                                  # 2021-2025 mean of the annual ensemble medians
q05 = np.quantile(mem, 0.05, axis=2).mean(1)
q95 = np.quantile(mem, 0.95, axis=2).mean(1)
iav = med_cy.std(1, ddof=1) / med_cy.mean(1)          # interannual coefficient of variation
nbias = (naive.mean(1) - med) / med                   # (S_naive - S_closure) / S_closure

# TMMSI per member: product of component ratios to the national median, equal weights
ref = np.median(med, axis=0)
tm_mem = np.prod((mem / ref) ** (1 / 3), axis=3)      # (cell, year, member)
tmmsi = np.median(tm_mem, axis=2).mean(1)
tm_q05 = np.quantile(tm_mem, 0.05, axis=2).mean(1)
tm_q95 = np.quantile(tm_mem, 0.95, axis=2).mean(1)

# Dirichlet weight sensitivity of the spatial ranking
rng = np.random.default_rng(21)
W = rng.dirichlet([1, 1, 1], 2000)
logr = np.log(med / ref)
scores = logr @ W.T                                   # (cell, draw)
base = logr.mean(1)
rho = np.array([spearmanr(base, scores[:, k])[0] for k in range(W.shape[0])])
top = base >= np.quantile(base, 0.8)
top_keep = np.array([np.mean(scores[top, k] >= np.quantile(scores[:, k], 0.8)) for k in range(W.shape[0])])

# extrapolation mask: cells with more than 10% of hours outside the Year-1 covariate envelope (mean over
# years); by construction about 1% of Year-1 site hours lie outside it
mshare = mah.mean(1)
flag = mshare > 0.10

# exposure sensitivity: wind mapping scaled by -30% / +30%
s_med = np.median(sens, axis=3).mean(1)              # (cell, scale, metric)
exp_rel = (s_med - med[:, None, :]) / med[:, None, :]
exp_rho = [[float(spearmanr(med[:, j], s_med[:, k, j])[0]) for j in range(3)] for k in range(2)]

# approximate regions
reg = np.where(clat >= 17.5, "North", np.where((clon >= 101.6) & (clat >= 14.0), "Northeast",
               np.where(clat >= 12.5, "Central-East", "South")))
regions = {}
for r in ["North", "Northeast", "Central-East", "South"]:
    m = reg == r
    regions[r] = {"n": int(m.sum()), **{LAB[j]: float(np.median(med[m, j])) for j in range(3)}, "TMMSI": float(np.median(tmmsi[m])),
                  **{f"naive_bias_{LAB[j]}": float(np.median(nbias[m, j])) for j in range(3)}}

site = int(np.flatnonzero((cells[:, 0] == 4) & (cells[:, 1] == 12))[0])
yr_nat = med_cy.mean(0)                               # national mean per year (year, metric)
S = {"n_cells": int(nC), "years": years.tolist(), "n_members": int(mem.shape[2]),
     "median_p10_p50_p90": {LAB[j]: np.quantile(med[:, j], [0.1, 0.5, 0.9]).tolist() for j in range(3)},
     "min_max": {LAB[j]: [float(med[:, j].min()), float(med[:, j].max())] for j in range(3)},
     "rel90_width_median": {LAB[j]: float(np.median((q95[:, j] - q05[:, j]) / med[:, j])) for j in range(3)},
     "iav_cv_p10_p50_p90": {LAB[j]: np.quantile(iav[:, j], [0.1, 0.5, 0.9]).tolist() for j in range(3)},
     "naive_bias_p10_p50_p90": {LAB[j]: np.quantile(nbias[:, j], [0.1, 0.5, 0.9]).tolist() for j in range(3)},
     "tmmsi_p10_p50_p90": np.quantile(tmmsi, [0.1, 0.5, 0.9]).tolist(), "tmmsi_min_max": [float(tmmsi.min()), float(tmmsi.max())],
     "dirichlet_spearman_p05_p50": np.quantile(rho, [0.05, 0.5]).tolist(), "top_quintile_retained_p05_p50": np.quantile(top_keep, [0.05, 0.5]).tolist(),
     "mahal_share_p50_p90_max": np.quantile(mshare, [0.5, 0.9, 1.0]).tolist(), "n_flagged": int(flag.sum()),
     "median_without_flagged": {LAB[j]: float(np.median(med[~flag, j])) for j in range(3)},
     "exposure_rel_change_median": {f"{['-30%', '+30%'][k]}": {LAB[j]: float(np.median(exp_rel[:, k, j])) for j in range(3)} for k in range(2)},
     "exposure_spearman": {f"{['-30%', '+30%'][k]}": dict(zip(LAB, exp_rho[k])) for k in range(2)},
     "regions": regions, "site_cell": {**{LAB[j]: float(med[site, j]) for j in range(3)}, "TMMSI": float(tmmsi[site]),
                                       **{f"naive_{LAB[j]}": float(naive[site, :, j].mean()) for j in range(3)}},
     "national_mean_by_year": {int(y): dict(zip(LAB, yr_nat[k].tolist())) for k, y in enumerate(years)},
     "corr_components": {"TC_DH": float(spearmanr(med[:, 0], med[:, 1])[0]), "TC_ToW": float(spearmanr(med[:, 0], med[:, 2])[0]),
                         "DH_ToW": float(spearmanr(med[:, 1], med[:, 2])[0])},
     "corr_alt": {LAB[j]: float(spearmanr(D["alt"], med[:, j])[0]) for j in range(3)}}
# sensitivity of the ToW map and of TMMSI to the ToW estimator (bias-corrected, as mapped, against the closure)
ref_c = np.median(med_c, axis=0)
tm_bc = np.exp(np.log(med / ref).mean(1))
tm_cl = np.exp(np.log(med_c / ref_c).mean(1))
S["tow_estimators"] = {"median_bias_corrected": float(np.median(med[:, 2])), "median_closure": float(np.median(tow_c)),
                       "median_rel_diff": float(np.median(med[:, 2] / tow_c - 1)),
                       "rel_diff_p10_p90": np.quantile(med[:, 2] / tow_c - 1, [0.1, 0.9]).tolist(),
                       "spearman_ToW": float(spearmanr(med[:, 2], tow_c)[0]), "spearman_TMMSI": float(spearmanr(tm_bc, tm_cl)[0]),
                       "top_quintile_overlap_TMMSI": float(np.mean(tm_cl[tm_bc >= np.quantile(tm_bc, 0.8)] >= np.quantile(tm_cl, 0.8)))}
print(json.dumps(S, indent=1))
json.dump(S, open(os.path.join(WORK, "stats_national.json"), "w"), indent=1)
np.savez(os.path.join(WORK, "national_maps.npz"), cells=cells, lat=lat, lon=lon, med=med, q05=q05, q95=q95, iav=iav, nbias=nbias,
         tmmsi=tmmsi, tm_q05=tm_q05, tm_q95=tm_q95, mshare=mshare, flag=flag, exp_rel=exp_rel, rho=rho, top_keep=top_keep, W=W)
