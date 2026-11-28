"""Stage 1: hierarchical Bayesian fit of the static parameters (NUTS, NumPyro).

usage: py 05_fit_bayes.py fwd|rev   (fwd: train Year 1, rev: train Year 2)
"""
import json
import os
import sys
import time

import numpyro

numpyro.set_host_device_count(4)
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS, init_to_value

from common import WORK
import model as M

split = sys.argv[1] if len(sys.argv) > 1 else "fwd"
TAG = os.environ.get("FIT_TAG", "")      # suffix for sensitivity fits, e.g. "_wideprior"
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
K = json.load(open(os.path.join(WORK, "stats_regimes.json")))["K"]
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
# regime sensitivity fits: REGIME_COL selects an alternative classification (e.g. regime_K3, written by 28_regime_sensitivity.py);
# "pooled" puts every hour in one regime
REGIME_COL = os.environ.get("REGIME_COL", "regime")
if REGIME_COL == "pooled":
    hr["regime_pooled"] = np.where(hr["regime"].notna(), 0.0, np.nan)
    REGIME_COL = "regime_pooled"
if REGIME_COL != "regime":
    hr["regime"] = hr[REGIME_COL]
    K = int(np.nanmax(hr["regime"].values)) + 1

loc_t = hr.index + pd.Timedelta(hours=7)
y1 = (loc_t >= "2024-09-01") & (loc_t < "2025-09-01")
y2 = (loc_t >= "2025-09-01") & (loc_t < "2026-10-21")
train = (y1 if split == "fwd" else y2) & hr["use"].values & hr["regime"].notna().values
df = hr.loc[train]


def pack(df):
    return {"Tm": jnp.asarray(df["Tm"].values), "Ta": jnp.asarray(df["Ta"].values),
            "v": jnp.asarray(df["v"].values), "Td": jnp.asarray(df["Td"].values),
            "p": jnp.asarray(df["p"].values), "w": jnp.asarray(df["tcwv"].values),
            "N": jnp.asarray(df["tcc"].values), "lcc": jnp.asarray(df["lcc"].values), "dTinv": jnp.asarray(df["dTinv"].values),
            "dTdt": jnp.asarray(df["dTdt"].values), "regime": jnp.asarray(df["regime"].values.astype(int))} | M.resid_index(df.index)


if __name__ == "__main__":
    d = pack(df)
    # stratification check: w tercile x cloud class x wind tercile
    wt = pd.qcut(df["tcwv"], 3, labels=["low w", "mid w", "high w"])
    nc = pd.cut(df["tcc"], [-0.01, 0.3, 0.7, 1.01], labels=["clear", "partly", "overcast"])
    vt = pd.qcut(df["v"], 3, labels=["calm", "moderate", "windy"])
    strata = pd.crosstab([wt, nc], vt)
    strata.to_csv(os.path.join(WORK, f"strata_{split}{TAG}.csv"))
    print(strata)
    print("training hours:", len(df), "Fs", round(Fs, 4))

    t0 = time.time()
    init = {"eps_m": 0.85, "C": 11.0, "a_h": 14.0, "b_h": 6.8, "n_h": 0.8, "mu_a": 1.2, "mu_b": 3.0,
            "tau_a": 0.2, "tau_b": 0.3, "za": jnp.zeros(K), "zb": jnp.zeros(K), "p": 1.5, "kappa": 0.0,
            "delta_s": 0.3, "sigma_y": 0.5, "c_m": 0.5, "f_dew": 0.5}
    if M.LIK == "flux":
        init["sigma_q"] = init.pop("sigma_y") * 20.0
    if M.LIK == "ar1":
        init["phi"] = 0.0
    if M.FINAL["resid"]:
        init["z_de"] = jnp.zeros(len(df))
    kern = NUTS(M.model, target_accept_prob=0.95, init_strategy=init_to_value(values=init))
    mcmc = MCMC(kern, num_warmup=1000, num_samples=2000, num_chains=4, chain_method="parallel", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(2024 if split == "fwd" else 2025), d, K, Fs)
    el = time.time() - t0
    samp = mcmc.get_samples(group_by_chain=True)
    keep = ["eps_m", "C", "a_h", "b_h", "n_h", "mu_a", "mu_b", "tau_a", "tau_b", "a_r", "b_r",
            "p", "kappa", "c_m", "f_dew", "delta_s", "sigma_y", "sigma_q", "phi"]
    keep = [k for k in keep if k in samp]
    sm = summary({k: np.asarray(samp[k]) for k in keep}, prob=0.90)
    rows = []
    for k in keep:
        s = sm[k]
        if np.ndim(s["mean"]) == 0:
            rows.append([k, s["mean"], s["std"], s["5.0%"], s["95.0%"], s["n_eff"], s["r_hat"]])
        else:
            for i in range(len(s["mean"])):
                rows.append([f"{k}[{i}]", s["mean"][i], s["std"][i], s["5.0%"][i], s["95.0%"][i], s["n_eff"][i], s["r_hat"][i]])
    tab = pd.DataFrame(rows, columns=["param", "mean", "sd", "q05", "q95", "ess", "rhat"])
    tab.to_csv(os.path.join(WORK, f"posterior_{split}{TAG}.csv"), index=False)
    print(tab.round(4).to_string())
    div = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    flat = {k: np.asarray(v).reshape((-1,) + np.asarray(v).shape[2:]) for k, v in samp.items() if k != "z_de"}
    np.savez(os.path.join(WORK, f"posterior_{split}{TAG}.npz"), **flat)
    rhat_z = float(np.max(summary({"z": np.asarray(samp["z_de"])})["z"]["r_hat"])) if "z_de" in samp else float("nan")
    cols = {"a_h": flat["a_h"], "b_h": flat["b_h"], "n_h": flat["n_h"], "eps_m": flat["eps_m"],
            "delta_s": flat["delta_s"], "C": flat["C"], "p": flat["p"], "kappa": flat["kappa"], "c_m": flat["c_m"], "f_dew": flat["f_dew"]}
    for r in range(K):
        cols[f"a_{r}"] = flat["a_r"][:, r]
        cols[f"b_{r}"] = flat["b_r"][:, r]
    corr = pd.DataFrame(cols).corr()
    corr.to_csv(os.path.join(WORK, f"postcorr_{split}{TAG}.csv"))
    json.dump({"n_train": int(len(df)), "divergences": div, "seconds": round(el, 1),
               "max_rhat": float(tab["rhat"].max()), "min_ess": float(tab["ess"].min()), "max_rhat_resid": rhat_z,
               "Fs": Fs, "max_abs_corr_conv_rad": float(corr.loc[["a_h", "b_h"], [c for c in corr.columns if c[:2] in ("a_", "b_") and c[2:].isdigit()]].abs().values.max())},
              open(os.path.join(WORK, f"stats_fit_{split}{TAG}.json"), "w"), indent=1)
    print("divergences", div, "time", round(el, 1), "s")

