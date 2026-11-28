"""National reconstruction (Section 2.9): 50-member ensembles of 5-min module temperature for every land
cell of Thailand, 2021-2025, with TC-eq, DH-eq and ToW; naive estimates; rooftop-wind exposure scaled by
+/-30%; and the Mahalanobis extrapolation share of each cell-year."""
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

import closure as cl
import forcing
from common import SITE_LAT, SITE_LON, SPLITS, TH, WORK, inp
from m2lib import SKY, map_dew, map_wind, metrics, simulate_phys

YEARS = list(range(2021, 2026))
NMEM, NSENS = 50, 20
P = pickle.load(open(os.path.join(WORK, "closure_fwd.pkl"), "rb"))
QM = pickle.load(open(os.path.join(WORK, "qmaps.pkl"), "rb"))["maps"]["fwd"]
RM = pickle.load(open(os.path.join(WORK, "regime_model.pkl"), "rb"))
TH_PHYS = np.array(list(json.load(open(os.path.join(WORK, "stats_physics.json")))["fwd"]["theta"].values()))
lat = np.arange(21.0, 4.99, -0.25)
lon = np.arange(97.0, 106.01, 0.25)


def thai_cells():
    import cartopy.io.shapereader as shpreader
    import shapely
    from shapely.ops import unary_union
    thai = unary_union([r.geometry for r in shpreader.Reader(shpreader.natural_earth("50m", "cultural", "admin_0_countries")).records()
                        if r.attributes["ADM0_A3"] == "THA"])
    LON, LAT = np.meshgrid(lon, lat)
    m = shapely.contains_xy(thai, LON, LAT)
    return np.argwhere(m)


# ---------------- Mahalanobis envelope of the Year-1 site covariates ----------------
def env_vectors(hc):
    dayh = hc["dayh"].values
    vd = np.column_stack([hc["kc_f"], hc["tcc"], hc["tcwv"], hc["t2m"], hc["d2m"], hc["ws10"], hc["sina"]])
    vn = np.column_stack([hc["tcc"], hc["tcwv"], hc["t2m"], hc["d2m"], hc["ws10"]])
    return vd, vn, dayh


_site_hc = pd.read_pickle(os.path.join(WORK, "site_cov_hourly_2023_2026.pkl"))
_y1 = _site_hc.loc[SPLITS["fwd"][0][0]:SPLITS["fwd"][0][1]]
_vd, _vn, _dh = env_vectors(_y1)
ENV = {}
for nm, V in (("day", _vd[_dh]), ("night", _vn[~_dh])):
    V = V[np.isfinite(V).all(1)]
    mu, C = V.mean(0), np.cov(V.T)
    Ci = np.linalg.inv(C)
    d = np.sqrt(np.einsum("ij,jk,ik->i", V - mu, Ci, V - mu))
    ENV[nm] = (mu, Ci, float(np.quantile(d, 0.99)))


def mahal_share(hc):
    vd, vn, dh = env_vectors(hc)
    out = np.zeros(len(hc), bool)
    for nm, V, m in (("day", vd, dh), ("night", vn, ~dh)):
        mu, Ci, thr = ENV[nm]
        x = V[m] - mu
        d = np.sqrt(np.einsum("ij,jk,ik->i", x, Ci, x))
        out[np.flatnonzero(m)] = d > thr
    return float(out.mean())


def regimes(hc, times5):
    d = forcing.daily_features(hc)
    d = d.fillna(d.mean())
    lab = RM["gmm"].predict(RM["scaler"].transform(d.values))
    r = pd.Series([RM["remap"][int(l)] for l in lab], index=d.index)
    key = (forcing.hour_of(times5) - pd.Timedelta(hours=1) + pd.Timedelta(hours=7)).normalize()
    return r.reindex(key).ffill().bfill().values.astype(int)


def cell_year(h, la, lo, seed0, n_mem=NMEM, scales=(1.0, 0.7, 1.3), keep_series=False):
    f5, hc, alt = forcing.build(h, la, lo)
    t5 = f5.index
    reg = regimes(hc, t5)
    day = f5["day"].values
    td_e = map_dew(f5["Td_raw"].values, f5["Ta"].values, reg, day, QM["dew"])
    ta = f5["Ta"].values
    nan = np.full(len(t5), np.nan)
    nan[0] = ta[0]
    no_rain = np.zeros(len(t5), bool)
    out = {"alt": alt, "mahal": mahal_share(hc), "regime_share": np.bincount(reg, minlength=RM["K"]) / len(reg)}
    for sc in scales:
        v = map_wind(f5["ws10"].values, reg, day, QM["wind"], scale=sc)
        F, tau = simulate_phys(f5["poa"].values, ta, v, td_e, f5["p"].values, f5["eps"].values, TH_PHYS, SKY["f_dew"], nan)
        Fcs, _ = simulate_phys(f5["poa_cs"].values, ta, v, td_e, f5["p"].values, f5["eps"].values, TH_PHYS, SKY["f_dew"], nan)
        Xd, Xn = cl.design(f5["kc5"].values, f5["N"].values, f5["w"].values, f5["sina"].values, reg, v, RM["K"])
        nm = n_mem if sc == 1.0 else NSENS
        Q = cl.prepare(P, F, Fcs, Xd, Xn, day, ta, td_e)
        mem = []
        for j in range(nm):
            T = cl.member_fast(P, Q, tau, reg, seed0 + j)
            Td = cl.dew_fast(P, Q, seed0 + j)
            mem.append(metrics(T, ta, Td, no_rain))
            if keep_series and j == 0 and sc == 1.0:
                out["series"] = (t5, T, F, Td, ta)
        out[f"mem_{sc}"] = np.array(mem, np.float32)
        out[f"naive_{sc}"] = np.array(metrics(F, ta, td_e, no_rain), np.float32)
        if sc == 1.0:
            # bias-corrected estimate (F_phys + residual level): selected for ToW by the training-year rule (Section 2.8)
            out["bc"] = np.array(metrics(F + cl.ou_mean(P, Xd, Xn, day, F, Fcs), ta, td_e, no_rain), np.float32)
            out["Tmean"] = float(np.mean(F))
            out["Tmax_p99"] = float(np.quantile(F, 0.99))
    return out


def load_year(y, cells):
    cols = {"ssrd": "ssrd", "2t": "t2m", "2d": "d2m", "10u": "u10", "10v": "v10", "tcc": "tcc", "sp": "sp"}
    acc = {c: [] for c in cols.values()}
    times = []
    for m in range(1, 13):
        ym = f"{y}{m:02d}"
        for v, c in cols.items():
            ds = xr.open_dataset(os.path.join(TH, v, f"era5_{v}_TH_{ym}.nc"))
            a = ds[v].values[:, cells[:, 0], cells[:, 1]].astype(np.float32)
            acc[c].append(a)
            if v == "2t":
                times.append(pd.DatetimeIndex(ds["time"].values))
            ds.close()
    t = times[0].append(times[1:])
    A = {c: np.concatenate(v) for c, v in acc.items()}
    tw = pd.DatetimeIndex(np.load(inp("tcwv_TH_time.npy")))
    tcwv = np.load(inp("tcwv_TH.npy"), mmap_mode="r")
    pos = pd.Series(np.arange(len(tw)), index=tw).reindex(t).values.astype(int)
    A["tcwv"] = np.asarray(tcwv[pos][:, cells[:, 0], cells[:, 1]], np.float32)
    return t, A


def frame(t, A, i):
    return pd.DataFrame({"ssrd": A["ssrd"][:, i] / 3600.0, "t2m": A["t2m"][:, i] - 273.15, "d2m": A["d2m"][:, i] - 273.15,
                         "ws10": np.hypot(A["u10"][:, i], A["v10"][:, i]), "tcc": A["tcc"][:, i], "tcwv": A["tcwv"][:, i],
                         "sp": A["sp"][:, i] / 100.0}, index=t).astype(float)


def job(i, ci, frames):
    la, lo = lat[ci[0]], lon[ci[1]]
    res = {}
    for y, h in frames.items():
        res[y] = cell_year(h, la, lo, seed0=int(1e6 * i + 1000 * (y - 2000)))
    return i, res


if __name__ == "__main__":
    cells = thai_cells()
    print("Thai land cells", len(cells), flush=True)
    t0 = time.time()
    data = {y: load_year(y, cells) for y in YEARS}
    print("loaded %.0fs" % (time.time() - t0), flush=True)
    res = Parallel(n_jobs=18, verbose=2, batch_size=1)(
        delayed(job)(i, ci, {y: frame(*data[y], i) for y in YEARS}) for i, ci in enumerate(cells))
    res = dict(res)
    nC, nY = len(cells), len(YEARS)
    mem = np.full((nC, nY, NMEM, 3), np.nan, np.float32)
    naive = np.full((nC, nY, 3), np.nan, np.float32)
    bc = np.full((nC, nY, 3), np.nan, np.float32)
    sens =np.full((nC, nY, 2, NSENS, 3), np.nan, np.float32)
    naive_s = np.full((nC, nY, 2, 3), np.nan, np.float32)
    mah = np.full((nC, nY), np.nan)
    alt = np.full(nC, np.nan)
    rshare = np.full((nC, nY, RM["K"]), np.nan)
    tmean = np.full((nC, nY), np.nan)
    for i in range(nC):
        for k, y in enumerate(YEARS):
            r = res[i][y]
            mem[i, k] = r["mem_1.0"]
            naive[i, k] = r["naive_1.0"]
            bc[i, k] = r["bc"]
            sens[i, k, 0], sens[i, k, 1] = r["mem_0.7"], r["mem_1.3"]
            naive_s[i, k, 0], naive_s[i, k, 1] = r["naive_0.7"], r["naive_1.3"]
            mah[i, k] = r["mahal"]
            rshare[i, k] = r["regime_share"]
            tmean[i, k] = r["Tmean"]
        alt[i] = res[i][YEARS[0]]["alt"]
    np.savez_compressed(os.path.join(WORK, "national.npz"), cells=cells, lat=lat, lon=lon, years=np.array(YEARS), mem=mem, naive=naive, bc=bc,
                        sens=sens, naive_s=naive_s, mahal=mah, alt=alt, rshare=rshare, tmean=tmean)
    print("done %.0fs" % (time.time() - t0))
