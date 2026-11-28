"""Uncertainty attribution (Section 2.10): grouped variance-based Sobol indices (Saltelli sampling) of
TC-eq and DH-eq at 200 representative grid cells (2023). Sources: closure parameters (200 block-bootstrap
refits), stochastic variability (ensemble seed) and the damage model (Table 2 ranges).
Each (replicate, seed) series is reduced to binned rainflow and damp-heat histograms, so that the damage
model can be re-evaluated exactly on the bins for any (n, Ea) without re-simulation."""
import importlib
import json
import os
import pickle

import numpy as np
from joblib import Parallel, delayed
from SALib.analyze import sobol as sobol_an
from SALib.sample import sobol as sobol_sp

import closure as cl
from common import K0, KB, WORK
from m2lib import RANGES, map_dew, map_wind, rainflow, rh_module, simulate_phys, SKY

nat = importlib.import_module("S12_national")
forcing = nat.forcing
BOOTS = pickle.load(open(os.path.join(WORK, "bootstrap_fwd.pkl"), "rb"))
NB, NS, NCELL, YEAR = len(BOOTS), 10, 200, 2023
R_EDGES = np.geomspace(0.1, 80.0, 61)
TX_EDGES = np.arange(0.0, 82.0, 2.0)
RH_EDGES = np.arange(0.0, 100.1, 2.5)
TM_EDGES = np.arange(0.0, 82.0, 2.0)
rc = np.sqrt(R_EDGES[1:] * R_EDGES[:-1])[:, None]
txc = (0.5 * (TX_EDGES[1:] + TX_EDGES[:-1]))[None, :]
rhc = (0.5 * (RH_EDGES[1:] + RH_EDGES[:-1]))[:, None]
tmc = (0.5 * (TM_EDGES[1:] + TM_EDGES[:-1]))[None, :]

PROBLEM = {"num_vars": 6, "names": ["boot", "seed", "n", "ea_tc", "m", "ea_dh"],
           "bounds": [[0, 1], [0, 1], list(RANGES["n"]), list(RANGES["ea_tc"]), list(RANGES["m"]), list(RANGES["ea_dh"])],
           "groups": ["parameters", "stochastic", "damage model", "damage model", "damage model", "damage model"]}
X = sobol_sp.sample(PROBLEM, 1024, calc_second_order=False, seed=11)


def hists(T, Ta, Td):
    r, mx, c = rainflow(T)
    htc = np.histogram2d(np.clip(r, 0.1, 79.9), np.clip(mx, 0, 81), [R_EDGES, TX_EDGES], weights=c)[0]
    rh = rh_module(Ta, Td, T)
    hdh = np.histogram2d(np.clip(rh, 0, 100), np.clip(T, 0, 81), [RH_EDGES, TM_EDGES])[0] / 12.0
    return htc.astype(np.float32), hdh.astype(np.float32)


def cell(i, ci, h):
    la, lo = nat.lat[ci[0]], nat.lon[ci[1]]
    f5, hc, alt = forcing.build(h, la, lo)
    reg = nat.regimes(hc, f5.index)
    day = f5["day"].values
    td_e = map_dew(f5["Td_raw"].values, f5["Ta"].values, reg, day, nat.QM["dew"])
    ta = f5["Ta"].values
    v = map_wind(f5["ws10"].values, reg, day, nat.QM["wind"])
    nan = np.full(len(ta), np.nan)
    nan[0] = ta[0]
    F, tau = simulate_phys(f5["poa"].values, ta, v, td_e, f5["p"].values, f5["eps"].values, nat.TH_PHYS, SKY["f_dew"], nan)
    Fcs, _ = simulate_phys(f5["poa_cs"].values, ta, v, td_e, f5["p"].values, f5["eps"].values, nat.TH_PHYS, SKY["f_dew"], nan)
    Xd, Xn = cl.design(f5["kc5"].values, f5["N"].values, f5["w"].values, f5["sina"].values, reg, v, nat.RM["K"])
    Htc = np.zeros((NB, NS, len(R_EDGES) - 1, len(TX_EDGES) - 1), np.float32)
    Hdh = np.zeros((NB, NS, len(RH_EDGES) - 1, len(TM_EDGES) - 1), np.float32)
    for b in range(NB):
        Pb = dict(nat.P, **BOOTS[b])
        Q = cl.prepare(Pb, F, Fcs, Xd, Xn, day, ta, td_e)
        for s in range(NS):
            sd = int(7e6 + 1e4 * i + 10 * b + s)
            Htc[b, s], Hdh[b, s] = hists(cl.member_fast(Pb, Q, tau, reg, sd), ta, cl.dew_fast(Pb, Q, sd))
    bi = np.minimum((X[:, 0] * NB).astype(int), NB - 1)
    si = np.minimum((X[:, 1] * NS).astype(int), NS - 1)
    Ytc = np.empty(len(X))
    Ydh = np.empty(len(X))
    for k, (n_, eat, m_, ead) in enumerate(X[:, 2:]):
        ftc = (rc / 125.0) ** n_ * np.exp(eat / KB * (1 / 358.0 - 1 / (txc + K0)))
        fdh = (rhc / 85.0) ** m_ * np.exp(ead / KB * (1 / 358.0 - 1 / (tmc + K0)))
        Ytc[k] = np.sum(Htc[bi[k], si[k]] * ftc) / 200.0
        Ydh[k] = np.sum(Hdh[bi[k], si[k]] * fdh) / 1000.0
    out = {"cell": ci.tolist()}
    G = ["parameters", "stochastic", "damage model"]
    blk = len(X) // 1024                       # rows per base sample (groups + 2): prefixes are valid sub-designs
    for nm, Y in (("TC", Ytc), ("DH", Ydh)):
        S = sobol_an.analyze(PROBLEM, Y, calc_second_order=False, seed=3)
        out[nm] = {"S1": dict(zip(G, S["S1"].tolist())), "ST": dict(zip(G, S["ST"].tolist())),
                   "ST_conf": dict(zip(G, S["ST_conf"].tolist())),
                   "mean": float(Y.mean()), "cv": float(Y.std() / Y.mean())}
        # convergence: the same indices from the first 256 and 512 base samples
        for nb_ in (256, 512):
            Sn = sobol_an.analyze(PROBLEM, Y[:nb_ * blk], calc_second_order=False, seed=3)
            out[nm][f"ST_N{nb_}"] = dict(zip(G, Sn["ST"].tolist()))
    # spread from parameters and seeds alone at nominal damage parameters
    ftc0 = (rc / 125.0) ** 2.2 * np.exp(0.12 / KB * (1 / 358.0 - 1 / (txc + K0)))
    tc0 = np.einsum("bsij,ij->bs", Htc, ftc0) / 200.0
    out["TC"]["cv_param"] = float(tc0.mean(1).std() / tc0.mean())
    out["TC"]["cv_stoch"] = float(tc0.std(1).mean() / tc0.mean())
    return i, out


if __name__ == "__main__":
    cells = nat.thai_cells()
    rng = np.random.default_rng(7)
    pick = np.sort(rng.choice(len(cells), NCELL, replace=False))
    t, A = nat.load_year(YEAR, cells[pick])
    res = Parallel(n_jobs=18, verbose=2, batch_size=1)(delayed(cell)(i, cells[pick][i], nat.frame(t, A, i)) for i in range(NCELL))
    res = [r[1] for r in sorted(res, key=lambda r: r[0])]
    summ = {}
    for nm in ("TC", "DH"):
        summ[nm] = {f"{k}_{g}": np.quantile([r[nm][k][g] for r in res], [0.1, 0.5, 0.9]).tolist()
                    for k in ("S1", "ST") for g in ("parameters", "stochastic", "damage model")}
        summ[nm]["cv"] = np.quantile([r[nm]["cv"] for r in res], [0.1, 0.5, 0.9]).tolist()
        for g in ("parameters", "stochastic", "damage model"):
            summ[nm][f"STconf_{g}"] = float(np.median([r[nm]["ST_conf"][g] for r in res]))
            for nb_ in (256, 512):
                summ[nm][f"ST_N{nb_}_{g}"] = float(np.median([r[nm][f"ST_N{nb_}"][g] for r in res]))
    summ["TC"]["cv_param"] = np.quantile([r["TC"]["cv_param"] for r in res], [0.1, 0.5, 0.9]).tolist()
    summ["TC"]["cv_stoch"] = np.quantile([r["TC"]["cv_stoch"] for r in res], [0.1, 0.5, 0.9]).tolist()
    print(json.dumps(summ, indent=1))
    json.dump({"summary": summ, "cells": res, "N_base": 1024, "n_eval": int(len(X)), "NB": NB, "NS": NS},
              open(os.path.join(WORK, "stats_sobol.json"), "w"), indent=1)
