"""Parameter uncertainty (Section 2.10): 200 block-bootstrap refits of the closure on Year 1, with 7-day
blocks aligned at local midnight so that daylight segments are never cut. The GPD threshold is held at
its full-sample value."""
import importlib
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import SPLITS, WORK

NB = int(os.environ.get("NBOOT", 200))
SPLIT = os.environ.get("SPLIT", "fwd")
fit = importlib.import_module("S03_closure_fit")
s5, day, reg = fit.s5, fit.day, fit.reg
ph = pd.read_pickle(os.path.join(WORK, f"phys_{SPLIT}.pkl"))
P0 = pickle.load(open(os.path.join(WORK, f"closure_{SPLIT}.pkl"), "rb"))
Xd, Xn = fit.site_design(ph)
tr = SPLITS[SPLIT][0]
idx = np.flatnonzero((s5.index >= pd.Timestamp(tr[0]) - pd.Timedelta(hours=7)) & (s5.index < pd.Timestamp(tr[1]) - pd.Timedelta(hours=7)))
B = 7 * 288
nblk = len(idx) // B
blocks = [idx[i * B:(i + 1) * B] for i in range(nblk)]
arrs = dict(eta=ph["eta"].values, tau=ph["tau"].values, F=ph["T_e"].values, Fcs=ph["T_cs"].values,
            dres=np.minimum(s5["Td_st"].values, s5["Ta_st"].values) - ph["Td_e"].values)


def one(b):
    rng = np.random.default_rng(5000 + b)
    sel = np.concatenate([blocks[j] for j in rng.integers(0, nblk, nblk)])
    a = {k: v[sel] for k, v in arrs.items()}
    try:
        P, _ = fit.fit_split(np.ones(len(sel), bool), a["eta"], a["tau"], Xd[sel], Xn[sel], day[sel], reg[sel], a["F"], a["Fcs"],
                             a["dres"], hawkes_hess=False, threshold=P0["u"])
    except Exception as e:                       # a failed refit is recorded, not silently replaced
        return b, None, repr(e)
    keep = {k: P[k] for k in ("hawkes", "nstar", "gpd", "u", "p_tail", "body", "body_off", "dbin", "dur_pool", "dur_off",
                              "ou_day", "ou_night", "dew_day", "dew_night", "ceil", "K")}
    for k in ("ou_day", "ou_night", "dew_day", "dew_night"):
        keep[k] = {kk: vv for kk, vv in keep[k].items() if kk != "std_resid"}
    return b, keep, None


if __name__ == "__main__":
    res = Parallel(n_jobs=18, verbose=5)(delayed(one)(b) for b in range(NB))
    boots = [r[1] for r in sorted(res, key=lambda r: r[0]) if r[1] is not None]
    fails = [(r[0], r[2]) for r in res if r[1] is None]
    pickle.dump(boots, open(os.path.join(WORK, f"bootstrap_{SPLIT}.pkl"), "wb"))
    k = Xd.shape[1]
    H = np.array([p["hawkes"] for p in boots])
    summ = {"n_ok": len(boots), "fails": fails, "nstar_q": np.quantile([p["nstar"] for p in boots], [0.05, 0.5, 0.95]).tolist(),
            "alpha_q": np.quantile(np.exp(H[:, k]), [0.05, 0.5, 0.95]).tolist(),
            "beta_q": np.quantile(np.exp(H[:, k + 1]), [0.05, 0.5, 0.95]).tolist(),
            "gamma_q": np.quantile(H[:, k + 2], [0.05, 0.5, 0.95]).tolist(),
            "xi_q": np.quantile([p["gpd"][0] for p in boots], [0.05, 0.5, 0.95]).tolist(),
            "phi_day_q": np.quantile([p["ou_day"]["phi"] for p in boots], [0.05, 0.5, 0.95]).tolist(),
            "phi_night_q": np.quantile([p["ou_night"]["phi"] for p in boots], [0.05, 0.5, 0.95]).tolist(),
            "hawkes_sd": H.std(0).tolist()}
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(os.path.join(WORK, f"stats_bootstrap_{SPLIT}.json"), "w"), indent=1)
