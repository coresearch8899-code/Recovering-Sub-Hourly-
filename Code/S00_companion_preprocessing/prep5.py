"""5-min nocturnal segments shared by the recovery test and the state-space retrieval."""
import os

import numpy as np
import pandas as pd

from common import WORK


def load_segments():
    st = pd.read_pickle(os.path.join(WORK, "station_5min_proc.pkl"))
    hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
    era = pd.read_pickle(os.path.join(WORK, "era5_site_hourly.pkl"))
    cov = era[["tcwv", "tcc", "lcc", "t925", "t2m"]].copy()
    cov = cov.reindex(cov.index.union(st.index)).interpolate("time", limit=24).reindex(st.index)
    st["w"], st["N"], st["lcc"] = cov["tcwv"].values, cov["tcc"].values, cov["lcc"].values
    st["dTinv"] = (cov["t925"] - cov["t2m"]).values
    hour_end = st.index.ceil("1h")
    st["rain"] = hr["rain_flag"].reindex(hour_end).fillna(True).values.astype(bool)
    st["regime"] = hr["regime"].reindex(hour_end).values
    for c in ["Ta", "v", "Td", "p"]:
        st[c] = st[c].interpolate(limit=3)
    ok = (st["night"] & ~st["rain"]
          & st[["Ta", "v", "Td", "p", "w", "N", "lcc", "dTinv", "regime"]].notna().all(axis=1)).values
    run_id = np.cumsum(np.r_[True, ok[1:] != ok[:-1]])
    keep = ok.copy()
    for rid in np.unique(run_id[ok]):
        m = run_id == rid
        if m.sum() < 12:
            keep[m] = False
    S = st.loc[keep].copy()
    S["reset"] = np.r_[True, np.diff(np.flatnonzero(keep)) > 1]
    S["regime"] = S["regime"].astype(int)
    return S
