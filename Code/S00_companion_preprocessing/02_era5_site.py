"""Extract hourly ERA5 site series (site box GRIB files), bilinear to the station."""
import glob
import os
from collections import defaultdict

import eccodes
import numpy as np
import pandas as pd

from common import DATA, SITE_LAT, SITE_LON, WORK

ACCUM = {"strd", "strdc", "ssrd", "ssrdc", "fdir", "cdir", "tisr"}
WANT_SFC = {"tcwv", "tcc", "lcc", "2t", "2d", "sp", "tp", "10u", "10v", "strd", "strdc", "ssrd", "blh"}
WANT_PL = {("t", 925), ("t", 850), ("u", 850), ("v", 850)}


def bilinear(vals, lats, lons):
    """vals: (Nj, Ni) on a regular grid with descending latitude."""
    lat = lats[::-1]
    v = vals[::-1, :]
    i = np.searchsorted(lat, SITE_LAT) - 1
    j = np.searchsorted(lons, SITE_LON) - 1
    i = np.clip(i, 0, len(lat) - 2)
    j = np.clip(j, 0, len(lons) - 2)
    fy = (SITE_LAT - lat[i]) / (lat[i + 1] - lat[i])
    fx = (SITE_LON - lons[j]) / (lons[j + 1] - lons[j])
    return ((1 - fy) * (1 - fx) * v[i, j] + (1 - fy) * fx * v[i, j + 1]
            + fy * (1 - fx) * v[i + 1, j] + fy * fx * v[i + 1, j + 1])


series = defaultdict(dict)
files = sorted(glob.glob(os.path.join(DATA, "*.grib")) + glob.glob(os.path.join(DATA, "Era5", "*.grib")))
for path in files:
    with open(path, "rb") as fh:
        gid = eccodes.codes_grib_new_from_file(fh)
        ni = eccodes.codes_get(gid, "Ni")
        eccodes.codes_release(gid)
    if ni != 5:          # only the 5 x 5 site box
        continue
    with open(path, "rb") as fh:
        while True:
            gid = eccodes.codes_grib_new_from_file(fh)
            if gid is None:
                break
            sn = eccodes.codes_get(gid, "shortName")
            tl = eccodes.codes_get(gid, "typeOfLevel")
            lev = eccodes.codes_get(gid, "level")
            key = sn if tl == "surface" else (sn, lev)
            if (tl == "surface" and sn in WANT_SFC) or (tl != "surface" and key in WANT_PL):
                nj, ni = eccodes.codes_get(gid, "Nj"), eccodes.codes_get(gid, "Ni")
                lat1 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
                lat2 = eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees")
                lon1 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
                lon2 = eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees")
                vals = eccodes.codes_get_values(gid).reshape(nj, ni)
                vd = eccodes.codes_get(gid, "validityDate")
                vt = eccodes.codes_get(gid, "validityTime")
                t = pd.Timestamp(f"{vd}{vt:04d}")
                series[key][t] = bilinear(vals, np.linspace(lat1, lat2, nj), np.linspace(lon1, lon2, ni))
            eccodes.codes_release(gid)
    print("read", os.path.basename(path))

sfc = pd.DataFrame({k: pd.Series(v) for k, v in series.items() if isinstance(k, str)}).sort_index()
for k in ACCUM & set(sfc.columns):
    sfc[k] = sfc[k] / 3600.0                       # J m-2 per hour -> W m-2 (hour ending at stamp)
sfc["tp"] = sfc["tp"] * 1000.0                     # m -> mm h-1
sfc["tcwv"] = sfc["tcwv"] / 10.0                   # kg m-2 -> cm
sfc = sfc.rename(columns={"2t": "t2m", "2d": "d2m", "10u": "u10", "10v": "v10"})
sfc.index.name = "time_utc"

pl = pd.DataFrame({f"{k[0]}{k[1]}": pd.Series(v) for k, v in series.items() if not isinstance(k, str)}).sort_index()
pl = pl.reindex(sfc.index.union(pl.index)).interpolate("time", limit=3).reindex(sfc.index)
era = sfc.join(pl)
era.to_pickle(os.path.join(WORK, "era5_site_hourly.pkl"))
print(era.describe().T.round(3))
print("span", era.index.min(), era.index.max(), "n", len(era))
