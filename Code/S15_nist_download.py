"""External site (Level A): NIST Campus PV, Roof array 1 (PVDAQ system 4903; Gaithersburg, MD; Sharp NU-U235F2 mono-Si
glass/back-sheet modules, 10 deg tilt, south-facing; Boyd et al., NIST, doi:10.18434/M3S67G), distributed openly through
the DOE Open Energy Data Initiative (OEDI) PVDAQ archive. 1-min back-of-module RTD temperatures, plane-of-array irradiance,
ambient temperature and wind speed are downloaded for 2015-2016 and averaged to 5 min. ERA5 hourly single-level fields at
the site are retrieved from the Open-Meteo archive API (ERA5, no elevation downscaling)."""
import io
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

OUT = NIST
os.makedirs(OUT, exist_ok=True)
B = "https://oedi-data-lake.s3.amazonaws.com/pvdaq/csv/pvdata/system_id=4903"
LAT, LON = 39.1354, -77.2156
KEEP = ["rtd_c_avg_%d__%d" % (i, 82790 + i) for i in range(1, 8)] + \
       ["irradiance_poa_o_2208", "irradiance_poa_o_2214", "temperature_ambient_o_2217", "temperature_ambient_o_2218",
        "wind_speed_o_2218", "wind_speed_o_2218_2", "temperature_module_o_2218"]


def day_file(d):
    url = f"{B}/year={d.year}/month={d.month}/day={d.day}/system_4903__date_{d:%Y_%m_%d}.csv"
    for _ in range(3):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 404:
                return None
            df = pd.read_csv(io.StringIO(r.text))
            df = df[["measured_on"] + [c for c in KEEP if c in df.columns]]
            df["measured_on"] = pd.to_datetime(df["measured_on"])
            return df
        except Exception:
            continue
    return None


if __name__ == "__main__":
    days = pd.date_range("2015-01-01", "2016-12-31", freq="D")
    with ThreadPoolExecutor(16) as ex:
        parts = [p for p in ex.map(day_file, days) if p is not None]
    raw = pd.concat(parts).sort_values("measured_on").set_index("measured_on")
    raw.to_pickle(os.path.join(OUT, "nist_roof_1min_2015_2016.pkl"))
    print("days", len(parts), "rows", len(raw), list(raw.columns))
    # ERA5 via Open-Meteo (UTC), one request per year
    om = []
    for y in (2015, 2016):
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=180, params={
            "latitude": LAT, "longitude": LON, "start_date": f"{y}-01-01", "end_date": f"{y}-12-31", "models": "era5",
            "elevation": "nan", "wind_speed_unit": "ms", "timezone": "GMT",
            "hourly": "temperature_2m,dew_point_2m,shortwave_radiation,cloud_cover,wind_speed_10m,surface_pressure,"
                      "total_column_integrated_water_vapour"})
        j = r.json()
        om.append(pd.DataFrame(j["hourly"]))
        print(y, {k: j[k] for k in ("latitude", "longitude", "elevation")})
    h = pd.concat(om)
    h["time"] = pd.to_datetime(h["time"])
    h = h.set_index("time")
    h = h.rename(columns={"temperature_2m": "t2m", "dew_point_2m": "d2m", "shortwave_radiation": "ssrd", "cloud_cover": "tcc",
                          "wind_speed_10m": "ws10", "surface_pressure": "sp", "total_column_integrated_water_vapour": "tcwv"})
    h["tcc"] = h["tcc"] / 100.0
    h["tcwv"] = h["tcwv"] / 10.0          # kg m-2 -> cm
    h.to_pickle(os.path.join(OUT, "era5_openmeteo_2015_2016.pkl"))
    print(h.describe().T[["mean", "min", "max"]])
