"""ERA5 forcing and closure covariates on a 5-min grid, built identically at the site and at every
national grid cell (covariate parity, Section 2.2.2)."""
import numpy as np
import pandas as pd

from common import AZIM, TILT
from m2lib import clearsky, eps_sky, hourly_to_5min, poa


def alt_from_sp(sp_hpa):
    return float(44330.0 * (1 - (np.nanmean(sp_hpa) / 1013.25) ** 0.1903))


def build(h, lat, lon, times5=None, alt=None, tilt=TILT, azim=AZIM, tz_offset=7):
    """h: hourly DataFrame (UTC stamps) with ssrd (W m-2, mean of the hour ending at the stamp) and the
    instantaneous fields t2m, d2m (degC), ws10 (m s-1), tcc (-), tcwv (cm), sp (hPa).
    tz_offset (h) defines the local day used to fill the night-time clear-sky index (7 for Thailand).
    Returns (f5, hc): 5-min forcing and hourly covariates (hour ending at the stamp)."""
    if times5 is None:
        times5 = pd.date_range(h.index[0], h.index[-1], freq="5min")
    if alt is None:
        alt = alt_from_sp(h["sp"].values)
    sp5, cs5 = clearsky(times5, lat, lon, alt)
    ghi_cs5 = pd.Series(cs5["ghi"].values, times5)
    gcs_h = ghi_cs5.resample("1h", label="right", closed="right").mean().reindex(h.index)
    sel_h = pd.Series(np.sin(np.radians(90 - sp5["apparent_zenith"].values)).clip(0, None), times5) \
        .resample("1h", label="right", closed="right").mean().reindex(h.index)

    kc = (h["ssrd"] / gcs_h).where(gcs_h > 20).clip(0, 1.3)
    day_key = (h.index + pd.Timedelta(hours=tz_offset)).normalize()
    kc_f = kc.groupby(day_key).transform(lambda s: s.ffill().bfill()).fillna(0.0)
    kc5 = hourly_to_5min(times5, h.index, kc_f.values, ending=True).clip(0, 1.3)
    ghi5 = kc5 * ghi_cs5.values
    # restore the ERA5 hourly energy exactly
    g5 = pd.Series(ghi5, times5)
    ratio = (h["ssrd"] / g5.resample("1h", label="right", closed="right").mean().reindex(h.index)).clip(0.5, 2.0).fillna(1.0)
    r5 = ratio.reindex(pd.DatetimeIndex(times5).ceil("1h")).values
    ghi5 = np.where(np.isfinite(r5), ghi5 * r5, ghi5)
    poa5 = poa(pd.Series(ghi5, times5), sp5, times5, tilt, azim)
    poa_cs5 = poa(ghi_cs5, sp5, times5, tilt, azim)

    inst = {}
    for c in ["t2m", "d2m", "ws10", "tcc", "tcwv", "sp"]:
        inst[c] = hourly_to_5min(times5, h.index, h[c].values, ending=False)
    f5 = pd.DataFrame({"ghi": ghi5, "poa": poa5, "poa_cs": poa_cs5, "Ta": inst["t2m"], "Td_raw": inst["d2m"], "ws10": inst["ws10"],
                       "N": inst["tcc"].clip(0, 1), "w": inst["tcwv"], "p": inst["sp"],
                       "zen": sp5["apparent_zenith"].values, "sina": np.sin(np.radians(90 - sp5["apparent_zenith"].values))},
                      index=times5)
    f5["kc5"] = kc5
    f5["eps"] = eps_sky(f5["w"].values, f5["N"].values)
    f5["day"] = f5["zen"] < 85.0                        # solar elevation above 5 deg

    # hourly covariates: instantaneous fields averaged over the two analyses bounding the hour
    hc = pd.DataFrame(index=h.index)
    for c in ["tcc", "tcwv", "t2m", "d2m", "ws10"]:
        hc[c] = 0.5 * (h[c] + h[c].shift(1)).bfill()
    hc["kc"] = kc
    hc["kc_f"] = kc_f
    hc["gcs"] = gcs_h
    hc["ssrd"] = h["ssrd"]
    hc["sina"] = sel_h
    hc["dayh"] = gcs_h > 20
    if "tp" in h:
        wet = h["tp"] > 0.1
        hc["rain"] = wet | wet.shift(1, fill_value=False) | wet.shift(2, fill_value=False)
    return f5, hc, alt


def daily_features(hc, tz_offset=7):
    """Daily (local-day) features for the regime classifier: mean tcwv, mean tcc and the daily clear-sky index."""
    day = (hc.index - pd.Timedelta(hours=1) + pd.Timedelta(hours=tz_offset)).normalize()
    g = hc.groupby(day)
    d = pd.DataFrame({"tcwv": g["tcwv"].mean(), "tcc": g["tcc"].mean(),
                      "kc": g["ssrd"].sum() / g["gcs"].sum().where(g["gcs"].sum() > 0)})
    return d


def hour_of(times5):
    """Hourly stamp (end of the interval) that a 5-min time belongs to."""
    return pd.DatetimeIndex(times5).ceil("1h")
