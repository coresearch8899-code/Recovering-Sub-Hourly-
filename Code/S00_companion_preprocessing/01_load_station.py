"""Read the 5-min rooftop station exports and build one clean series.

Columns are matched by name (Thai headers), never by position, because the
order of the two plane-of-array fields changes in the 2026 exports.
"""
from common import ROOT, STATION  # noqa: E402  package-relative paths
import glob
import os

import numpy as np
import pandas as pd

SRC = STATION
OUT = os.path.join(ROOT, 'work')
os.makedirs(OUT, exist_ok=True)

# substring of the Thai header -> short name
COLMAP = [
    ("ความชื้นแวดล้อม", "RH"),
    ("แรงดันบรรยากาศ", "p"),
    ("มุมลม", "wdir"),
    ("สเกลความเร็วลม", "wscale"),
    ("ความเร็วลม(m/s)", "v"),
    ("อุณหภูมิโมดูล", "Tm"),
    ("อุณหภูมิโดยรอบ", "Ta"),
    ("รายวันตามความชัน", "H_poa"),
    ("ชั่วคราวตามความชัน", "G_poa"),
    ("ระนาบแนวนอนต่อวัน", "H_ghi"),
    ("ระนาบแนวนอนชั่วคราว", "G_ghi"),
]


def rename(cols):
    out = {}
    for c in cols:
        if c.startswith("เวลา"):
            out[c] = "time"
            continue
        for key, name in COLMAP:
            if key in c:
                out[c] = name
                break
    return out


frames = []
order_log = []
for path in sorted(glob.glob(os.path.join(SRC, "*", "*.csv"))):
    df = pd.read_csv(path, skiprows=1, encoding="utf-8-sig")
    mapping = rename(df.columns)
    df = df.rename(columns=mapping)
    order_log.append(tuple(c for c in df.columns if c in ("G_poa", "H_poa")))
    frames.append(df[[c for c in df.columns if c in set(mapping.values())]])

st = pd.concat(frames, ignore_index=True)
st["time"] = pd.to_datetime(st["time"])
st = st.drop_duplicates("time").set_index("time").sort_index()
for c in st.columns:
    st[c] = pd.to_numeric(st[c], errors="coerce")

full = pd.date_range(st.index.min().normalize(), st.index.max().normalize() + pd.Timedelta("23h55min"), freq="5min")
n_present = len(st)
st = st.reindex(full)
st.index.name = "time"

orders = pd.Series(order_log).value_counts()
print("files:", len(frames))
print("POA column orders:", orders.to_dict())
print("span:", st.index.min(), "->", st.index.max(), "days:", (st.index.max() - st.index.min()).days + 1)
print("records expected:", len(st), "present:", n_present)
core = ["RH", "p", "v", "Tm", "Ta", "G_poa", "G_ghi"]
miss = st[core].isna().any(axis=1)
print("records with any missing core value:", int(miss.sum()), f"({100 * miss.mean():.2f}%)")
print("RH>=100 share:", f"{100 * (st['RH'] >= 99.95).mean():.1f}%")
print(st.describe().T.round(2))
st.to_parquet(os.path.join(OUT, "station_5min.parquet")) if False else st.to_pickle(os.path.join(OUT, "station_5min.pkl"))
