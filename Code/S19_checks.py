"""Auxiliary diagnostics quoted in the text: wet hours lost when the observed module temperature is paired
with the mapped ERA5 dew point, and the range of the naive thermal-cycling bias over the national cells."""
import json
import os

import numpy as np
import pandas as pd

from common import SPLITS, WORK
from m2lib import metrics

s5 = pd.read_pickle(os.path.join(WORK, "site5.pkl"))
out = {}
for split in ("fwd", "rev"):
    ph = pd.read_pickle(os.path.join(WORK, f"phys_{split}.pkl"))
    te = SPLITS[split][1]
    m = (s5.index >= te[0]) & (s5.index < te[1])
    Tm, nr = s5["Tm"].values[m], np.zeros(m.sum(), bool)
    a = metrics(Tm, s5["Ta_st"].values[m], np.minimum(s5["Td_st"].values[m], s5["Ta_st"].values[m]), nr)
    b = metrics(Tm, s5["Ta"].values[m], ph["Td_e"].values[m], nr)
    out[f"tow_loss_era5_dew_{split}"] = float(100 * (1 - b[2] / a[2]))
M = np.load(os.path.join(WORK, "national_maps.npz"))
out["naive_tc_bias_range_pct"] = [float(100 * M["nbias"][:, 0].min()), float(100 * M["nbias"][:, 0].max())]
print(out)
json.dump(out, open(os.path.join(WORK, "stats_checks.json"), "w"), indent=1)
