"""Reproducibility record: fixed constants inherited from the companion study (Appendix A), software versions
and hardware, written to work/stats_repro.json for the manuscript."""
import json
import os
import platform
import sys
from importlib.metadata import version

from common import EPS_B, FS, U0, WORK
from m2lib import CP, LE, LV, SKY

pk = ["numpy", "scipy", "pandas", "numba", "pvlib", "xarray", "statsmodels", "scikit-learn", "SALib", "rainflow", "joblib",
      "matplotlib", "cartopy", "python-docx"]
vers = {}
for p in pk:
    try:
        vers[p] = version(p)
    except Exception:
        vers[p] = None
out = {"sky": {k: (v if isinstance(v, (int, float)) else [float(x) for x in v]) for k, v in SKY.items()},
       "F_s": float(FS), "eps_b": EPS_B, "Le": LE, "Lv": LV, "cp": CP, "u0": U0,
       "python": sys.version.split()[0], "packages": vers, "platform": platform.platform(),
       "cpu": platform.processor(), "n_cpu": os.cpu_count()}
json.dump(out, open(os.path.join(WORK, "stats_repro.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
