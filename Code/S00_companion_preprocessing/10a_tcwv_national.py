"""Cache the national hourly tcwv GRIB (2021-01 to 2026-10) as a float32 array."""
import os

import eccodes
import numpy as np

from common import DATA, WORK

path = os.path.join(DATA, "375e393886784785c11fdb7cb34dc5e5.grib")
times, fields = [], []
with open(path, "rb") as fh:
    while True:
        gid = eccodes.codes_grib_new_from_file(fh)
        if gid is None:
            break
        nj, ni = eccodes.codes_get(gid, "Nj"), eccodes.codes_get(gid, "Ni")
        vd, vt = eccodes.codes_get(gid, "validityDate"), eccodes.codes_get(gid, "validityTime")
        times.append(np.datetime64(f"{str(vd)[:4]}-{str(vd)[4:6]}-{str(vd)[6:]}T{vt // 100:02d}:00"))
        fields.append(eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32) / 10.0)  # cm
        eccodes.codes_release(gid)
t = np.array(times)
o = np.argsort(t)
np.save(os.path.join(WORK, "tcwv_TH.npy"), np.stack(fields)[o])
np.save(os.path.join(WORK, "tcwv_TH_time.npy"), t[o])
print(len(t), t.min(), t.max(), fields[0].shape)
