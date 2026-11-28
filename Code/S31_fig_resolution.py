"""Resolution-damage figure of the submitted paper and the graphical abstract.
(a) TC-eq error of the observed series reduced to 10-60 min (block means, instantaneous samples); (b) resolution baseline E0-E4;
(c) TC-eq error against the damage-weighted distance of the estimators and closure variants."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CAT, FIG, FIG_W2, INK, INK2, WORK, panel, save, style

style()
J = lambda n: json.load(open(os.path.join(WORK, n)))
RD, BL, VA, AB = J("stats_resolution_damage.json"), J("stats_baselines.json"), J("stats_validation.json"), J("stats_ablation.json")
SPL = {"fwd": "Y1→Y2", "rev": "Y2→Y1"}

fig, axs = plt.subplots(1, 3, figsize=(FIG_W2, 2.65), gridspec_kw={"wspace": 0.42, "width_ratios": [1.0, 1.1, 1.15]})
ax = axs[0]
R = [5, 10, 15, 20, 30, 60]
for how, c, lab in (("block_mean", CAT[0], "Block means"), ("instantaneous", CAT[1], "Samples")):
    for s, ls, mk in (("fwd", "-", "o"), ("rev", "--", "s")):
        y = [100 * RD[s]["resolution_curve"][str(k)][how]["relerr"] for k in R]
        ax.plot(R, y, ls, marker=mk, ms=3.2, color=c, lw=1.0, label=f"{lab}, {SPL[s]}")
ax.axhline(0, color=INK2, lw=0.5)
ax.set_xticks([5, 10, 15, 20, 30, 60])
ax.set_xticklabels(["5", "10", "", "20", "30", "60"])
ax.set_xlabel("Resolution (min)")
ax.set_ylabel("TC-eq error (%)")
ax.set_ylim(-40, 19)
ax.legend(fontsize=6, loc="upper right")
ax.grid(axis="y")
panel(ax, "a")

ax = axs[1]
E = [("E0_obs_hourly", "E0"), ("E1_station_5min", "E1"), ("E2_station_hourly", "E2"), ("E3_era5_naive", "E3"), ("E4_closure", "E4")]
x = np.arange(len(E))
for j, s in enumerate(("fwd", "rev")):
    ax.bar(x + (j - 0.5) * 0.38, [100 * BL[s]["A"][e]["relerr"]["TC-eq"] for e, _ in E], 0.36, color=[CAT[0], "#9ec5f4"][j], label=SPL[s])
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xticks(x)
ax.set_xticklabels([b for _, b in E], fontsize=7)
ax.set_ylabel("TC-eq error (%)")
ax.set_ylim(-43, 24)
ax.legend(fontsize=6, loc="upper left")
ax.grid(axis="y")
panel(ax, "b")

ax = axs[2]
V = [("naive", "Hourly-only", CAT[1], "o"), ("bias_corrected", "Bias-corrected", CAT[3], "v"), ("full", "Full closure", CAT[0], "s"),
     ("poisson", "Poisson", CAT[6], "D"), ("no_shocks", "Residual only", CAT[2], "^"), ("shocks_only", "Shocks only", CAT[4], "<"),
     ("no_envelope", "No envelopes", CAT[7], "P")]
for v, lab, c, mk in V:
    for s, f in (("fwd", c), ("rev", "white")):
        d = RD[s]["damage_weighted"][v]
        ax.plot(100 * d["relerr"], d["W1_damage"], mk, ms=5, mfc=f, mec=c, mew=0.9, label=lab if s == "fwd" else None)
ax.axvline(0, color=INK2, lw=0.6)
ax.set_xlabel("TC-eq error (%)")
ax.set_ylabel("Damage-weighted distance (K)")
ax.set_ylim(1.2, 5.0)
ax.legend(fontsize=5.6, loc="upper left", ncol=1, handletextpad=0.2, borderaxespad=0.2)
ax.grid()
panel(ax, "c")
save(fig, "Fig_resolution_damage")

# ---------------- graphical abstract (readable at 13 x 5 cm)
v = np.load(os.path.join(WORK, "valid_series_fwd.npz"))
t = pd.DatetimeIndex(v["t"].astype("datetime64[m]")) + pd.Timedelta(hours=7)
obs, F, sim = v["obs"], v["F"], v["sims"][0]
day = pd.Series(np.abs(np.diff(obs, prepend=np.nan)), t).between_time("08:00", "17:00").groupby(lambda q: q.date()).agg(["mean", "count"])
day = day[day["count"] >= 100]
d0 = day["mean"].sort_values().index[int(0.9 * len(day))]
k = (t.date == d0) & (t.hour >= 6) & (t.hour < 19)
h = t[k].hour + t[k].minute / 60
fig = plt.figure(figsize=(13 / 2.54 * 1.5, 5 / 2.54 * 1.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 0.85, 0.85], wspace=0.5)
ax = fig.add_subplot(gs[0])
ax.plot(h, obs[k], color=INK, lw=0.9, label="Measured, 5 min")
ax.plot(h, F[k], color=CAT[1], lw=1.4, label="Hourly ERA5 + physics")
ax.plot(h, sim[k], color=CAT[0], lw=0.9, alpha=0.85, label="Physics + stochastic model (one member)")
ax.set_xlabel("Local time (h)")
ax.set_ylabel("Module temperature (°C)")
ax.set_ylim(top=np.nanmax(np.r_[obs[k], sim[k]]) + 14)
ax.legend(fontsize=6.6, loc="upper left")
ax = fig.add_subplot(gs[1])
q = [5, 10, 15, 20, 30, 60]
ax.plot(q, [100 * np.mean([RD[s]["resolution_curve"][str(m)]["block_mean"]["relerr"] for s in SPL]) for m in q], "-o", color=INK, ms=3.5, lw=1.1)
ax.set_xlabel("Averaging (min)")
ax.set_ylabel("Change of cycling stress (%)")
ax.set_xticks([5, 15, 30, 60])
ax.grid(axis="y")
ax = fig.add_subplot(gs[2])
EX = J("stats_external_nist.json")["local_physics"]["2016"]
nv = [100 * VA[s]["TC-eq"]["relerr_naive"] for s in SPL] + [100 * EX["relerr_naive"]]
cl_ = [100 * VA[s]["TC-eq"]["relerr_closure"] for s in SPL] + [100 * EX["relerr_closure"]]
x = np.arange(3)
ax.bar(x - 0.19, nv, 0.36, color=CAT[1], label="Hourly only")
ax.bar(x + 0.19, cl_, 0.36, color=CAT[0], label="Model")
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xticks(x)
ax.set_xticklabels(["Year 2", "Year 1", "External\nsite"], fontsize=6.8)
ax.set_ylabel("Cycling-stress error (%)")
ax.set_ylim(-55, 32)
ax.legend(fontsize=6.4, loc="upper left")
ax.grid(axis="y")
save(fig, "Graphical_abstract")
print("figures done", d0)
