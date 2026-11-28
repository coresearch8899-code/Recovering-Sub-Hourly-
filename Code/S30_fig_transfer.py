"""Fig. 8: calibration and transfer. (a) Reliability of the central predictive intervals over complete test months (full
error model; zero-mean model dashed). (b) PIT histogram of monthly TC-eq, both splits. (c) Leave-one-climate-state-out
transfer: relative error of TC-eq for the naive estimate and the closure. (d) External site (NIST roof, 2016)."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from common import CAT, FIG_W2, INK, INK2, NIST, WORK, panel, save, style

style()
OOF = json.load(open(os.path.join(WORK, "stats_predictive_oof.json")))
TCV = json.load(open(os.path.join(WORK, "stats_transfer_cv.json")))
EXT = json.load(open(os.path.join(WORK, "stats_external_nist.json")))
LAB = ["TC-eq", "DH-eq", "ToW"]
fig, axs = plt.subplots(1, 4, figsize=(FIG_W2, 2.5), gridspec_kw={"wspace": 0.45, "width_ratios": [1, 1, 1.35, 1.0]})

ax = axs[0]
p = np.arange(0.1, 0.91, 0.1)
for j, l in enumerate(LAB):
    for tag, ls in (("ar1_full", "-"), ("ar1_zero", "--")):
        w = [OOF[s]["test"][l][tag]["mo_cov90"]["total"] for s in ("fwd", "rev")]      # pooled over months, not mean of directions
        y = np.average([[OOF[s]["test"][l][tag]["reliability"][f"{q:.1f}"] for q in p] for s in ("fwd", "rev")], axis=0, weights=w)
        ax.plot(p, y, ls, color=CAT[j], lw=1.1 if ls == "-" else 0.8, label=l if ls == "-" else None)
ax.plot([0, 1], [0, 1], color=INK2, lw=0.6)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.set_xlabel("Nominal coverage")
ax.set_ylabel("Empirical coverage\n(complete test months)")
ax.legend(fontsize=6.3, loc="upper left")
panel(ax, "a")

ax = axs[1]
pit = np.concatenate([OOF[s]["test"]["TC-eq"]["ar1_full"]["pit"] for s in ("fwd", "rev")])
ax.hist(pit, bins=np.linspace(0, 1, 6), color=CAT[0], edgecolor="white", lw=0.6)
ax.axhline(len(pit) / 5, color=INK2, lw=0.7, ls="--")
ax.set_xlabel("PIT, monthly TC-eq")
ax.set_ylabel("Months")
panel(ax, "b")

ax = axs[2]
folds = [("seasons", k) for k in TCV["seasons"]] + [("regimes", k) for k in TCV["regimes"]]
names = [k.split(" ")[0].capitalize() if g == "seasons" else k for g, k in folds]
x = np.arange(len(folds))
yn = [100 * TCV[g][k]["relerr_naive"]["TC-eq"] for g, k in folds]
yc = [100 * TCV[g][k]["relerr_closure"]["TC-eq"] for g, k in folds]
ax.bar(x - 0.19, yn, 0.36, color=CAT[1], label="Hourly-only")
ax.bar(x + 0.19, yc, 0.36, color=CAT[0], label="Closure")
ax.axhline(0, color=INK2, lw=0.6)
ax.axvline(2.5, color=INK2, lw=0.5, ls=":")
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=6.3)
ax.set_ylabel("TC-eq error, held-out state (%)")
ax.legend(fontsize=6.3, loc="upper right", ncol=1, borderaxespad=0.3)
ax.grid(axis="y")
panel(ax, "c")

ax = axs[3]
cases = [("local_physics", "2016"), ("local_physics", "warm season May-Sep 2016"), ("thai_physics", "2016")]
lbl = ["Year", "May–Sep", "Year,\nThai physics"]
x = np.arange(len(cases))
yn = [100 * EXT[a][b]["relerr_naive"] for a, b in cases]
yc = [100 * EXT[a][b]["relerr_closure"] for a, b in cases]
lo = [100 * EXT[a][b]["closure_q05"] for a, b in cases]
hi = [100 * EXT[a][b]["closure_q95"] for a, b in cases]
ax.bar(x - 0.19, yn, 0.36, color=CAT[1])
ax.bar(x + 0.19, yc, 0.36, color=CAT[0])
ax.errorbar(x + 0.19, yc, yerr=[np.array(yc) - lo, np.array(hi) - yc], fmt="none", color=INK, lw=0.7, capsize=1.5)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xticks(x)
ax.set_xticklabels(lbl, fontsize=6.3)
ax.set_ylabel("TC-eq error, NIST roof (%)")
ax.grid(axis="y")
panel(ax, "d")
save(fig, "Fig8_calibration_transfer")
print("fig8 done")
