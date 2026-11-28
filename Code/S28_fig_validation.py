"""Figs. 6-7: simulated days against observations, and out-of-sample validation of the damage metrics."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CAT, FIG_W2, INK, INK2, MUTED, WORK, panel, save, style

style()
V = json.load(open(os.path.join(WORK, "stats_validation.json")))
OOF = json.load(open(os.path.join(WORK, "stats_predictive_oof.json")))
v = np.load(os.path.join(WORK, "valid_series_fwd.npz"))
t = pd.to_datetime(v["t"], unit="m") + pd.Timedelta(hours=7)
obs, F, sims = v["obs"], v["F"], v["sims"].astype(float)
LAB = ["TC-eq", "DH-eq", "ToW"]

# ------------------------------------------------ Fig. 6: three test-year days
day = t.normalize()
dsd = pd.Series(np.abs(np.diff(obs, prepend=np.nan)), index=t).groupby(day).mean()
dcount = pd.Series(np.isfinite(obs), index=t).groupby(day).sum()
dsd = dsd[dcount > 280].dropna().sort_values()
picks = [dsd.index[int(len(dsd) * q)] for q in (0.15, 0.75, 0.97)]
fig, axs = plt.subplots(1, 3, figsize=(FIG_W2, 2.6), sharey=False, gridspec_kw={"wspace": 0.25})
for k, (ax, d0) in enumerate(zip(axs, picks)):
    m = (t >= d0 + pd.Timedelta(hours=5)) & (t < d0 + pd.Timedelta(hours=20))
    h = (t[m] - d0).total_seconds() / 3600
    q = np.quantile(sims[:, m], [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(h, q[0], q[2], color=CAT[0], alpha=0.18, lw=0, label="Closure, 5–95%")
    ax.plot(h, sims[0, m], color=CAT[0], lw=0.7, label="One closure member")
    ax.plot(h, F[m], color=CAT[1], lw=1.2, label="Hourly-only ($\\mathcal{F}_{phys}$)")
    ax.plot(h, obs[m], color=INK, lw=0.9, label="Observed")
    ax.set_xlim(5, 20)
    ax.set_xticks([6, 9, 12, 15, 18])
    ax.set_xlabel("Local time (h)")
    ax.set_title(f"{d0:%d %b %Y}", fontsize=7.5, loc="left")
    ax.grid(axis="y")
    panel(ax, "abc"[k], y=1.1)
axs[0].set_ylabel("Module temperature (°C)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7)
fig.subplots_adjust(top=0.78)
save(fig, "Fig6_example_days")

# ------------------------------------------------ Fig. 7: validation
fig = plt.figure(figsize=(FIG_W2, 5.2))
gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.38)
ax = fig.add_subplot(gs[0, 0])
xs = np.arange(3)
w = 0.13
cols = [(CAT[1], "Hourly-only"), (CAT[2], "Bias-corrected"), (CAT[0], "Closure")]
for s, (split, hatch) in enumerate((("fwd", None), ("rev", "////"))):
    for j, (c, lab) in enumerate(cols):
        key = ["relerr_naive", "relerr_bias_corr", "relerr_closure"][j]
        y = [100 * V[split][l][key] for l in LAB]
        ax.bar(xs + (j - 1) * w + (s - 0.5) * 3.2 * w, y, w, color=c, hatch=hatch, edgecolor="white", lw=0.3,
               label=f"{lab}" if s == 0 else None)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xticks(xs)
ax.set_xticklabels(LAB)
ax.set_ylabel("Relative error of annual total (%)")
ax.legend(fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, handlelength=1, columnspacing=0.8)
ax.text(0.98, 0.98, "solid: Y1→Y2\nhatched: Y2→Y1", transform=ax.transAxes, ha="right", va="top", fontsize=6, color=INK2)
ax.set_ylim(-42, 18)
ax.grid(axis="y")
panel(ax, "a", x=-0.28, y=1.12)

ax = fig.add_subplot(gs[0, 1])
for (r, c), col, lab in (((v["r_o"], v["c_o"]), INK, "Observed"), ((v["r_n"], v["c_n"]), CAT[1], "Hourly-only")):
    o = np.argsort(r)[::-1]
    ax.step(r[o], np.cumsum(c[o]), color=col, lw=1.1, label=lab, where="post")
from m2lib import rainflow
for j in range(10):
    rr, _, cc = rainflow(sims[j][np.isfinite(sims[j])])
    k = rr >= 1
    o = np.argsort(rr[k])[::-1]
    ax.step(rr[k][o], np.cumsum(cc[k][o]), color=CAT[0], lw=0.6, alpha=0.6, where="post", label="Closure members" if j == 0 else None)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Cycle range ΔT (K)")
ax.set_ylabel("Cycles ≥ ΔT (test year)")
ax.legend(fontsize=6, loc="lower left")
ax.grid(which="major")
panel(ax, "b")

ax = fig.add_subplot(gs[0, 2])
names = ["W$_1$ naive", "W$_1$ closure"]
for s, split in enumerate(("fwd", "rev")):
    W = V[split]["W1"]
    ax.bar([s * 3, s * 3 + 1], [W["naive"], W["closure_median"]], color=[CAT[1], CAT[0]], width=0.8)
    ax.errorbar(s * 3 + 1, W["closure_median"], yerr=[[W["closure_median"] - W["closure_q05"]], [W["closure_q95"] - W["closure_median"]]],
                color=INK, lw=0.8, capsize=2)
    for xx, val in ((s * 3, W["naive"]), (s * 3 + 1, W["closure_median"])):
        ax.text(xx, val + 0.3, f"{val:.2f}" if val < 1 else f"{val:.1f}", ha="center", fontsize=6.3, color=INK2)
    ax.text(s * 3 + 0.5, -2.6, ["Y1→Y2", "Y2→Y1"][s], ha="center", fontsize=6.5, color=INK2)
ax.set_xticks([0, 1, 3, 4])
ax.set_xticklabels(["Hourly", "Closure", "Hourly", "Closure"], fontsize=6.5)
ax.set_ylabel("1-Wasserstein distance of\nrainflow ranges (K)")
ax.set_ylim(0, None)
ax.grid(axis="y")
panel(ax, "c")

for j, l in enumerate(LAB):
    ax = fig.add_subplot(gs[1, j])
    r = V["fwd"][l]
    x = np.arange(len(r["mo_obs"]))
    cal = OOF["fwd"]["test"][l]["ar1_full"]
    ax.fill_between(x, cal["mo_q05"], cal["mo_q95"], color=CAT[0], alpha=0.12, lw=0, step="mid", label="Predictive 90% PI")
    ax.fill_between(x, r["pred_mo_q05"], r["pred_mo_q95"], color=CAT[0], alpha=0.3, lw=0, step="mid", label="Param.-stoch. 90% range")
    ax.plot(x, r["mo_med"], color=CAT[0], lw=1.0, drawstyle="steps-mid", label="Closure median")
    ax.plot(x, r["mo_naive"], color=CAT[1], lw=1.0, drawstyle="steps-mid", label="Hourly-only")
    ax.plot(x, r["mo_obs"], color=INK, lw=0, marker="o", ms=3, label="Observed")
    ax.set_xticks(x[::2])
    ax.set_xticklabels([pd.Period(m).strftime("%b\n%y") for m in V["fwd"]["months"]][::2], fontsize=6)
    ax.set_ylabel({"TC-eq": "Monthly TC-eq", "DH-eq": "Monthly DH-eq", "ToW": "Monthly ToW (h)"}[l])
    ax.grid(axis="y")
    panel(ax, "def"[j])
    if j == 0:
        ax.set_ylim(top=0.0103)
        ax.legend(fontsize=5.6, loc="upper left")
save(fig, "Fig7_validation")
print("done", picks)
