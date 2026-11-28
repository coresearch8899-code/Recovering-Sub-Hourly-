"""Figs. 2-5: data and closure target, sub-hourly gap diagnostics, shock marks, Hawkes diagnostics."""
import json
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import CAT, FIG_W2, GRID, INK, INK2, MUTED, SPLITS, WORK, panel, save, style
import closure as cl

style()
s5 = pd.read_pickle(os.path.join(WORK, "site5.pkl"))
ph = pd.read_pickle(os.path.join(WORK, "phys_fwd.pkl"))
cat = pickle.load(open(os.path.join(WORK, "catalogue_fwd.pkl"), "rb"))
P = pickle.load(open(os.path.join(WORK, "closure_fwd.pkl"), "rb"))
SC = json.load(open(os.path.join(WORK, "stats_closure.json")))
DG = json.load(open(os.path.join(WORK, "stats_diagnostics.json")))
SITE = json.load(open(os.path.join(WORK, "stats_site.json")))
loc = s5.index + pd.Timedelta(hours=7)
RN = ["R1 dry-clear", "R2 broken-cloud", "R3 monsoon-overcast"]

# ------------------------------------------------ Fig. 2: three contrasting days and the closure target
daily = pd.read_pickle(os.path.join(WORK, "regimes_daily.pkl"))
y1 = (s5.index >= SPLITS["fwd"][0][0]) & (s5.index < SPLITS["fwd"][0][1])
sdf = pd.DataFrame({"obs": s5["Tm"].values, "eta": ph["eta"].values, "day": s5["day"].values}, index=loc)
dstat = sdf[sdf["day"]].groupby(sdf[sdf["day"]].index.normalize()).agg(sd=("eta", lambda x: np.nanstd(np.diff(x))), n=("obs", "count"))
picks = []
for r in range(3):
    dd = daily.index[(daily["regime"] == r)]
    cand = dstat.loc[dstat.index.isin(dd) & (dstat["n"] >= 140) & (dstat.index > pd.Timestamp("2024-09-02"))]
    picks.append(cand["sd"].sort_values().index[int(len(cand) * (0.25 if r == 0 else 0.8 if r == 1 else 0.6))])
fig = plt.figure(figsize=(FIG_W2, 5.0))
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.42, wspace=0.28)
for k, dday in enumerate(picks):
    ax = fig.add_subplot(gs[0, k])
    m = (loc >= dday + pd.Timedelta(hours=5)) & (loc < dday + pd.Timedelta(hours=20))
    h = (loc[m] - dday).total_seconds() / 3600
    ax.plot(h, s5["Tm"].values[m], color=INK, lw=0.9, label="Observed $T_m$")
    ax.plot(h, ph["T_st"].values[m], color=CAT[2], lw=0.9, ls=(0, (4, 1.5)), label="Eq. (2), station forcing")
    ax.plot(h, ph["T_e"].values[m], color=CAT[1], lw=1.2, label="Eq. (2), hourly ERA5 ($\\mathcal{F}_{phys}$)")
    ax.set_title(f"{RN[k]}, {dday:%d %b %Y}", fontsize=7.5, loc="left")
    ax.set_xlim(5, 20)
    ax.set_xticks([6, 9, 12, 15, 18])
    ax.set_xlabel("Local time (h)")
    if k == 0:
        ax.set_ylabel("Module temperature (°C)")
    ax.grid(axis="y")
    panel(ax, "abc"[k], y=1.1)
fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=7)
fig.subplots_adjust(top=0.86)
ax = fig.add_subplot(gs[1, :2])
hr = loc.hour + loc.minute / 60
eta_d = pd.DataFrame({"eta": ph["eta"].values, "h": np.floor(hr * 2) / 2, "reg": s5["regime"].values})[y1]
for r in range(3):
    q = eta_d[eta_d["reg"] == r].groupby("h")["eta"].quantile([0.1, 0.5, 0.9]).unstack()
    ax.plot(q.index, q[0.5], color=CAT[r], lw=1.2, label=RN[r])
    ax.fill_between(q.index, q[0.1], q[0.9], color=CAT[r], alpha=0.13, lw=0)
ax.axhline(0, color=MUTED, lw=0.6)
ax.set_xlim(0, 24)
ax.set_xticks(range(0, 25, 3))
ax.set_xlabel("Local time (h)")
ax.set_ylabel("Closure target $\\eta$ (K)")
ax.legend(ncol=3, loc="lower center", fontsize=6.5)
ax.grid(axis="y")
panel(ax, "d")
ax = fig.add_subplot(gs[1, 2])
months = daily.groupby([daily.index.month, "regime"]).size().unstack(fill_value=0)
months = months.div(months.sum(1), axis=0)
bottom = np.zeros(12)
for r in range(3):
    ax.bar(months.index, months[r], bottom=bottom, color=CAT[r], width=0.8, edgecolor="white", lw=0.6, label=RN[r].split()[0])
    bottom += months[r].values
ax.set_xticks(range(1, 13))
ax.set_xticklabels("JFMAMJJASOND")
ax.set_ylabel("Share of days")
ax.set_ylim(0, 1)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=6.3, handlelength=1)
panel(ax, "e", y=1.13)
save(fig, "Fig2_closure_target")

# ------------------------------------------------ Fig. 3: diagnosing the sub-hourly gap
V = pd.DataFrame(DG["variance"])
H = pd.read_pickle(os.path.join(WORK, "diag_hourly.pkl"))
fig, axs = plt.subplots(1, 3, figsize=(FIG_W2, 2.6), gridspec_kw={"wspace": 0.38, "width_ratios": [1.3, 1, 1]})
ax = axs[0]
vd = V[V["period"] == "day"].reset_index(drop=True)
x = np.arange(len(vd))
w = 0.26
ax.bar(x - w, vd["R2_hourly_era5"], w, color=CAT[0], label="Hourly mean, ERA5-driven")
ax.bar(x, vd["R2_within_era5"], w, color=CAT[1], label="Within-hour, ERA5-driven")
ax.bar(x + w, vd["R2_within_station"], w, color=CAT[2], label="Within-hour, station-driven")
ax.set_xticks(x)
ax.set_xticklabels(["R1", "R2", "R3", "All"])
ax.set_ylabel("Variance explained by Eq. (2)")
ax.set_ylim(0, 1)
ax.legend(fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 1.32))
ax.grid(axis="y")
panel(ax, "a", y=1.25)
ax = axs[1]
bins = np.linspace(0, H["pred_gb"].quantile(0.995), 16)
b = np.digitize(H["pred_gb"], bins)
g = H.groupby(b)["n"].agg(["mean", "count"])
p = H.groupby(b)["pred_gb"].mean()
ax.plot([0, bins[-1]], [0, bins[-1]], color=MUTED, lw=0.6, ls="--")
ax.scatter(p, g["mean"], s=np.clip(g["count"] / 15, 8, 60), color=CAT[0], edgecolor="white", lw=0.5, zorder=3)
ax.set_xlabel("Predicted shocks per hour\n(gradient boosting, blocked CV)")
ax.set_ylabel("Observed shocks per hour")
ax.grid()
panel(ax, "b")
ax = axs[2]
vals = [DG["nb_glm"]["explained_deviance_train"], DG["nb_glm"]["explained_deviance_test"], DG["gbr"]["explained_deviance_cv"], DG["gbr"]["R2_within_sd_cv"]]
labs = ["GLM\nYr 1", "GLM\nYr 2", "GBR\ncount", "GBR\nSD"]
ax.bar(range(4), vals, color=[CAT[0], CAT[0], CAT[3], CAT[3]], width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.5, color=INK2)
ax.set_xticks(range(4))
ax.set_xticklabels(labs, fontsize=6)
ax.set_ylim(0, 1)
ax.set_ylabel("Deviance or variance explained")
ax.grid(axis="y")
panel(ax, "c")
save(fig, "Fig3_gap_diagnostics")

# ------------------------------------------------ Fig. 4: shock marks
mag = cat["mag"][cat["sel"]]
mrl = np.array(cat["mrl"])
u = P["u"]
fig, axs = plt.subplots(1, 4, figsize=(FIG_W2, 2.3), gridspec_kw={"wspace": 0.45})
ax = axs[0]
bb = np.arange(2, 24, 0.5)
ax.hist(mag, bb, color=CAT[0], edgecolor="white", lw=0.4)
ax.set_yscale("log")
ax.axvline(u, color=CAT[1], lw=1)
ax.text(u + 0.3, ax.get_ylim()[1] * 0.4, f"u = {u:.2f} K", color=INK2, fontsize=6.5)
ax.set_xlabel("Shock magnitude $m$ (K)")
ax.set_ylabel("Events (Year 1)")
panel(ax, "a")
ax = axs[1]
ax.fill_between(mrl[:, 0], mrl[:, 2] - 1.96 * mrl[:, 3], mrl[:, 2] + 1.96 * mrl[:, 3], color=CAT[0], alpha=0.2, lw=0)
ax.plot(mrl[:, 0], mrl[:, 2], color=CAT[0])
ax.axvline(u, color=CAT[1], lw=1)
ax.set_xlabel("Threshold (K)")
ax.set_ylabel("Mean excess (K)")
ax.grid()
panel(ax, "b")
ax = axs[2]
ax.fill_between(mrl[:, 0], mrl[:, 4] - 1.96 * mrl[:, 5], mrl[:, 4] + 1.96 * mrl[:, 5], color=CAT[0], alpha=0.2, lw=0)
ax.plot(mrl[:, 0], mrl[:, 4], color=CAT[0])
ax.axvline(u, color=CAT[1], lw=1)
ax.set_xlabel("Threshold (K)")
ax.set_ylabel("GPD shape $\\xi$")
ax.grid()
panel(ax, "c")
ax = axs[3]
pit = np.sort(cat["pit"])
n = len(pit)
pe = (np.arange(1, n + 1) - 0.5) / n
rng = np.random.default_rng(1)
env = np.sort(rng.random((1000, n)), axis=1)
ax.fill_between(pe, np.quantile(env, 0.025, 0), np.quantile(env, 0.975, 0), color=MUTED, alpha=0.3, lw=0, label="95% envelope")
ax.plot(pe, pit, color=CAT[1], lw=1.1, label="Covariate GPD")
ax.plot([0, 1], [0, 1], color=INK2, lw=0.5, ls="--")
ax.set_xlabel("Uniform quantile")
ax.set_ylabel("PIT of exceedances")
ax.legend(fontsize=6, loc="upper left")
panel(ax, "d")
save(fig, "Fig4_marks")

# ------------------------------------------------ Fig. 5: Hawkes diagnostics
BS = json.load(open(os.path.join(WORK, "stats_bootstrap_fwd.json")))
boots = pickle.load(open(os.path.join(WORK, "bootstrap_fwd.pkl"), "rb"))
fig = plt.figure(figsize=(FIG_W2, 2.7))
gs = fig.add_gridspec(2, 3, height_ratios=[2.2, 1], width_ratios=[1, 1.5, 1], wspace=0.42, hspace=0.12)
axs = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[:, 2])]
axm = fig.add_subplot(gs[1, 1], sharex=axs[1])
ax = axs[0]
for inc, col, lab in ((cat["inc_pois"], CAT[3], "Poisson (covariates)"), (cat["inc"], CAT[0], "Marked Hawkes")):
    z = np.sort(1 - np.exp(-inc))
    n = len(z)
    ax.plot((np.arange(1, n + 1) - 0.5) / n, z, color=col, lw=1.1, label=lab)
band = 1.36 / np.sqrt(n)
ax.plot([0, 1], [0, 1], color=INK2, lw=0.5)
ax.fill_between([0, 1], [-band, 1 - band], [band, 1 + band], color=MUTED, alpha=0.25, lw=0, label="KS 95% band")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Uniform quantile")
ax.set_ylabel("1 − exp(−ξ), rescaled intervals")
ax.legend(fontsize=6, loc="upper left")
panel(ax, "a")
ax = axs[1]
fit = __import__("importlib").import_module("S03_closure_fit")
Xd, Xn = fit.site_design(ph)
k = Xd.shape[1]
dday = picks[1]
m = (loc >= dday + pd.Timedelta(hours=6)) & (loc < dday + pd.Timedelta(hours=19))
idx = np.flatnonzero(m)
mu = np.where(s5["day"].values[idx], np.exp(Xd[idx] @ P["hawkes"][:k]), 0)
on = cat["on"][(cat["on"] >= idx[0]) & (cat["on"] <= idx[-1])]
mg = cat["mag"][(cat["on"] >= idx[0]) & (cat["on"] <= idx[-1])]
a, bta, gm = np.exp(P["hawkes"][k]), np.exp(P["hawkes"][k + 1]), P["hawkes"][k + 2]
t = np.arange(len(idx)) / 12
lam = mu.copy()
for o, mm in zip(on, mg):
    tt = t - (o - idx[0]) / 12
    lam += np.where(tt > 0, a * np.exp(gm * (mm - 2)) * np.exp(-bta * tt), 0)
h = 6 + t
ax.plot(h, lam, color=CAT[0], lw=1.1, label="$\\lambda(t)$")
ax.plot(h, mu, color=CAT[2], lw=0.9, ls="--", label="Background $\\mu(\\mathbf{x})$")
axm.vlines(6 + (on - idx[0]) / 12, 0, mg, color=CAT[1], lw=1.0)
axm.set_ylabel("m (K)")
axm.set_ylim(0, max(mg.max() * 1.1, 5) if len(mg) else 5)
axm.set_xlabel(f"Local time (h), {dday:%d %b %Y}")
plt.setp(ax.get_xticklabels(), visible=False)
ax.set_ylabel("Intensity (h$^{-1}$)")
ax.legend(fontsize=6, loc="upper left")
panel(ax, "b")
ax = axs[2]
ns = np.array([b["nstar"] for b in boots])
ax.hist(ns, np.linspace(0, ns.max() * 1.05, 20), color=CAT[0], edgecolor="white", lw=0.4)
ax.axvline(P["nstar"], color=CAT[1], lw=1.1)
ax.text(P["nstar"], ax.get_ylim()[1] * 0.92, f"  $n^*$ = {P['nstar']:.3f}", fontsize=6.5, color=INK2)
ax.set_xlabel("Branching ratio $n^*$\n(200 bootstrap refits)")
ax.set_ylabel("Replicates")
panel(ax, "c")
save(fig, "Fig5_hawkes")
print("site figures done; picks", picks)
