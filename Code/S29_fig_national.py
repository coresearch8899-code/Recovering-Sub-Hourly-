"""Figs. 8-10: national stress maps, naive bias and variability, uncertainty attribution and sensitivity."""
import json
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from common import CAT, DIV, FIG_W2, INK, INK2, MUTED, SEQ, SEQ_BLUE, SITE_LAT, SITE_LON, WORK, cmap, panel, save, style

style()
M = np.load(os.path.join(WORK, "national_maps.npz"))
SB = json.load(open(os.path.join(WORK, "stats_sobol.json")))
cells, lat, lon = M["cells"], M["lat"], M["lon"]
med, flag = M["med"], M["flag"]
PC = ccrs.PlateCarree()


def grid(vals):
    g = np.full((len(lat), len(lon)), np.nan)
    g[cells[:, 0], cells[:, 1]] = vals
    return g


def base(ax):
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f0efec", zorder=0)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.4, edgecolor=INK2)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.4, edgecolor=INK2)
    ax.set_extent([97, 106, 5.3, 20.7], crs=PC)
    ax.plot(SITE_LON, SITE_LAT, marker="*", ms=6, mfc=CAT[1], mec="white", mew=0.5, transform=PC, zorder=5)


def mappanel(ax, vals, cm, label, letter, norm=None, vmin=None, vmax=None, show_flag=True):
    if norm is None and vmin is None:
        vmin, vmax = np.nanpercentile(vals, 1), np.nanpercentile(vals, 99)
    pc = ax.pcolormesh(lon, lat, grid(vals), cmap=cm, norm=norm, vmin=None if norm else vmin, vmax=None if norm else vmax,
                       shading="nearest", transform=PC)
    base(ax)
    if show_flag and flag.any():
        ax.scatter(lon[cells[flag, 1]], lat[cells[flag, 0]], s=1.5, c=INK, marker=".", lw=0, transform=PC, zorder=4)
    cb = plt.colorbar(pc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03, aspect=18)
    cb.set_label(label, fontsize=6.8)
    if norm is not None:
        from matplotlib.ticker import FixedLocator, NullLocator
        tk = [t for t in (0.8, 0.9, 1.0, 1.1, 1.2) if norm.vmin <= t <= norm.vmax]
        cb.ax.xaxis.set_major_locator(FixedLocator(tk))
        cb.ax.xaxis.set_minor_locator(NullLocator())
        cb.ax.set_xticklabels([f"{t:.1f}" for t in tk])
    cb.ax.tick_params(labelsize=6.3, which="both")
    ax.text(0.0, 1.02, f"({letter})", transform=ax.transAxes, fontsize=8, fontweight="bold")


# ------------------------------------------------ Fig. 8: component maps and TMMSI
fig, axs = plt.subplots(1, 4, figsize=(FIG_W2, 3.7), subplot_kw={"projection": PC}, gridspec_kw={"wspace": 0.08})
mappanel(axs[0], med[:, 0], cmap(SEQ), "TC-eq yr$^{-1}$\n(TC200 equivalents)", "a")
mappanel(axs[1], med[:, 1], cmap(SEQ_BLUE), "DH-eq yr$^{-1}$\n(DH1000 equivalents)", "b")
mappanel(axs[2], med[:, 2], cmap(SEQ_BLUE), "Time of wetness\n(h yr$^{-1}$)", "c")
tm = M["tmmsi"]
lim = np.nanpercentile(np.abs(np.log(tm)), 99)
mappanel(axs[3], tm, cmap(DIV), "TMMSI (–), normalised\nby component medians", "d", norm=LogNorm(np.exp(-lim), np.exp(lim)))
save(fig, "Fig9_national_stress")

# ------------------------------------------------ Fig. 9: naive bias, interannual variability, extrapolation
fig, axs = plt.subplots(1, 4, figsize=(FIG_W2, 3.7), subplot_kw={"projection": PC}, gridspec_kw={"wspace": 0.08})
for j, lab in enumerate(["TC-eq", "DH-eq", "ToW"]):
    b = 100 * M["nbias"][:, j]
    if np.nanmax(b) < 0:           # one-signed: single-hue ramp over the actual range
        mappanel(axs[j], b, cmap(SEQ_BLUE[::-1]), f"Hourly-only bias, {lab} (%)", "abc"[j], show_flag=False)
    else:
        lim = np.nanpercentile(np.abs(b), 99)
        mappanel(axs[j], b, cmap(DIV), f"Hourly-only bias, {lab} (%)", "abc"[j], vmin=-lim, vmax=lim, show_flag=False)
mappanel(axs[3], 100 * M["iav"][:, 0], cmap(SEQ), "Interannual CV of\nTC-eq, 2021–2025 (%)", "d")
save(fig, "Fig11_naive_bias")

# ------------------------------------------------ Fig. 10: uncertainty attribution and sensitivity
fig, axs = plt.subplots(1, 3, figsize=(FIG_W2, 2.6), gridspec_kw={"wspace": 0.42, "width_ratios": [1.4, 1, 1]})
ax = axs[0]
groups = ["parameters", "stochastic", "damage model"]
gl = ["Closure\nparameters", "Stochastic\nvariability", "Damage\nmodel"]
cells_s = SB["cells"]
for j, (m, off, col) in enumerate((("TC", -0.18, CAT[3]), ("DH", 0.18, CAT[0]))):
    q = np.array([np.nanpercentile([max(c[m]["ST"][g], 1e-6) for c in cells_s], [10, 50, 90]) for g in groups])
    ax.bar(np.arange(3) + off, q[:, 1], 0.34, color=col, label=f"{m}-eq")
    ax.errorbar(np.arange(3) + off, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="none", color=INK, lw=0.7, capsize=1.5)
ax.set_xticks(range(3))
ax.set_xticklabels(gl, fontsize=6.5)
ax.set_ylabel("Total-order Sobol index $S_T$\n(median, 10–90% over cells)")
ax.set_yscale("log")
ax.set_ylim(1e-5, 2)
ax.legend(fontsize=6.5, loc="upper left")
ax.grid(axis="y")
panel(ax, "a")
ax = axs[1]
er = M["exp_rel"]
x = np.arange(3)
for k, (lab, col) in enumerate((("Wind −30%", CAT[3]), ("Wind +30%", CAT[0]))):
    q = np.nanpercentile(100 * er[:, k, :], [10, 50, 90], axis=0)
    ax.bar(x + (k - 0.5) * 0.36, q[1], 0.34, color=col, label=lab)
    ax.errorbar(x + (k - 0.5) * 0.36, q[1], yerr=[q[1] - q[0], q[2] - q[1]], fmt="none", color=INK, lw=0.7, capsize=1.5)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xticks(x)
ax.set_xticklabels(["TC-eq", "DH-eq", "ToW"])
ax.set_ylabel("Change relative to nominal (%)")
ax.legend(fontsize=6.3, loc="upper right")
ax.grid(axis="y")
panel(ax, "b")
ax = axs[2]
ax.hist(M["rho"], 30, color=CAT[0], edgecolor="white", lw=0.4)
ax.set_xlabel("Spearman ρ with the\nequal-weight ranking")
ax.set_ylabel("Weight draws")
panel(ax, "c")
save(fig, "Fig10_uncertainty")
print("national figures done")
