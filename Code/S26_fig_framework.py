"""Fig. 1: workflow of the hybrid physics-stochastic framework."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import FIG_W2, INK, INK2, NIST, save, style

style()
fig, ax = plt.subplots(figsize=(FIG_W2, 4.3))
ax.set_xlim(0, 100)
ax.set_ylim(0, 60)
ax.axis("off")
FILL = {"data": "#cde2fb", "phys": "#e1e0d9", "stoch": "#fbdcc8", "eval": "#c9eedf"}


def box(x, y, w, h, text, kind, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=FILL[kind], ec="#898781", lw=0.6))
    lines = text.split("\n")
    ax.text(x + w / 2, y + h / 2, "\n".join(lines), ha="center", va="center", fontsize=6.0, color=INK, linespacing=1.25,
            fontweight="normal")
    ax.text(x + 0.8, y + h - 0.6, "", fontsize=1)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7, color=INK2))


# column 1: data
box(1, 46, 21, 11, "Rooftop station, 5 min\nT$_m$, T$_a$, RH, v, GHI, POA\nSep 2024 – Oct 2026", "data")
box(1, 31, 21, 11, "ERA5 hourly (site box\nand Thailand, 0.25°)\nssrd, tcc, tcwv, 2t, 2d, 10 m wind", "data")
box(1, 16, 21, 11, "Covariate parity\nonly fields available\nnationally enter the closure", "data")
# column 2: resolved physics and diagnostics
box(27, 46, 22, 11, "Eq. (2) energy balance\ncalibrated on station forcing\n(Year 1)", "phys")
box(27, 31, 22, 11, "F$_{phys}$ driven by ERA5\n(Erbs–Perez, RK4, 5 min)\nclosure target η = T$_m$ − F$_{phys}$", "phys")
box(27, 16, 22, 11, "Sub-hourly gap diagnostics\nvariance split, NB-GLM,\ngradient-boosting bound", "phys")
# column 3: stochastic closure
box(54, 46, 21, 11, "Shock catalogue\nruns of drops ≥ 2 K\nmarked point process, Eq. (3)", "stoch")
box(54, 31, 21, 11, "Marks: GPD tail above u\n+ empirical body, Eq. (4)\nrecovery τ$_r$ = C/U$_{eff}$", "stoch")
box(54, 16, 21, 11, "Scaled OU residual, Eq. (5)\n+ dew-point companion\ntwo envelopes, Eq. (6)", "stoch")
# column 4: evaluation and upscaling
box(80, 46, 19, 11, "Temporal splits, two directions\nwithheld climate states\nexternal site (NIST)", "eval")
box(80, 31, 19, 11, "Damage metrics\nrainflow TC-eq, Peck DH-eq,\nToW, TMMSI", "eval")
box(80, 16, 19, 11, "Thailand 2021–2025\n694 cells × 50 members\nSobol attribution", "eval")
for y in (51.5, 36.5):
    arrow(22.3, y, 26.7, y)
arrow(38, 45.7, 38, 42.3)
arrow(38, 30.7, 38, 27.3)
arrow(49.3, 36.5, 53.7, 36.5)
arrow(64.5, 45.7, 64.5, 42.3)
arrow(64.5, 30.7, 64.5, 27.3)
arrow(75.3, 36.5, 79.7, 36.5)
arrow(89.5, 45.7, 89.5, 42.3)
arrow(89.5, 30.7, 89.5, 27.3)
arrow(11.5, 30.7, 11.5, 27.3)
# legend
for i, (k, lab) in enumerate([("data", "Data"), ("phys", "Resolved physics"), ("stoch", "Stochastic closure"), ("eval", "Evaluation and upscaling")]):
    ax.add_patch(FancyBboxPatch((4 + 24 * i, 4.5), 3, 3, boxstyle="round,pad=0.1,rounding_size=0.5", fc=FILL[k], ec="#898781", lw=0.5))
    ax.text(8 + 24 * i, 6, lab, va="center", fontsize=7, color=INK2)
ax.text(50, 11.2, r"$T_m(t)=\mathcal{F}_{phys}(\mathbf{x}^{ERA5}_{1h};\boldsymbol{\theta}) + \eta(t)$,   $\eta$ = shocks + recovery + OU residual",
        ha="center", fontsize=7.5, color=INK)
save(fig, "Fig1_framework")
