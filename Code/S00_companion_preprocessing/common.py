"""Shared constants, paths and physical helper functions."""
import os

import numpy as np

# paths relative to the package (the folder that holds scripts/); each can be overridden by an environment variable
ROOT = os.environ.get("M1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("M1_DATA", os.path.join(os.path.dirname(ROOT), "Data_1"))              # ERA5 downloads
STATION = os.environ.get("M1_STATION", os.path.join(os.path.dirname(ROOT), "metro_data"))   # rooftop station exports
WORK = os.path.join(ROOT, "work")
FIG = os.path.join(ROOT, "figures")
TAB = os.path.join(ROOT, "tables")
for _d in (WORK, FIG, TAB):
    os.makedirs(_d, exist_ok=True)

# Nominal site position (centre of the ERA5 site box); replace with surveyed values if available
SITE_LAT, SITE_LON, SITE_ALT = 20.0, 100.0, 400.0
TZ_OFFSET_H = 7  # station clock is local time (UTC+7)
CLOCK_CORR_MIN = -20  # logger runs ~20 min late against solar time (03a_clock_check.py)

SIGMA = 5.670374419e-8
LV = 2.45e6          # J kg-1
RV = 461.5           # J kg-1 K-1
RD = 287.05
CP = 1005.0
LE = 0.85            # Lewis number of water vapour in air
K0 = 273.15

DPI = 900
FIG_W1, FIG_W2 = 3.54, 7.48   # Elsevier single / double column width (in)


def esat(t_c):
    """Saturation vapour pressure over water (hPa), Magnus form, Alduchov & Eskridge (1996)."""
    return 6.1094 * np.exp(17.625 * t_c / (t_c + 243.04))


def dewpoint(t_c, rh):
    g = np.log(np.clip(rh, 1e-3, 100) / 100.0) + 17.625 * t_c / (t_c + 243.04)
    return 243.04 * g / (17.625 - g)


def rho_v(e_hpa, t_k):
    """Water-vapour density (kg m-3) from vapour pressure (hPa) and temperature (K)."""
    return e_hpa * 100.0 / (RV * t_k)


# categorical slots in fixed order (validated reference palette), ink and ramps
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIV = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f2a8a8", "#e34948", "#a32a2a"]
REGIME_NAMES = ["R1 dry westerly", "R2 north-east easterly", "R3 transitional moist", "R4 south-west monsoon"]


def cmap_seq():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)


def cmap_div():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("divbr", DIV)


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.0, "savefig.dpi": DPI, "figure.dpi": DPI,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c3c2b7", "xtick.color": INK2, "ytick.color": INK2,
        "axes.labelcolor": INK, "text.color": INK, "axes.prop_cycle": __import__("cycler").cycler(color=CAT),
        "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def save(fig, name):
    """Elsevier artwork: 900-dpi PNG (for the Word file), 900-dpi LZW TIFF (for upload) and vector PDF."""
    import matplotlib.pyplot as plt
    base = os.path.join(FIG, name)
    fig.savefig(base + ".png", dpi=DPI)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(base + ".png")
    rgb = Image.new("RGB", im.size, "white")
    rgb.paste(im, mask=im.split()[-1])                      # flatten alpha onto white
    rgb.save(base + ".tif", dpi=(DPI, DPI), compression="tiff_lzw")


def panel(ax, letter):
    ax.text(0.0, 1.05, f"({letter})", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8, fontweight="bold")
