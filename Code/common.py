"""Shared constants, paths, plotting style and small physical helpers (Methodology 2)."""
import os

import numpy as np

# package-relative paths; each can be overridden by an environment variable
CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("M2_OUT", CODE)                                   # outputs: work/ and figures/
PKG_DATA = os.environ.get("M2_DATA", os.path.join(os.path.dirname(CODE), "07_Data"))
D_STATION = os.path.join(PKG_DATA, "D1_station_RESTRICTED")
D_ERA5SITE = os.path.join(PKG_DATA, "D2_era5_site")
D_COMPANION = os.path.join(PKG_DATA, "D3_companion_constants")
TH = os.path.join(PKG_DATA, "D4_era5_thailand")
NIST = os.path.join(PKG_DATA, "D5_external_site_NIST")
WORK = os.path.join(ROOT, "work")
FIG = os.path.join(ROOT, "figures")
TAB = os.path.join(ROOT, "tables")
for _d in (WORK, FIG, TAB):
    os.makedirs(_d, exist_ok=True)


def inp(name):
    """Path of an input file in the data folder."""
    for d in (D_STATION, D_ERA5SITE, D_COMPANION, TH):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise FileNotFoundError(f"{name}: not in {PKG_DATA}; the station record (D1) is available on request")

SITE_LAT, SITE_LON, SITE_ALT = 20.0, 100.0, 400.0
TILT, AZIM = 11.5, 30.0          # inferred in the companion study by transposition fit
FS = (1 + np.cos(np.radians(TILT))) / 2

# hydrological years (UTC bounds; station clock already corrected in the companion study)
Y1 = ("2024-09-01", "2025-09-01")
Y2 = ("2025-09-01", "2026-10-09 16:00")          # last time step at which every ERA5 forcing field of the site box is valid
SPLITS = {"fwd": (Y1, Y2), "rev": (Y2, Y1)}

SIGMA = 5.670374419e-8
KB = 8.617333e-5               # eV K-1
K0 = 273.15
EPS_B = 0.90                   # back-sheet emissivity, as in the companion study
U0 = 2.0                       # shock detection threshold (K)
DT = 300.0                     # s

DPI = 900
FIG_W1, FIG_W2 = 3.54, 7.48    # Elsevier single / double column (in)

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SEQ = ["#fbf0d9", "#f6d38f", "#eda100", "#d2711b", "#a84a1a", "#6e2c12"]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIV = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f2a8a8", "#e34948", "#a32a2a"]


def esat(t_c):
    """Saturation vapour pressure over water (hPa), Magnus form (Alduchov and Eskridge, 1996)."""
    return 6.1094 * np.exp(17.625 * t_c / (t_c + 243.04))


def dewpoint(t_c, rh):
    g = np.log(np.clip(rh, 1e-3, 100) / 100.0) + 17.625 * t_c / (t_c + 243.04)
    return 243.04 * g / (17.625 - g)


def cmap(colors, name="c"):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)


def style():
    import matplotlib as mpl
    from cycler import cycler
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.0, "savefig.dpi": DPI, "figure.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c3c2b7", "xtick.color": INK2, "ytick.color": INK2,
        "axes.labelcolor": INK, "text.color": INK, "axes.prop_cycle": cycler(color=CAT),
        "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "mathtext.default": "regular",
    })


def save(fig, name):
    """Elsevier artwork: 900-dpi PNG (Word file), 900-dpi LZW TIFF (upload) and vector PDF."""
    import matplotlib.pyplot as plt
    from PIL import Image
    base = os.path.join(FIG, name)
    fig.savefig(base + ".png", dpi=DPI)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(base + ".png")
    rgb = Image.new("RGB", im.size, "white")
    rgb.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None)
    rgb.save(base + ".tif", dpi=(DPI, DPI), compression="tiff_lzw")


def panel(ax, letter, x=0.0, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
