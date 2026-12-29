"""Map figures drawn from the data itself, with scale bar, north arrow and legend.
  python revision/maps.py --raw data/raw --flood reference_2022_1km_gridmatched.tif --out figures
"""
import argparse
from pathlib import Path
import numpy as np, rasterio, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
plt.rcParams.update({"font.family": "serif", "font.size": 8})


def furniture(ax, b):
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)"); ax.set_aspect(1 / np.cos(np.radians(25.75)))
    deg = 50 / (111.32 * np.cos(np.radians(b.bottom + .3))); x0, y0 = b.right - deg - .15, b.bottom + .17
    ax.add_patch(plt.Rectangle((x0 - .08, y0 - .1), deg + .16, .38, fc="white", ec="none", alpha=.85, zorder=4))
    ax.plot([x0, x0 + deg], [y0, y0], "k-", lw=2, zorder=5); ax.text(x0 + deg / 2, y0 + .05, "50 km", ha="center", va="bottom", zorder=5)
    ax.annotate("N", xy=(b.right - .18, b.top - .12), xytext=(b.right - .18, b.top - .5), ha="center", va="center", zorder=5,
                arrowprops=dict(arrowstyle="-|>", color="k"), bbox=dict(fc="white", ec="none", alpha=.85, pad=1))


def main():
    a = argparse.ArgumentParser(); a.add_argument("--raw", type=Path, required=True); a.add_argument("--flood", type=Path, required=True); a.add_argument("--out", type=Path, required=True); a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with rasterio.open(a.raw / "dem/MFPIT_raw_dem_static.tif") as d: dem, b = d.read(1).astype(float), d.bounds
    with rasterio.open(a.flood) as d: flood, w = d.read(1), d.read(2)
    ext = (b.left, b.right, b.bottom, b.top)
    with rasterio.open(sorted((a.raw / "terraclimate").glob("*_2021-06.tif"))[0]) as d: sea = (d.read(1) == 0) & (w < .5)
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 6.3), constrained_layout=True, sharey=True)
    im = ax[0].imshow(np.clip(dem, 0, 300), extent=ext, cmap="Greys", alpha=.75); fig.colorbar(im, ax=ax[0], shrink=.6, label="Elevation (m, capped at 300)")
    ax[0].imshow(np.ma.masked_less(w, .5) * 0 + 1, extent=ext, cmap=ListedColormap(["#1f6fb4"])); ax[0].legend(handles=[Patch(color="#1f6fb4", label="Water in 2021 (JRC)")], loc="upper center", bbox_to_anchor=(.5, -.09), frameon=False, ncol=1)
    ax[0].imshow(np.ma.masked_equal(sea, 0), extent=ext, cmap=ListedColormap(["#b9c4cc"])); ax[0].set_title("(a) Study area")
    k = np.where(w >= .5, 1, np.where(flood >= .5, 2, np.where(sea, 3, 0))); ax[1].imshow(k, extent=ext, cmap=ListedColormap(["#f2f0ea", "#1f6fb4", "#d95f0e", "#b9c4cc"]), interpolation="nearest")
    ax[1].legend(handles=[Patch(color="#1f6fb4", label="Water in 2021 (JRC)"), Patch(color="#d95f0e", label="Flooded Aug–Sep 2022 (TU Wien)"), Patch(fc="#f2f0ea", ec="k", lw=.4, label="Not water"), Patch(color="#b9c4cc", label="Open sea, not mapped by JRC (excluded)")], loc="upper center", bbox_to_anchor=(.5, -.09), frameon=False, ncol=1)
    ax[1].set_title("(b) Independent 2022 flood reference")
    for x in ax: furniture(x, b); x.set_xlim(b.left, b.right); x.set_ylim(b.bottom, b.top)
    ax[1].set_ylabel(""); fig.savefig(a.out / "study_area.pdf"); fig.savefig(a.out / "study_area.png", dpi=300)


if __name__ == "__main__":
    main()
