"""1 km water labels from the public 30 m JRC yearly classification tiles (GSW v1.4).

The data/raw/jrc_water exports cannot be used as labels: Earth Engine sampled them from a pyramid level that
ignores never-wet land, so at 1 km they show about 29 % water where the 30 m maps show 17 %.
Here each 1 km cell gets the area fraction of 30 m pixels that were seasonal (2) or permanent (3) water.
Class 0 outside the maximum water extent is land that was never wet; class 0 inside it is a missing observation.

  python revision/labels.py --tiles DIR --extent extent.tif --grid any_raw_raster.tif --out data/raw/labels_30m.npz
DIR holds <year>.tif, the tile 60-70 E, 20-30 N of yearlyClassification<year>.
"""
import argparse
from pathlib import Path
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.windows import from_bounds


def main():
    a = argparse.ArgumentParser(); a.add_argument("--tiles", type=Path, required=True); a.add_argument("--extent", type=Path, required=True)
    a.add_argument("--grid", type=Path, required=True); a.add_argument("--out", type=Path, required=True); a = a.parse_args()
    with rasterio.open(a.grid) as g: T, S, b = g.transform, g.shape, g.bounds

    def read(p):
        with rasterio.open(p) as d:
            w = from_bounds(b.left - .02, b.bottom - .02, b.right + .02, b.top + .02, d.transform).round_offsets().round_lengths()
            return d.read(1, window=w), d.window_transform(w)

    def share(m, t):
        o = np.zeros(S, "float32")
        reproject(m.astype("float32"), o, src_transform=t, src_crs="EPSG:4326", dst_transform=T, dst_crs="EPSG:4326", resampling=Resampling.average)
        return o
    ext, te = read(a.extent); out = {}
    for p in sorted(a.tiles.glob("[12]*.tif")):
        c, t = read(p); assert c.shape == ext.shape and t == te, p
        out[f"water_{p.stem}"], out[f"gap_{p.stem}"] = share(c >= 2, t), share((c == 0) & (ext == 1), t)
        print(p.stem, "water %.4f gap %.4f" % (out[f"water_{p.stem}"].mean(), out[f"gap_{p.stem}"].mean()), flush=True)
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()
