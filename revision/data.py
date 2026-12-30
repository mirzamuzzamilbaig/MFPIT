"""Rebuild the MFPIT dataset from data/raw with the errors of models/preprocess.py corrected.

Corrections:
  1. JRC YearlyHistory waterClass is 0 no data, 1 NOT water, 2 seasonal, 3 permanent. The label is the
     30 m share of classes 2 and 3 in each 1 km cell (revision/labels.py), water when it is at least half.
     Cells where half or more of the area was not observed that year, and open sea beyond the JRC maps, are masked.
  2. Rasters are 502 rows x 279 columns. They are read at native shape; the old code
     resampled them to 279 x 502, which squashed north-south and stretched east-west.
  3. Years without a JRC map (2022, 2023) get no label instead of a copy of 2021.
  4. Radar before 2017 is set to the channel mean (0 after z-scoring) and flagged by an
     availability channel, which takes the place of the JRC occurrence prior (never used).
  5. Zeros written where a product has no value (MOD16 over water and desert, TerraClimate over the sea,
     cloud gaps in Sentinel-2) are treated as missing, not as measurements.
  6. The water balance is computed in mm before standardisation, not from z-scores.
"""
import argparse, json, os
from pathlib import Path
import numpy as np, rasterio, torch

ROOT = Path(__file__).resolve().parent.parent
SHAPE = (502, 279)
CHANNELS = ["NDWI", "MNDWI", "P", "ET", "tmmx", "tmmn", "soil", "R", "DEM", "slope", "VV", "VH", "radar_available"]
TRAIN, VAL, TEST = range(int(os.environ.get("FIRST_YEAR", 2001)), 2018), (2018, 2019), (2020, 2021)   # every one of these years has its own JRC map
PATCH, STRIDE = 64, 32


def read(path, band=1):
    with rasterio.open(path) as d:
        a = d.read(band).astype("float32")
        if d.nodata is not None:
            a[a == d.nodata] = np.nan
    if a.shape != SHAPE:
        raise ValueError(f"{path}: shape {a.shape}, expected {SHAPE}")
    return a


def raw_year(raw, year):
    """[12, 13, H, W] in physical units with NaN for missing, plus the (label, valid) pair or None."""
    x = np.full((12, 13, *SHAPE), np.nan, "float32")
    missing = []
    for m in range(12):
        def get(folder, name, band=1):
            p = raw / folder / f"MFPIT_raw_{name}_{year}-{m + 1:02d}.tif"
            if not p.exists():
                missing.append(p.name)
                return np.nan
            return read(p, band)
        opt, b = (("modis_optical", (1, 2)) if year < 2017 else ("sentinel2", (7, 8)))
        x[m, 0], x[m, 1] = get(opt, opt, b[0]), get(opt, opt, b[1])
        gap = (x[m, 0] == 0) & (x[m, 1] == 0); x[m, :2, gap] = np.nan
        x[m, 2] = get("chirps", "chirps")
        et = get("modis_et", "modis_et"); x[m, 3] = np.where(et > 0, et, np.nan) * 0.1   # MOD16 scale factor -> mm
        for i in range(4):
            x[m, 4 + i] = get("terraclimate", "terraclimate", i + 1) * (0.1 if i < 3 else 1.0)
        x[m, 4:8, x[m, 4] == 0] = np.nan                        # sea
        if year >= 2017:
            x[m, 10], x[m, 11] = get("sar", "sar", 1), get("sar", "sar", 2)
    x[:, 8] = read(raw / "dem/MFPIT_raw_dem_static.tif")
    x[:, 9] = read(raw / "dem/MFPIT_raw_slope_static.tif")
    x[:, 12] = np.isfinite(x[:, 10]).any((-1, -2))[:, None, None]     # month by month: some 2017 months have no radar file
    x[~np.isfinite(x)] = np.nan
    label = None
    lab = np.load(raw / "labels_30m.npz")
    if f"water_{year}" in lab:                                  # JRC ends in 2021; the 2022 and 2023 exports are copies
        w, g = lab[f"water_{year}"], lab[f"gap_{year}"]
        sea = np.isnan(x[:, 4]).all(0) & (w < .5)               # open sea outside the JRC maps: neither water nor land there
        label = ((w / np.maximum(1 - g, 1e-6) >= .5).astype("float32"), ((g < .5) & ~sea).astype("float32"))
    return x, label, sorted(set(missing))


def balance_mm(x):
    """Annual P - ET - R in mm per pixel; missing ET (MOD16 has none over water/desert) counts as NaN."""
    return np.nansum(x[:, 2], 0) - np.nansum(x[:, 3], 0) - np.nansum(x[:, 7], 0)


def starts(n):
    s = list(range(0, n - PATCH + 1, STRIDE))
    return s if s[-1] == n - PATCH else s + [n - PATCH]


TILES = [(r, c) for r in starts(SHAPE[0]) for c in starts(SHAPE[1])]


def build(raw, out, years):
    out.mkdir(parents=True, exist_ok=True)
    n, s1, s2, bal, log = np.zeros(13), np.zeros(13), np.zeros(13), [], {}
    for y in years:
        x, lab, miss = raw_year(raw, y)
        b = balance_mm(x)
        if y in TRAIN:
            for c in range(12):
                v = x[:, c][np.isfinite(x[:, c])].astype("float64")
                n[c] += v.size; s1[c] += v.sum(); s2[c] += (v ** 2).sum()
            bal += [b[r:r + PATCH, k:k + PATCH].mean() for r, k in TILES]
        np.savez(out / f"{y}.npz", x=x, balance=b,
                 **({"y": lab[0], "valid": lab[1]} if lab else {}))
        log[y] = dict(missing=miss, water_fraction=float(lab[0].sum() / max(lab[1].sum(), 1)) if lab else None,
                      no_data_fraction=float(1 - lab[1].mean()) if lab else None)
        print(y, log[y]["water_fraction"], len(miss), "missing files", flush=True)
    n = np.maximum(n, 1); mean = s1 / n; std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    mean[12], std[12] = 0, 1
    json.dump(dict(mean=mean.tolist(), std=std.tolist(), balance_mu=float(np.mean(bal)), balance_sd=float(np.std(bal)), years=log),
              open(out / "stats.json", "w"), indent=1)


class Years(torch.utils.data.Dataset):
    """Tiles of the given years. Channels are z-scored with training statistics; missing values become 0."""
    def __init__(self, folder, years):
        st = json.load(open(Path(folder) / "stats.json"))
        mu, sd = (np.array(st[k], "float32")[None, :, None, None] for k in ("mean", "std"))
        self.years, self.d = list(years), {}
        for y in self.years:
            z = np.load(Path(folder) / f"{y}.npz")
            zero = np.zeros(SHAPE, "float32")
            self.d[y] = (torch.from_numpy(np.nan_to_num((z["x"] - mu) / sd)),
                         torch.from_numpy((z["balance"] - st["balance_mu"]) / st["balance_sd"]).float(),
                         torch.from_numpy(z["y"] if "y" in z else zero), torch.from_numpy(z["valid"] if "valid" in z else zero))
        self.idx = [(y, t) for y in self.years for t in range(len(TILES))]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        y, t = self.idx[i]; r, c = TILES[t]
        x, b, lab, val = self.d[y]
        s = (slice(r, r + PATCH), slice(c, c + PATCH))
        return x[(..., *s)], lab[s][None], val[s][None], b[s].mean(), t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--raw", type=Path, default=ROOT / "data/raw"); a.add_argument("--out", type=Path, default=ROOT / "data/revised")
    a.add_argument("--years", type=int, nargs=2, default=(2001, 2023))
    a = a.parse_args(); build(a.raw, a.out, range(a.years[0], a.years[1] + 1))
