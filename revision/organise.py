"""Sort the downloaded MFPIT_raw_*.tif files into the folders data.py expects.
  python revision/organise.py --src Downloads --raw data/raw
"""
import argparse, shutil
from pathlib import Path
NAMES = ("modis_optical", "modis_et", "chirps", "terraclimate", "sentinel2", "sar", "jrc_water", "jrc_occurrence", "dem", "slope")
a = argparse.ArgumentParser(); a.add_argument("--src", type=Path, required=True); a.add_argument("--raw", type=Path, required=True); a = a.parse_args()
for f in sorted(a.src.glob("MFPIT_raw_*.tif")):
    k = next(n for n in NAMES if f.name.startswith(f"MFPIT_raw_{n}_"))
    d = a.raw / ("dem" if k == "slope" else k); d.mkdir(parents=True, exist_ok=True); shutil.copy2(f, d / f.name)
for d in sorted(p for p in a.raw.iterdir() if p.is_dir()): print(d.name, len(list(d.glob("*.tif"))))
