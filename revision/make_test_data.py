"""Write random rasters with the real folder layout, to test that the pipeline runs. NEVER use them for results."""
import sys
from pathlib import Path
import numpy as np, rasterio
from rasterio.transform import from_bounds
raw = Path(sys.argv[1]); r = np.random.default_rng(0); H, W = 502, 279
yy, xx = np.mgrid[:H, :W]; dem = 100 + 50 * np.sin(yy / 40) + 30 * np.cos(xx / 25)
def w(folder, name, bands):
    (raw / folder).mkdir(parents=True, exist_ok=True)
    with rasterio.open(raw / folder / f"MFPIT_raw_{name}.tif", "w", driver="GTiff", height=H, width=W, count=len(bands), dtype="float32", crs="EPSG:4326", transform=from_bounds(67, 23.5, 69.5, 28, W, H)) as d:
        for i, b in enumerate(bands, 1): d.write(np.broadcast_to(b, (H, W)).astype("float32"), i)
w("dem", "dem_static", [dem]); w("dem", "slope_static", [np.abs(np.gradient(dem)[0])])
for y in range(2001, 2024):
    wet = r.normal(); water = dem < 75 + 8 * wet; n = lambda: r.normal(size=(H, W))
    w("jrc_water", f"jrc_water_{y}", [np.where(water, 3, 1) * (yy < 480)])
    for m in range(1, 13):
        s = f"{y}-{m:02d}"; idx = np.where(water, .3, -.3) + .3 * n()
        w("chirps", f"chirps_{s}", [np.maximum(0, 20 + 10 * wet + 5 * n())]); w("modis_et", f"modis_et_{s}", [np.where(water, np.nan, 300 + 50 * n())])
        w("terraclimate", f"terraclimate_{s}", [300 + n(), 200 + n(), 40 + n(), np.maximum(0, 5 + 3 * wet + n())])
        if y < 2017: w("modis_optical", f"modis_optical_{s}", [idx, idx + .1 * n()])
        else: w("sentinel2", f"sentinel2_{s}", [n()] * 6 + [idx, idx + .1 * n(), n()]); w("sar", f"sar_{s}", [np.where(water, -20, -10) + n(), np.where(water, -27, -17) + n()])
