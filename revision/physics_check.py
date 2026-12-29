"""Test the assumption behind the water-balance terms, and measure their residuals on the test years.

1. Does the observed water area of a tile follow P - ET - R from year to year? (labels only, no model)
2. Mean |storage head - balance| and |predicted area anomaly - balance| of every trained MFPIT run.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from data import Years, TILES, PATCH, TRAIN, VAL, TEST  # noqa: E402
from model import MFPITRev, CLIMATE                    # noqa: E402

a = argparse.ArgumentParser(); a.add_argument("--data", type=Path); a.add_argument("--results", type=Path); a = a.parse_args()
st = json.load(open(a.data / "stats.json"))
cut = lambda z: np.array([z[r:r + PATCH, c:c + PATCH] for r, c in TILES])
years = [*TRAIN, *VAL, *TEST]; area, bal = [], []
for y in years:
    z = np.load(a.data / f"{y}.npz"); v = cut(z["valid"]).sum((1, 2))
    area.append(cut(z["y"] * z["valid"]).sum((1, 2)) / np.maximum(v, 1)); bal.append((cut(z["balance"]).mean((1, 2)) - st["balance_mu"]) / st["balance_sd"])
area, bal = np.array(area), np.array(bal); n = len(TRAIN); mu, sd = area[:n].mean(0), np.maximum(area[:n].std(0), .01); an = (area - mu) / sd
ok = area[:n].std(0) > .01
r_tile = np.array([np.corrcoef(area[:, t], bal[:, t])[0, 1] for t in np.flatnonzero(ok)])
r_change = np.array([np.corrcoef(np.diff(area[:, t]), bal[1:, t])[0, 1] for t in np.flatnonzero(ok)])
region = np.corrcoef(area.mean(1), bal.mean(1))[0, 1]
out = dict(assumption=dict(years=len(years), tiles_with_variation=int(ok.sum()), region_mean_r=float(region), tile_r_median=float(np.median(r_tile)), tile_r_iqr=np.percentile(r_tile, [25, 75]).tolist(),
                           tile_r_median_year_to_year_change=float(np.median(r_change)), share_positive=float((r_tile > 0).mean()),
                           observed_area_residual_test=float(np.abs(an[-2:] - bal[-2:]).mean())), runs={})
np.savez(open(a.results / "tile_area_balance.cache", "wb"), years=years, area=area, balance=bal)
te = Years(a.data, TEST); T = len(TEST)
for f in sorted(a.results.glob("mfpit*.pth")):
    net = MFPITRev("mfca" if "mfca" in f.name else "concat"); net.load_state_dict(torch.load(f, map_location="cpu")); net.eval()
    with torch.no_grad(): s = np.array([net.physics(torch.stack([te[i][0] for i in range(k, min(k + 40, len(te)))])[:, :, CLIMATE].mean(1))[1][:, 0].numpy() for k in range(0, len(te), 40)]).ravel()
    m = np.load(f.with_suffix(".npz")); p = np.array([(cut(m[str(y)] * te.d[y][3].numpy()).sum((1, 2)) / np.maximum(cut(te.d[y][3].numpy()).sum((1, 2)), 1)) for y in TEST])
    b = bal[-T:]; q = (p - mu) / sd
    out["runs"][f.stem] = dict(storage_residual=float(np.abs(s - b.ravel()).mean()), storage_r=float(np.corrcoef(s, b.ravel())[0, 1]), map_area_residual=float(np.abs(q - b).mean()), map_area_error=float(np.abs(p - area[-T:]).mean()))
json.dump(out, open(a.results / "physics_check.json", "w"), indent=1); print(json.dumps(out, indent=1))
