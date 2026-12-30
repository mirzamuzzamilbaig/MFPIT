"""How much of the 2022 result depends on the climate inputs? Predict 2022 with channels 2-7 set to their monthly training mean."""
import argparse, json, sys
from pathlib import Path
import numpy as np, rasterio, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Years, TRAIN          # noqa: E402
from run import predict                # noqa: E402
from model import MFPITRev             # noqa: E402

a = argparse.ArgumentParser()
for k in ("data", "results", "flood"): a.add_argument("--" + k, type=Path, required=True)
a = a.parse_args(); torch.set_num_threads(2)
te = Years(a.data, [2022]); x = te.d[2022][0].clone(); mean = 0; tot = []
for y in TRAIN: q = Years(a.data, [y]).d[y][0][:, 2:8]; mean = mean + q / len(TRAIN); tot.append(float(q[:, 0].mean()))
with rasterio.open(a.flood) as d: ref = (d.read(1) + d.read(2) >= .5)
valid = (np.load(a.data / "2021.npz")["valid"] > 0) | ref
out = dict(rain_training_years_mean_z=tot, rain_2022_mean_z=float(x[:, 2].mean()), runs={})
swapped = x.clone(); swapped[:, 2:8] = mean
for f in sorted(a.results.glob("mfpit_skip_none*.pth")):
    net = MFPITRev("skip").to(memory_format=torch.channels_last); net.load_state_dict(torch.load(f, map_location="cpu")); t = float(np.load(f.with_suffix(".npz"))["threshold"]); r = []
    for z in (x, swapped):
        te.d[2022] = (z, *te.d[2022][1:]); h = predict(net, te, lambda n, q: n(q))[2022] > t; r.append(float((h & ref & valid).sum() / ((h | ref) & valid).sum()))
    out["runs"][f.stem] = dict(iou_2022=r[0], iou_2022_mean_climate=r[1]); print(f.stem, r, flush=True)
json.dump(out, open(a.results / "climate_swap.json", "w"), indent=1); print(out["rain_2022_mean_z"], max(tot))
