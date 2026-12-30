"""Choose a climate treatment on 2018-2019 only; see CLIMATE_TEST_PLAN.md. 2022 is never loaded here."""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Years, TRAIN, VAL                       # noqa: E402
from run import predict, pooled, best_threshold          # noqa: E402
from model import MFPITRev                               # noqa: E402

C = slice(2, 8)


def training_climate(folder):
    q = torch.stack([d[0][:, C] for d in Years(folder, TRAIN).d.values()])
    return q.mean(0), q.amin(0), q.amax(0)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--data", type=Path, required=True); a.add_argument("--results", type=Path, required=True); a = a.parse_args(); torch.set_num_threads(4)
    mean, lo, hi = training_climate(a.data); st = json.load(open(a.data / "stats.json")); mu, sd = (np.array(st[k])[2:8] for k in ("mean", "std"))
    floor = torch.tensor([-m / s if i in (0, 1, 4, 5) else -1e9 for i, (m, s) in enumerate(zip(mu, sd))]).float()[None, :, None, None]   # zero in physical units
    va = Years(a.data, VAL); real = {y: d[0].clone() for y, d in va.d.items()}; out = {}
    for tag, base, fix in (("base", "", None), ("clip", "", "clip"), ("drop", "_cd0.5", None), ("drop_clip", "_cd0.5", "clip"), ("mean", "_cd1", "mean")):
        runs = []
        for f in [a.results / f"mfpit_skip_none_lp0_lt0.1_b8{base}_s{s}.pth" for s in range(3)]:
            if not f.exists(): continue
            net = MFPITRev("skip").to(memory_format=torch.channels_last); net.load_state_dict(torch.load(f, map_location="cpu")); r, thr = [], None
            for k in (1, 3, -3):
                for y, d in va.d.items():
                    q = real[y][:, C]
                    if k != 1: q = torch.maximum(mean + k * (q - mean), torch.minimum(floor, q))
                    d[0][:, C] = mean if fix == "mean" else q.clamp(lo, hi) if fix == "clip" else q
                p, t = pooled(predict(net, va, lambda n, x: n(x)), va)
                if thr is None: thr, _ = best_threshold(p, t)
                h = p > thr; r.append(float((h & t).sum() / (h | t).sum()))
            runs.append(dict(run=f.stem, threshold=thr, real=r[0], x3=r[1], x_minus3=r[2], score=r[0] / 2 + r[1] / 4 + r[2] / 4))
        if runs: out[tag] = dict(score=float(np.mean([q["score"] for q in runs])), runs=runs); print(tag, len(runs), {k: round(float(np.mean([q[k] for q in runs])), 4) for k in ("real", "x3", "x_minus3", "score")}, flush=True)
    json.dump(out, open(a.results / "climate_select.json", "w"), indent=1)
