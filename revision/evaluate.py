"""Summarise revision/results: simple baselines, seeds, non-overlapping block bootstrap, independent 2022 flood test.

Years are the unit of independence: with two test years no p-value is reported. Intervals come from
resampling non-overlapping 64 x 64 blocks and describe spatial variability within the test years only.
"""
import argparse, json, pickle, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, rasterio
from sklearn.metrics import average_precision_score
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from data import TRAIN, VAL, TEST, SHAPE, Years   # noqa: E402
from run import best_threshold             # noqa: E402

BLOCK = np.add.outer(np.arange(SHAPE[0]) // 64 * 100, np.arange(SHAPE[1]) // 64)


def scores(p, t, y, v):
    h, y, v = p > t, y > 0, v > 0
    q, o = p[v], y[v]; k = np.minimum((q * 10).astype(int), 9); n = np.bincount(k, minlength=10)
    ece = np.abs(np.bincount(k, q, 10) - np.bincount(k, o, 10)).sum() / n.sum()
    return dict(brier=((q - o) ** 2).mean(), ece=ece, area=h[v].mean(), iou=(h & y & v).sum() / max(((h | y) & v).sum(), 1), precision=(h & y & v).sum() / max((h & v).sum(), 1),
                recall=(h & y & v).sum() / max((y & v).sum(), 1), pr_auc=average_precision_score(y[v], p[v]) if y[v].any() else np.nan)


def block_counts(p, t, y, v):
    h, y, v = p > t, y > 0, v > 0
    return np.array([[(h & y & v)[BLOCK == b].sum(), ((h | y) & v)[BLOCK == b].sum()] for b in np.unique(BLOCK)], float)


def boot(cs, n=1000, seed=0):
    c = np.concatenate(cs); r = np.random.default_rng(seed); s = c[r.integers(0, len(c), (n, len(c)))].sum(1)
    return np.percentile(s[:, 0] / np.maximum(s[:, 1], 1), [2.5, 97.5]).round(4).tolist()


def tree_baselines(data, L, st, seed, n=200000, mean_climate=False):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    clim = sum(d[0][:, 2:8] for d in Years(data, TRAIN).d.values()).numpy() / len(TRAIN) if mean_climate else None
    def feats(y, sel=None):
        x = np.load(data / f"{y}.npz")["x"]; x = np.nan_to_num((x - np.array(st["mean"])[None, :, None, None]) / np.array(st["std"])[None, :, None, None]).astype("float32")
        if mean_climate: x[:, 2:8] = clim
        x = x.reshape(156, -1).T; return x if sel is None else x[sel]
    r = np.random.default_rng(seed); X, Y = [], []
    for y in TRAIN:
        ok = np.flatnonzero(L[y][1].ravel() > 0); s = r.choice(ok, min(n // len(TRAIN), len(ok)), False); X.append(feats(y, s)); Y.append(L[y][0].ravel()[s] > 0)
    X, Y = np.concatenate(X), np.concatenate(Y); out = {}
    for name, m in (("random_forest", RandomForestClassifier(200, max_depth=20, min_samples_leaf=5, n_jobs=-1, random_state=seed)), ("gbdt", HistGradientBoostingClassifier(max_iter=300, random_state=seed))):
        m.fit(X, Y); out[name] = {y: m.predict_proba(feats(y))[:, 1].reshape(SHAPE) for y in (*VAL, *TEST, 2022) if (data / f"{y}.npz").exists()}
    return out


def main():
    a = argparse.ArgumentParser(); a.add_argument("--data", type=Path, default=HERE.parent / "data/revised"); a.add_argument("--results", type=Path, default=HERE / "results")
    a.add_argument("--flood", type=Path, help="reference_2022_1km.tif (TU Wien Sentinel-1 flood fraction, JRC 2021 water fraction)")
    a.add_argument("--mean_climate", action="store_true", help="fit the tree models with the monthly mean climate"); a = a.parse_args()
    st = json.load(open(a.data / "stats.json")); L = {}
    for y in (*TRAIN, *VAL, *TEST):
        z = np.load(a.data / f"{y}.npz"); L[y] = (z["y"], z["valid"])
    preds = defaultdict(list)                                    # configuration -> [(threshold, {year: map})]
    n = sum(L[y][1] for y in TRAIN); clim = np.where(n > 0, sum(L[y][0] * L[y][1] for y in TRAIN) / np.maximum(n, 1), 0)
    cache = a.results / "trees.cache"
    if not cache.exists(): pickle.dump([tree_baselines(a.data, L, st, i, mean_climate=a.mean_climate) for i in range(3)], open(cache, "wb"))
    trees = pickle.load(open(cache, "rb"))
    base = {"climatology": {y: clim for y in (*VAL, *TEST, 2022)}, "last_year": {y: L[y - 1][0] for y in (*VAL, *TEST, 2022)}}
    for k, m in [*base.items(), *[(k, m) for t in trees for k, m in t.items()]]:
        t = best_threshold(np.concatenate([m[y][L[y][1] > 0] for y in VAL]), np.concatenate([L[y][0][L[y][1] > 0] for y in VAL]) > 0)[0]; preds[k].append((t, m))
    for f in sorted(a.results.glob("*.npz")):
        z = np.load(f); preds[re.sub(r"_s\d+$", "", f.stem)].append((float(z["threshold"]), {int(k): z[k] for k in z.files if k != "threshold"}))
    flood = None
    if a.flood:
        with rasterio.open(a.flood) as d: fl, w21 = d.read(1), d.read(2)
        every = np.maximum(L[2021][1], (w21 >= .5)).astype(float); flood = {"water_2021": ((w21 >= .5).astype(float), (w21 >= .5).astype(float)), "water_or_flood_2022": ((fl + w21 >= .5).astype(float), every), "new_flood_only": ((fl >= .5).astype(float), ((w21 < .5) & (every > 0)).astype(float))}
    def change(p, t, y):                                        # does the map find the cells that differ from last year's label?
        v = (L[y][1] > 0) & (L[y - 1][1] > 0); h, now, was = (p > t)[v], L[y][0][v] > 0, L[y - 1][0][v] > 0
        d, r = h != was, now != was; tp = (d & r).sum()
        return dict(f1=2 * tp / max(d.sum() + r.sum(), 1), precision=tp / max(d.sum(), 1), recall=tp / max(r.sum(), 1), changed_cells=int(r.sum()))
    table = {}
    for k, runs in preds.items():
        row = {"seeds": len(runs)}
        ms = lambda s: {q: [float(np.mean([i[q] for i in s])), float(np.std([i[q] for i in s], ddof=1)) if len(s) > 1 else None, [float(i[q]) for i in s]] for q in s[0]}
        for y in TEST:
            s = [scores(m[y], t, *L[y]) for t, m in runs]; row[str(y)] = ms(s)
        row["iou_block_ci_first_run"] = boot([block_counts(runs[0][1][y], runs[0][0], *L[y]) for y in TEST])
        row["thresholds"] = [t for t, _ in runs]
        row["change"] = {str(y): ms([change(m[y], t, y) for t, m in runs]) for y in TEST}
        if flood and all(2022 in m for _, m in runs):
            row["independent_2022"] = {}
            for name, (r, v) in flood.items():
                s = [scores(m[2022], t, r, v) for t, m in runs]; row["independent_2022"][name] = ms(s)
        table[k] = row
    json.dump(table, open(a.results / "summary.json", "w"), indent=1)
    for k, r in table.items(): print(f"{k:45s} n={r['seeds']}", *(f"{y} IoU {r[str(y)]['iou'][0]:.4f}" for y in TEST), r["iou_block_ci_first_run"], "change F1", *(round(v["f1"][0], 3) for v in r["change"].values()), {q: round(v["iou"][0], 4) for q, v in r.get("independent_2022", {}).items()})


if __name__ == "__main__":
    main()
