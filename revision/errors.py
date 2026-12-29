"""Where do the maps go wrong? Error rate on the test years by 30 m water share of the cell and by change since last year."""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import TEST   # noqa: E402

E = [0, .01, .25, .5, .75, .99, 1.001]


def main():
    a = argparse.ArgumentParser(); a.add_argument("--data", type=Path, required=True); a.add_argument("--labels", type=Path, required=True); a.add_argument("--results", type=Path, required=True); a = a.parse_args()
    lab = np.load(a.labels); S = json.load(open(a.results / "summary.json")); L = {y: np.load(a.data / f"{y}.npz") for y in (TEST[0] - 1, *TEST)}
    M = {"last_year": [(.5, {y: L[y - 1]["y"] for y in TEST})]}
    for i, t in enumerate(pickle.load(open(a.results / "trees.cache", "rb"))):
        for k, m in t.items(): M.setdefault(k, []).append((S[k]["thresholds"][i], m))
    for f in sorted(a.results.glob("*.npz")):
        z = np.load(f); M.setdefault(f.stem.rsplit("_s", 1)[0], []).append((float(z["threshold"]), {y: z[str(y)] for y in TEST}))
    out = {}
    for k, runs in M.items():
        bad, n, total = np.zeros(6), np.zeros(6), 0; ch = np.zeros((2, 2))
        for t, m in runs:
            for y in TEST:
                v = (L[y]["valid"] > 0) & (L[y - 1]["valid"] > 0); w = lab[f"water_{y}"] / np.maximum(1 - lab[f"gap_{y}"], 1e-6)
                b = np.digitize(w[v], E) - 1; e = ((m[y] > t) != (L[y]["y"] > 0))[v]; bad += np.bincount(b, e, 6)[:6]; n += np.bincount(b, minlength=6)[:6]
                c = (L[y]["y"] != L[y - 1]["y"])[v].astype(int); ch[0] += np.bincount(c, e, 2); ch[1] += np.bincount(c, minlength=2)
        out[k] = dict(error_rate=(bad / n).round(4).tolist(), share_of_cells=(n / n.sum()).round(4).tolist(), share_of_errors=(bad / bad.sum()).round(4).tolist(), error_unchanged_changed=(ch[0] / ch[1]).round(4).tolist(), overall=round(bad.sum() / n.sum(), 4))
        print(k, out[k])
    json.dump(out, open(a.results / "errors.json", "w"), indent=1)


if __name__ == "__main__":
    main()
