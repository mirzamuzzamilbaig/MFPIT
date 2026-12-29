"""Figures for the paper from revision/results: scores with every run shown, 2022 maps, and the water-balance check."""
import argparse, json
from pathlib import Path
import numpy as np, rasterio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

INK, MUTE, BLUE, GREY = "#0b0b0b", "#52514e", "#2a78d6", "#8a8984"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
A = "mfpit_skip_"
NAMES = [("last_year", "Last year's map"), ("climatology", "Climatology"), ("random_forest", "Random forest"), ("gbdt", "Gradient boosting"), ("unet_-_none_lp0_lt0.0_b8", "U-Net"), ("cnnlstm_-_none_lp0_lt0.0_b8", "CNN-LSTM"),
         ("mfpit_concat_none_lp0_lt0.1_b8", "MFPIT without skips,\nno physics"), (A + "none_lp0_lt0.1_b8", "MFPIT, no physics"), (A + "aux_lp0.1_lt0.1_b8", "MFPIT, auxiliary"), (A + "coupled_lp0.1_lt0.1_b8", "MFPIT, coupled")]


def scores(S, out):
    rows = [(k, n) for k, n in NAMES if k in S]
    P = [("IoU, 2020", lambda r: r["2020"]["iou"][2]), ("IoU, 2021", lambda r: r["2021"]["iou"][2]), ("Change F1, mean of 2020 and 2021", lambda r: np.mean([r["change"][y]["f1"][2] for y in ("2020", "2021")], 0)),
         ("IoU 2022, all water", lambda r: r["independent_2022"]["water_or_flood_2022"]["iou"][2]), ("IoU 2022, new flood only", lambda r: r["independent_2022"]["new_flood_only"]["iou"][2])]
    f, ax = plt.subplots(1, 5, figsize=(7.2, .27 * len(rows) + .75), sharey=True)
    for x, (t, g) in zip(ax, P):
        for i, (k, _) in enumerate(rows):
            v = np.atleast_1d(g(S[k])); c = BLUE if i > 3 else GREY
            x.plot([0, v.mean()], [i, i], color=c, lw=1, alpha=.35, zorder=1); x.scatter(v, [i] * len(v), s=13, color=c, edgecolor="white", lw=.4, zorder=3)
            x.text(1.02, i, f"{v.mean():.2f}", va="center", ha="left", fontsize=6.5, color=INK, transform=x.get_yaxis_transform())
        x.set_xlim(0, 1); x.set_xticks([0, .5, 1], ["0", "0.5", "1"]); x.set_title(t.replace(", mean", ",\nmean").replace("2022, ", "2022,\n"), fontsize=7, color=INK); x.grid(axis="x", color="#e1e0d9", lw=.6); x.set_axisbelow(True); x.tick_params(length=0)
    ax[0].set_yticks(range(len(rows)), [n for _, n in rows]); ax[0].invert_yaxis(); f.tight_layout(w_pad=1.3); f.savefig(out / "scores.pdf", bbox_inches="tight"); f.savefig(out / "scores.png", dpi=220, bbox_inches="tight"); plt.close(f)


def maps(S, a, out):
    import pickle
    trees = pickle.load(open(a.results / "trees.cache", "rb")); z = np.load(a.data / "2021.npz")
    with rasterio.open(a.flood) as d: fl, w21, b = d.read(1), d.read(2), d.bounds
    ref = fl + w21 >= .5; valid = (z["valid"] > 0) | (w21 >= .5)
    P = [("Last year's map (2021)", z["y"] > 0), ("Random forest (run 1)", trees[0]["random_forest"][2022] > S["random_forest"]["thresholds"][0])]
    for k, n in (NAMES[4], NAMES[7]):
        g = sorted(a.results.glob(k + "_s0.npz"))
        if g: q = np.load(g[0]); P.append((n + " (run 1)", q["2022"] > q["threshold"]))
    f, ax = plt.subplots(1, len(P), figsize=(7.2, 4.1), sharey=True); C = ["#efeee9", "#2a78d6", "#e34948", "#eda100", "#b9c4cc"]
    for x, (n, p) in zip(np.atleast_1d(ax), P):
        m = np.where(~valid, 4, np.where(ref & p, 1, np.where(ref, 2, np.where(p, 3, 0)))); x.imshow(m, extent=(b.left, b.right, b.bottom, b.top), cmap=ListedColormap(C), vmin=0, vmax=4, interpolation="nearest", aspect=1 / np.cos(np.radians(25.75)))
        x.set_title(n, fontsize=7.5, color=INK); x.set_xticks([67, 68, 69], ["67°E", "68°E", "69°E"]); x.tick_params(length=2)
        x.annotate("N", (.92, .97), (.92, .88), xycoords="axes fraction", ha="center", va="top", fontsize=7, arrowprops=dict(arrowstyle="-|>", color=INK, lw=.9))
        k = 50 / (111.32 * np.cos(np.radians(23.7))); x.plot([68.85, 68.85 + k], [23.65, 23.65], color=INK, lw=2); x.text(68.85 + k / 2, 23.72, "50 km", ha="center", fontsize=6.5)
    np.atleast_1d(ax)[0].set_yticks([24, 25, 26, 27, 28], [f"{i}°N" for i in (24, 25, 26, 27, 28)])
    f.legend(handles=[Patch(color=C[1], label="Water found"), Patch(color=C[2], label="Water missed"), Patch(color=C[3], label="False water"), Patch(color=C[0], label="Not water"), Patch(color=C[4], label="Open sea, excluded")], loc="lower center", ncol=5, frameon=False, fontsize=7)
    f.subplots_adjust(left=.06, right=.995, top=.95, bottom=.11, wspace=.06); f.savefig(out / "maps_2022.pdf", dpi=300); f.savefig(out / "maps_2022.png", dpi=200); plt.close(f)


def balance(a, out):
    z = np.load(open(a.results / "tile_area_balance.cache", "rb")); y, ar, b = z["years"], z["area"] * 100, z["balance"]
    ok = z["area"][:17].std(0) > .01; r = [np.corrcoef(ar[:, t], b[:, t])[0, 1] for t in np.flatnonzero(ok)]
    f, ax = plt.subplots(1, 2, figsize=(3.5, 1.95)); ax[0].scatter(b.mean(1), ar.mean(1), s=13, color=BLUE, edgecolor="white", lw=.4)
    for k in (2010,): i = list(y).index(k); ax[0].annotate(str(k), (b.mean(1)[i], ar.mean(1)[i]), xytext=(3, 3), textcoords="offset points", fontsize=6.5, color=MUTE)
    ax[0].margins(.16); ax[0].set_xlabel(r"Mean balance $\tilde{b}$"); ax[0].set_ylabel("Water area (%)"); ax[0].set_title(f"(a) Region, r = {np.corrcoef(b.mean(1), ar.mean(1))[0, 1]:.2f}", fontsize=7.5, color=INK)
    ax[1].hist(r, np.arange(-.4, 1.01, .1), color=BLUE, edgecolor="white", lw=1); ax[1].axvline(np.median(r), color=INK, lw=1); ax[1].text(np.median(r) - .04, ax[1].get_ylim()[1] * .98, f"median {np.median(r):.2f}", fontsize=6.5, color=INK, va="top", ha="right")
    ax[1].set_xlabel("Correlation per tile"); ax[1].set_ylabel("Tiles"); ax[1].set_title("(b) Single tiles", fontsize=7.5, color=INK)
    f.tight_layout(); f.savefig(out / "balance_check.pdf", bbox_inches="tight"); f.savefig(out / "balance_check.png", dpi=220, bbox_inches="tight"); plt.close(f)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ("data", "results", "flood", "out"): a.add_argument("--" + k, type=Path, required=True)
    a = a.parse_args(); S = json.load(open(a.results / "summary.json")); a.out.mkdir(parents=True, exist_ok=True); scores(S, a.out); maps(S, a, a.out); balance(a, a.out)
