"""Train one configuration with one seed and save full-map probabilities.

Uses a graphics card when PyTorch finds one. Every neural model gets the same optimiser, batch size, learning-rate schedule, number of epochs and loss, unless the option is the thing being tested.
  python revision/run.py --model mfpit --fusion concat --physics aux --seed 0
"""
import argparse, json, math, random, sys, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score
HERE = Path(__file__).resolve().parent
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HALF = DEV.type == "cpu" or torch.cuda.is_bf16_supported(including_emulation=False)
sys.path[:0] = [str(HERE), str(HERE.parent / "models")]
from data import Years, TILES, SHAPE, PATCH, TRAIN, VAL, TEST  # noqa: E402
from model import MFPITRev, loss_fn                             # noqa: E402


def forward(net, wrap, x):
    """Half precision for the network, full precision for the loss."""
    with torch.autocast(DEV.type, torch.bfloat16, enabled=HALF): o = wrap(net, x)
    return [i if i is None else i.float() for i in o]


def best_threshold(p, y):
    ts = np.arange(0.01, 1, 0.01)
    iou = [((p > t) & y).sum() / max(((p > t) | y).sum(), 1) for t in ts]
    return float(ts[int(np.argmax(iou))]), float(max(iou))


def predict(net, ds, wrap):
    """Average overlapping tiles into one map per year, so every pixel is scored once."""
    net.eval(); out = {y: np.zeros(SHAPE) for y in ds.years}; cnt = {y: np.zeros(SHAPE) for y in ds.years}; i = 0
    with torch.no_grad():
        for x, *_ in DataLoader(ds, 16):
            for q in torch.sigmoid(forward(net, wrap, x.to(DEV))[0]).cpu().numpy()[:, 0]:
                y, t = ds.idx[i]; r, c = TILES[t]; s = (slice(r, r + PATCH), slice(c, c + PATCH)); i += 1
                out[y][s] += q; cnt[y][s] += 1
    return {y: (out[y] / cnt[y]).astype("float32") for y in out}


def pooled(maps, ds):
    p = np.concatenate([maps[y][ds.d[y][3].numpy() > 0] for y in ds.years]); t = np.concatenate([ds.d[y][2].numpy()[ds.d[y][3].numpy() > 0] for y in ds.years]) > 0
    return p, t


def main():
    a = argparse.ArgumentParser(); A = a.add_argument
    A("--data", type=Path, default=HERE.parent / "data/revised"); A("--out", type=Path, default=HERE / "results")
    A("--model", choices=("mfpit", "unet", "cnnlstm"), default="mfpit"); A("--fusion", choices=("skip", "concat", "mfca"), default="skip")
    A("--physics", choices=("none", "aux", "coupled"), default="aux"); A("--lam_p", type=float, default=0.1); A("--lam_t", type=float, default=0.1)
    A("--batch", type=int, default=8); A("--epochs", type=int, default=20); A("--lr", type=float, default=5e-4); A("--seed", type=int, default=0)
    A("--climdrop", type=float, default=0.0, help="chance that a training sample gets the monthly mean climate; 1 = always, also in use")
    A("--minutes", type=float, default=1e9, help="stop after the last epoch that fits; the next call continues"); A("--threads", type=int, default=0); a = a.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.model != "mfpit": a.physics, a.lam_t = "none", 0.0
    name = f"{a.model}_{a.fusion if a.model == 'mfpit' else '-'}_{a.physics}_lp{a.lam_p if a.physics != 'none' else 0}_lt{a.lam_t}_b{a.batch}{f'_cd{a.climdrop:g}' if a.climdrop else ''}_s{a.seed}"
    tr, va = Years(a.data, TRAIN), Years(a.data, VAL)
    clim = sum(d[0][:, 2:8] for d in tr.d.values()) / len(tr.d) if a.climdrop else None     # monthly mean of each cell over the training years
    if a.climdrop == 1:
        for d in va.d.values(): d[0][:, 2:8] = clim
    if a.model == "mfpit": net, wrap = MFPITRev(a.fusion), lambda n, x: n(x)
    else:
        from baselines.unet_baseline import UNet; from baselines.cnn_lstm_baseline import CNNLSTM
        net, wrap = (UNet() if a.model == "unet" else CNNLSTM()), lambda n, x: (n(x), None, None)
    water = sum(float(v[2].sum()) for v in tr.d.values()) / sum(float(v[3].sum()) for v in tr.d.values())
    pw = torch.tensor(min((1 - water) / water, 50.0))
    frac = np.array([[float((d[2] * d[3])[r:r + PATCH, c:c + PATCH].sum() / d[3][r:r + PATCH, c:c + PATCH].sum().clamp(min=1)) for r, c in TILES] for d in tr.d.values()])
    am, sd = torch.tensor(frac.mean(0)).float(), torch.tensor(np.maximum(frac.std(0), 0.01)).float()     # per-tile training climatology
    net.to(DEV, memory_format=torch.channels_last); pw, am, sd = pw.to(DEV), am.to(DEV), sd.to(DEV)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-2)
    dl = DataLoader(tr, a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed))
    best, hist, t0, keep, start = -1, [], time.time(), None, 0
    total = a.epochs * len(dl); warm = len(dl)                  # one epoch of linear warm-up, then cosine decay to 1 % of the peak rate
    rate = lambda i: a.lr * ((i + 1) / warm if i < warm else 0.01 + 0.99 * (1 + math.cos(math.pi * (i - warm) / (total - warm))) / 2)
    a.out.mkdir(parents=True, exist_ok=True); ck = a.out / f"{name}.resume"
    if (a.out / f"{name}.json").exists(): return print(name, "already finished")
    if ck.exists():                                             # continue a run that was interrupted
        s = torch.load(ck, weights_only=False, map_location="cpu"); net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); dl.generator.set_state(s["gen"]); torch.set_rng_state(s["rng"])
        best, hist, keep, start = s["best"], s["hist"], s["keep"], len(s["hist"])
    t_run = time.time()
    for ep in range(start, a.epochs):
        done = ep - start
        if done and (time.time() - t_run) * (done + 1) / done > a.minutes * 60: return print(name, "paused after epoch", ep - 1)
        net.train(); tot = 0
        for k, q in enumerate(dl):
            for g in opt.param_groups: g["lr"] = rate(ep * len(dl) + k)
            x, y, v, b, t = (i.to(DEV) for i in q)
            rain = x[:, :, 2].mean((-1, -2))
            for i in (torch.rand(len(x)) < a.climdrop).nonzero()[:, 0].tolist() if a.climdrop else ():
                r, c = TILES[int(t[i])]; x[i, :, 2:8] = clim[..., r:r + PATCH, c:c + PATCH]
            o = forward(net, wrap, x)
            l = loss_fn(o[0], y, v, o[1], o[2], b, rain, am[t], sd[t], a.physics, a.lam_p, a.lam_t, pw)
            opt.zero_grad(); l.backward(); opt.step(); tot += l.item()
        thr, iou = best_threshold(*pooled(predict(net, va, wrap), va)); hist.append((tot / len(dl), iou, thr))
        print(name, ep, hist[-1], f"{time.time() - t0:.0f}s", flush=True)
        if iou > best: best, keep = iou, (ep, thr, {k: w.detach().cpu().clone() for k, w in net.state_dict().items()})
        tmp = ck.with_suffix(".tmp"); torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), gen=dl.generator.get_state(), rng=torch.get_rng_state(), best=best, hist=hist, keep=keep), tmp); tmp.replace(ck)
    net.load_state_dict(keep[2])
    te = Years(a.data, [y for y in (*TEST, 2022, 2023) if (a.data / f"{y}.npz").exists()])
    if a.climdrop == 1:
        for d in te.d.values(): d[0][:, 2:8] = clim
    maps = predict(net, te, wrap)
    te.years = [y for y in TEST if y in maps]; p, y = pooled(maps, te); h = p > keep[1]
    m = dict(name=name, args={k: str(v) for k, v in vars(a).items()}, parameters=sum(q.numel() for q in net.parameters() if q.requires_grad),
             best_epoch=keep[0], epochs_run=len(hist), threshold=keep[1], val_iou=best, test_iou=float((h & y).sum() / (h | y).sum()),
             test_pr_auc=float(average_precision_score(y, p)), test_brier=float(((p - y) ** 2).mean()), history=hist)
    np.savez_compressed(a.out / f"{name}.npz", threshold=keep[1], **{str(k): q for k, q in maps.items()})
    torch.save(keep[2], a.out / f"{name}.pth"); json.dump(m, open(a.out / f"{name}.json", "w"), indent=1); ck.unlink(missing_ok=True); print(name, m["test_iou"], m["test_pr_auc"])


if __name__ == "__main__":
    main()
