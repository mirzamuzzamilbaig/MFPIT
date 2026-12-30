"""MFPIT with every component switchable, so each claimed contribution can be tested on its own.

fusion  'concat' : what models/MFPIT_Model.py does (and what produced the published numbers)
        'skip'   : concat, plus skip connections from the encoder to the decoder (shown in the submitted figure, absent from the published code)
        'mfca'   : the cross-attention described in the paper but absent from the published code
physics 'none'   : no water-balance term
        'aux'    : published term. A side head predicts P-ET-R from P, ET, soil and R. It never sees the water map.
        'coupled': the term the derivation describes. The predicted water-area anomaly of the tile is
                   compared with the standardised water balance.
"""
import sys
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
from MFPIT_Model import SpatialEncoder, TemporalTransformer, PhysicsBranch, FusionDecoder  # noqa: E402

CLIMATE = [2, 3, 6, 7]      # P, ET, soil moisture, runoff


class CrossAttention(nn.Module):
    """Fine 8x8 feature cells (queries) attend to 12 months x 4x4 coarse climate cells (keys, values)."""
    def __init__(self, d=256, heads=8):
        super().__init__()
        self.embed = nn.Linear(4, d); self.month = nn.Parameter(torch.zeros(1, 12, 1, d)); self.cell = nn.Parameter(torch.zeros(1, 1, 16, d))
        self.att = nn.MultiheadAttention(d, heads, batch_first=True); self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, fine, clim):
        B, T = clim.shape[:2]
        k = F.adaptive_avg_pool2d(clim.flatten(0, 1), 4).view(B, T, 4, 16).transpose(2, 3)
        k = self.nk((self.embed(k) + self.month + self.cell).flatten(1, 2)); q = fine.flatten(2).transpose(1, 2)
        return self.att(self.nq(q), k, k, need_weights=False)[0].transpose(1, 2).view_as(fine)


class SkipDecoder(FusionDecoder):
    """FusionDecoder that also receives the encoder features at full and half tile resolution (mean and maximum over the 12 months)."""
    def __init__(self):
        super().__init__()
        self.join2 = nn.Sequential(nn.Conv2d(64 + 256, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.join1 = nn.Sequential(nn.Conv2d(32 + 128, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True))

    def forward(self, x, s1, s2):
        x = self.conv1(self.up1(self.fusion_proj(x)))
        x = self.conv2(self.join2(torch.cat([self.up2(x), s2], 1)))
        x = self.conv3(self.join1(torch.cat([self.up3(x), s1], 1)))
        return self.head(self.mc_dropout(x))


class MFPITRev(nn.Module):
    def __init__(self, fusion="concat"):
        super().__init__()
        self.spatial, self.temporal, self.physics, self.decoder = SpatialEncoder(13), TemporalTransformer(), PhysicsBranch(), SkipDecoder() if fusion == "skip" else FusionDecoder()
        self.skip = fusion == "skip"
        self.cross = CrossAttention() if fusion == "mfca" else None

    def forward(self, x):
        B, T, C, H, W = x.shape
        z, skips = x.flatten(0, 1), []
        if self.skip:                                           # same encoder; keep the first two stages before pooling
            for i, enc in enumerate((self.spatial.enc1, self.spatial.enc2, self.spatial.enc3)):
                z = enc[:3](z)
                if i < 2:                                       # channels-last layout: about three times faster on a CPU
                    _, C1, h1, w1 = z.shape; m = z.permute(0, 2, 3, 1).reshape(B, T, h1, w1, C1)
                    skips.append(torch.cat([m.mean(1), m.max(1)[0]], -1).permute(0, 3, 1, 2))
                z = enc[3:](z)
            e = z
        else: e = self.spatial(z)[0]
        e = e.view(B, T, *e.shape[1:])
        h = self.temporal(e.mean((-1, -2))); s = e.mean(1)
        emb, storage = self.physics(x[:, :, CLIMATE].mean(1))
        clim = emb if self.cross is None else self.cross(s, x[:, :, CLIMATE])
        return self.decoder(torch.cat([s, h.mean(1)[..., None, None].expand_as(s), clim], 1), *skips), storage[:, 0], h


def loss_fn(logits, y, valid, storage, hidden, balance, rain, area_mean, area_sd, physics, lam_p, lam_t, pos_weight):
    p = torch.sigmoid(logits) * valid; n = valid.sum().clamp(min=1)
    bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight) * valid).sum() / n
    dice = 1 - ((2 * (p * y * valid).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + (y * valid).sum((1, 2, 3)) + 1)).mean()
    total = 0.5 * bce + 0.5 * dice
    if physics == "aux":
        total = total + lam_p * (storage - balance).abs().mean()
    elif physics == "coupled":
        area = p.sum((1, 2, 3)) / valid.sum((1, 2, 3)).clamp(min=1)
        total = total + lam_p * ((area - area_mean) / area_sd - balance).abs().mean()
    if lam_t and hidden is not None:
        step = (hidden[:, 1:] - hidden[:, :-1]).norm(dim=-1) / hidden.shape[-1] ** 0.5
        total = total + lam_t * (torch.exp(-0.5 * rain[:, 1:].clamp(min=0)) * step).mean()
    return total
