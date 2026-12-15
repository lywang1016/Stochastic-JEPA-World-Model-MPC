"""Per-cell proper occupancy score. K1 targets stay exclusively on the loss side."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from jepa import data as ds
from jepa.model import PhysicalLogits, T


@dataclass(frozen=True)
class Weights:
    dynamic: float = 1.0
    robot: float = 0.5
    static: float = 1.0
    motion: float = 0.5
    heading: float = 0.5
    count: float = 0.25
    current: float = 0.25
    alignment: float = 1.0
    variance: float = 1.0
    covariance: float = 0.04
    separation: float = 1.0


def batch(d, idx, device, horizon=10, training=True):
    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    x, a = ds.inputs(d, idx, T, horizon)
    labels = {k: tensor(v) for k, v in ds.labels(d, idx, horizon).items()}
    future = tensor(ds.frames(d, idx, ds.T0 + 1, ds.T0 + 1 + horizon)) if training else None
    return tensor(x), tensor(a), labels, future


@torch.no_grad()
def targets(model, past, future, chunk):
    # For H1 use the four most recent input frames and one actual future frame.
    buf = torch.cat((past[:, 1:], future), dim=1)
    windows = buf.unfold(1, T, 1).movedim(-1, 2).contiguous()
    y = torch.cat([model.target_encoder(part) for part in windows.flatten(0, 1).split(chunk)])
    return y.reshape(len(past), future.shape[1], *model.config.latent_shape)


def combine(current, future):
    return PhysicalLogits(*(torch.cat((u[:, None], v), 1) for u, v in zip(current, future)))


def physical(logits, y):
    """All six terms are [B,1+H]. 2.25 is the unconditional design mean occupied area.
    A constant scales the whole score. No positive-class reweighting of occupancy.
    """
    n = logits.robot.shape[1]

    def ce(l, v):
        return -l.float().log_softmax(-1).gather(-1, v[..., None]).squeeze(-1)

    def binary(l, v):
        return F.binary_cross_entropy_with_logits(l.float(), v, reduction="none")

    wall = y["static"][:, None].expand(-1, n, -1)
    bce = binary(logits.static, wall)
    static = 0.5 * (
        (bce * wall).sum(2) / wall.sum(2).clamp_min(1)
        + (bce * (1 - wall)).sum(2) / (1 - wall).sum(2).clamp_min(1)
    )
    mask = y["dynamic"]
    return {
        "dynamic": binary(logits.dynamic, mask).sum(2) / 2.25,
        "motion": (ce(logits.motion, y["motion"]) * mask).sum(2) / 2.25,
        "heading": (ce(logits.heading, y["heading"]) * mask).sum(2) / 2.25,
        "count": ce(logits.count, y["count"][:, None].expand(-1, n)),
        "robot": ce(logits.robot, y["robot"]),
        "static": static,
    }


def one_group(x, past):
    if len(x) < 2:
        raise ValueError("Need >=2 independent roots")
    rows = (x - x.mean(0, keepdim=True)).flatten(0, 2)
    cov = rows.T @ rows / ((len(x) - 1) * T * 64)
    std = (cov.diagonal().clamp_min(0) + 1e-4).sqrt()
    covariance = (cov - torch.diag_embed(cov.diagonal())).square().sum() / x.shape[-1]
    pixels = past.reshape(len(x), T, 8, 4, 8, 4).transpose(3, 4).reshape(len(x), T, 64, 16)
    changed = (pixels != pixels.roll(1, 0)).any(-1)
    distances = (x - x.roll(1, 0)).square().mean(-1)
    sep = (F.relu(0.5 - distances) * changed).sum() / changed.sum().clamp_min(1)
    return torch.stack((F.relu(0.4 - std).mean(), torch.log1p(covariance), sep, std.mean()))


def joint(model, pack, chunk=32, w=Weights()):
    x, a, y, f = pack
    if f is None or f.ndim != 5 or f.shape[:2] != a.shape:
        raise ValueError("Expected K1 real frames")
    target = targets(model, x, f, chunk)
    out = model(x, a)
    terms = physical(combine(model.decoder(out.initial), out.logits), y)
    score = sum(getattr(w, k) * v for k, v in terms.items())
    align = (model.projector(out.states).float() - target.float()).square().mean()
    with torch.autocast(device_type=x.device.type, enabled=False):
        reg = torch.stack(
            [one_group(z.float(), past) for z, past in zip(out.initial.split(8), x.split(8))]
        ).mean(0)
    loss = (
        score[:, 1:].mean()
        + w.current * score[:, 0].mean()
        + w.alignment * align
        + w.variance * reg[0]
        + w.covariance * reg[1]
        + w.separation * reg[2]
    )
    stats = {k: v[:, 1:].mean().detach() for k, v in terms.items()}
    stats.update(loss=loss.detach(), alignment=align.detach(), std=reg[3].detach())
    return loss, stats
