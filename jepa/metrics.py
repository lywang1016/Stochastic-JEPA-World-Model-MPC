"""Scores on the single realized future. No hidden-state oracle, no test during training."""

import numpy as np
import torch
from torch.nn import functional as F

from jepa import losses as obj


def per_root(logit, y):
    mask = y["dynamic"]
    p = logit.dynamic.float().sigmoid()
    n = mask.sum(-1)

    def ce(x, t):
        return -x.float().log_softmax(-1).gather(-1, t[..., None]).squeeze(-1)

    def cond(x, t):
        return (ce(x, t) * mask).sum(2) / n

    def acc(x, t):
        return ((x.argmax(-1) == t) * mask).sum(2) / n

    base = mask[:, :1]
    # A second, information-poor baseline uses only the visible H0 tile count and walls.
    # Its expected occupied area is correct even when the forecast has no spatial skill.
    free = 1.0 - y["static"][:, None]
    uniform = free * base.sum(-1, keepdim=True) / free.sum(-1, keepdim=True)
    count = y["count"][:, None].expand_as(n)
    return {
        "occ_bce": F.binary_cross_entropy_with_logits(
            logit.dynamic.float(), mask, reduction="none"
        ).sum(2),
        "brier": (p - mask).square().sum(2),
        "uniform_brier": (uniform - mask).square().sum(2),
        "persistence_brier": (base - mask).square().sum(2),
        "mass_mae": (p.sum(2) - n).abs(),
        "wall_mass": (p * y["static"][:, None]).sum(2),
        "heading_ce": cond(logit.heading, y["heading"]),
        "motion_ce": cond(logit.motion, y["motion"]),
        "heading_acc": acc(logit.heading, y["heading"]),
        "motion_acc": acc(logit.motion, y["motion"]),
        "robot_acc": (logit.robot.argmax(2) == y["robot"]).float(),
        "static_exact": ((logit.static >= 0) == y["static"][:, None].bool()).all(2).float(),
        "count_ce": ce(logit.count, count),
        "count_acc": (logit.count.argmax(2) == count).float(),
    }


@torch.inference_mode()
def evaluate(model, d, device, batch=32, bf16=False, detail=False, horizon=10):
    was_training = model.training
    model.eval()
    chunks = {}
    bins = np.zeros((horizon, 20, 3), np.float64)
    try:
        for l in range(0, len(d["map_id"]), batch):
            ids = np.arange(l, min(l + batch, len(d["map_id"])))
            x, a, y, _ = obj.batch(d, ids, device, horizon, training=False)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                pred = model(x, a)
                logits = obj.combine(model.decoder(pred.initial), pred.logits)
            metrics = per_root(logits, y)
            for key, value in metrics.items():
                chunks.setdefault(key, []).append(value.cpu().numpy())
            if detail:
                p = logits.dynamic[:, 1:].float().sigmoid().cpu().numpy()
                truth = y["dynamic"][:, 1:].cpu().numpy()
                for j in range(horizon):
                    b = np.minimum((20 * p[:, j]).astype(int), 19).ravel()
                    for k, w in enumerate([None, p[:, j].ravel(), truth[:, j].ravel()]):
                        bins[j, :, k] += np.bincount(b, weights=w, minlength=20)
            del pred, logits
    finally:
        model.train(was_training)
    allm = {k: np.concatenate(v).astype(float) for k, v in chunks.items()}
    if not all(np.isfinite(v).all() for v in allm.values()):
        raise FloatingPointError("Non-finite validation values")
    summary = {k: float(v[:, 1:].mean()) for k, v in allm.items()}
    summary.update(
        h1_brier=float(allm["brier"][:, 1].mean()), h10_brier=float(allm["brier"][:, 10].mean())
    )
    return summary, allm, bins
