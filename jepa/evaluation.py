"""Forecast calibration and paired differences from the two occupancy baselines."""

import numpy as np

from . import data as ds
from .metrics import evaluate


def paired_brier(v, mid):
    _, codes = np.unique(mid, return_inverse=True)
    totals = np.bincount(codes, weights=v)
    sizes = np.bincount(codes)
    select = np.random.default_rng(6144).integers(len(totals), size=(2000, len(totals)))
    sample = totals[select].sum(1) / sizes[select].sum(1)
    return {
        "estimate": float(v.mean()),
        "low": float(np.quantile(sample, 0.025)),
        "high": float(np.quantile(sample, 0.975)),
    }


def groups(data):
    p = data["cells"][:, ds.T0]
    h = data["cells"][:, ds.T0 - 4 : ds.T0 + 1]
    two = p[:, 1, 0] != 64
    rigid = (p[:, :, 1] != 64).any(1)
    same = (h == h[:, -1:]).all((1, 2, 3))
    return {
        "all": np.ones(len(p), bool),
        "one_single": ~two & ~rigid,
        "one_domino": ~two & rigid,
        "two_singles": two & ~rigid,
        "two_with_domino": two & rigid,
        "unchanged_material_history": same,
        "history_peer_contact": data["peer_hit"][:, 3:7].any(1),
        "history_wall_contact": data["wall_hit"][:, 3:7].any((1, 2)),
    }


def tables(data, metrics, bins):
    rows = []
    for group, mask in groups(data).items():
        if not mask.any():
            continue
        for h in range(11):
            rows.append(
                dict(
                    group=group,
                    roots=int(mask.sum()),
                    h=h,
                    **{k: float(x[mask, h].mean()) for k, x in metrics.items()},
                )
            )
    calib = []
    for j, counts in enumerate(bins):
        for i, (n, total, positive) in enumerate(counts):
            if n:
                calib.append(
                    {
                        "h": j + 1,
                        "low": i / 20,
                        "high": (i + 1) / 20,
                        "n": int(n),
                        "mean_p": total / n,
                        "frequency": positive / n,
                    }
                )
    return rows, calib


def forecast_report(predictor, data, batch=None):
    """Use the observed action tape for forecast scoring, never for closed-loop MPC."""
    stats, metrics, bins = evaluate(
        predictor.net, data, predictor.device, batch=batch or predictor.batch, detail=True
    )
    rows, calibration = tables(data, metrics, bins)
    report = {"roots": len(data["map_id"]), "metrics": stats}
    for baseline in ("persistence", "uniform"):
        delta = (metrics["brier"][:, 1:] - metrics[f"{baseline}_brier"][:, 1:]).mean(1)
        report[f"paired_brier_minus_{baseline}"] = paired_brier(delta, data["map_id"])
    return report, rows, calibration, metrics
