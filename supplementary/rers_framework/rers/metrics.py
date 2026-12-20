"""Accessibility, coverage, efficiency and spatial-equity indicators.

All demand-weighted statistics use normalised weights, so coverage figures
are shares of total demand.
"""
from __future__ import annotations

import numpy as np

from .models import nearest_two


def weighted_quantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(cw, q, side="left").clip(0, len(x) - 1)])


def gini(x, w):
    """Demand-weighted Gini coefficient of access distance."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    o = np.argsort(x)
    x, w = x[o], w[o]
    W, mu = w.sum(), (w @ x) / w.sum()
    if mu == 0:
        return 0.0
    cw = np.cumsum(w)
    cxw = np.cumsum(w * x)
    # sum_i sum_j w_i w_j |x_i - x_j| = 2 * sum_i w_i (x_i * CW_{i-1} - CXW_{i-1})
    s = 2 * np.sum(w * (x * (cw - w) - (cxw - w * x)))
    return float(s / (2 * W * W * mu))


def theil(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    mu = (w @ x) / w.sum()
    r = x / mu
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(r > 0, r * np.log(r), 0.0)
    return float((w @ t) / w.sum())


def evaluate(Dsol: np.ndarray, w: np.ndarray, radius: float, active=None,
             far_km: float = 10.0) -> dict:
    """Indicators for one deployment.

    Dsol : (I x p) impedance from every demand zone to every open station.
    """
    I, p = Dsol.shape
    act = (w > 1e-9) if active is None else active
    W = w.sum()
    d1, c1, d2 = nearest_two(Dsol)
    finite = np.isfinite(d1)
    dd = np.where(finite, d1, np.nan)
    load = np.bincount(c1[finite], weights=w[finite], minlength=p) / W
    out = {
        "p": p,
        "mean": float(np.nansum(w * dd) / w[finite].sum()),
        "median": weighted_quantile(d1[finite], w[finite], 0.5),
        "p90": weighted_quantile(d1[finite], w[finite], 0.9),
        "max": float(d1[act & finite].max()),
        "coverage": float(w[d1 <= radius + 1e-9].sum() / W),
        "backup": float(w[d2 <= radius + 1e-9].sum() / W),
        "far_share": float(w[d1 > far_km].sum() / W),
        "isolated_share": float(w[~finite].sum() / W),
        "gini": gini(d1[finite], w[finite]),
        "theil": theil(d1[finite], w[finite]),
        "cv": float(np.sqrt(np.average((d1[finite] - (w[finite] @ d1[finite]) / w[finite].sum()) ** 2,
                                       weights=w[finite])) / ((w[finite] @ d1[finite]) / w[finite].sum())),
        "uncovered_zones": int(((d1 > radius + 1e-9) & act).sum()),
        "load_max": float(load.max()),
        "load_cv": float(load.std() / load.mean()) if p > 1 else 0.0,
    }
    out["coverage_per_station"] = out["coverage"] / p
    return out


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0
