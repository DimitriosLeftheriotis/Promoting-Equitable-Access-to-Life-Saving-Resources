"""Resilience analysis of a deployment.

* station outage (N-1 on facilities): each station in turn is unavailable;
* random link disruption: a fraction q of road links is closed (e.g. by
  landslides, floods, wildfires), Monte Carlo;
* single-link criticality (N-1 on links): every link is closed in turn and
  the resulting loss of coverage / isolation of demand is recorded.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .metrics import evaluate
from .network import RoadNetwork


def station_outage(Dsol, w, radius):
    base = evaluate(Dsol, w, radius)
    rows = []
    for k in range(Dsol.shape[1]):
        if Dsol.shape[1] == 1:
            break
        e = evaluate(np.delete(Dsol, k, axis=1), w, radius)
        rows.append({"station": k,
                     "mean_increase_pct": 100 * (e["mean"] / base["mean"] - 1),
                     "coverage_loss_pp": 100 * (base["coverage"] - e["coverage"]),
                     "max_after": e["max"]})
    return base, rows


def _nearest_station_dist(net, fac_nodes, zone_nodes, edge_mask=None, impedance="length"):
    A = net.adjacency(impedance, edge_mask)
    d = dijkstra(A, directed=False, indices=list(fac_nodes), min_only=True)
    return d[zone_nodes]


def random_disruption(net: RoadNetwork, fac_nodes, zone_nodes, w, radius, fractions, reps, rng):
    base_d = _nearest_station_dist(net, fac_nodes, zone_nodes)
    base_cov = float(w[base_d <= radius + 1e-9].sum())
    out = []
    for q in fractions:
        k = int(round(q * net.m))
        cov, iso, mean = [], [], []
        for _ in range(reps):
            mask = np.ones(net.m, dtype=bool)
            mask[rng.choice(net.m, size=k, replace=False)] = False
            d = _nearest_station_dist(net, fac_nodes, zone_nodes, mask)
            fin = np.isfinite(d)
            cov.append(float(w[d <= radius + 1e-9].sum()))
            iso.append(float(w[~fin].sum()))
            mean.append(float(w[fin] @ d[fin] / w[fin].sum()))
        cov = np.array(cov)
        out.append({"fraction": q, "links_closed": k,
                    "coverage_mean": float(cov.mean()), "coverage_p05": float(np.percentile(cov, 5)),
                    "retention_mean": float(cov.mean() / base_cov),
                    "isolated_mean": float(np.mean(iso)), "isolated_p95": float(np.percentile(iso, 95)),
                    "mean_dist_reachable": float(np.mean(mean))})
    return base_cov, out


def link_criticality(net: RoadNetwork, fac_nodes, zone_nodes, w, radius):
    """Coverage loss and isolated demand caused by closing each link alone."""
    base_d = _nearest_station_dist(net, fac_nodes, zone_nodes)
    base_cov = float(w[base_d <= radius + 1e-9].sum())
    base_mean = float(w @ base_d)
    loss = np.zeros(net.m)
    iso = np.zeros(net.m)
    dmean = np.zeros(net.m)
    for e in range(net.m):
        mask = np.ones(net.m, dtype=bool)
        mask[e] = False
        d = _nearest_station_dist(net, fac_nodes, zone_nodes, mask)
        fin = np.isfinite(d)
        loss[e] = base_cov - float(w[d <= radius + 1e-9].sum())
        iso[e] = float(w[~fin].sum())
        dmean[e] = float(w[fin] @ d[fin]) + 0.0 - base_mean * w[fin].sum()
    return base_cov, loss, iso, dmean
