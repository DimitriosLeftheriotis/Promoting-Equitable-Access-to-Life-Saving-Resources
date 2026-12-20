"""Demand discretisation and demand scenarios.

The road dataset carries no population attribute, so demand is represented on
a regular grid of *demand zones* (default 1 km) that intersect the network.
Each zone is anchored to a representative network node (the node closest to
the length-weighted centroid of the zone's road nodes) and receives a weight
under several transparent scenarios:

Population-distribution scenarios
    ``uniform``  every populated zone counts equally (territorial equity)
    ``road``     weight proportional to road length in the zone (exposure)
    ``sip``      settlement-intensity proxy: Gaussian kernel density of
                 road junctions (degree >= 3), a standard built-up-area
                 surrogate; used as the BASELINE when no census is supplied
    ``census``   (optional) settlement populations from a point layer

Emergency-demand scenarios (multipliers applied to the baseline)
    ``ageing``   1 + beta * d_core / max(d_core)   (older, remote hinterland)
    ``seasonal`` 1 + gamma for zones within ``coastal_band_m`` of the island
                 outline (summer tourism on the coast)
    stochastic   log-normal perturbation, see :func:`stochastic_weights`

All weights are normalised to sum to one, so coverage is reported as a share of
total demand rather than as a (fictitious) head count.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import pyproj
import shapely
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .config import Config
from .network import RoadNetwork


@dataclass
class DemandModel:
    zone_node: np.ndarray        # (I,) representative network node per zone
    zone_xy: np.ndarray          # (I, 2)
    zone_cell: np.ndarray        # (I, 2) grid indices
    zone_len_km: np.ndarray      # road length per zone
    node_zone: np.ndarray        # (N,) zone of every network node
    node_len_km: np.ndarray      # (N,) half the incident road length
    core_node: int               # urban-core node (Kerkyra town)
    d_core_km: np.ndarray        # (I,) network distance zone -> core
    coastal: np.ndarray          # (I,) bool, coastal-proxy zones
    outline: object              # shapely polygon (island outline proxy)
    weights: dict = field(default_factory=dict)
    baseline: str = "sip"
    meta: dict = field(default_factory=dict)
    node_pop: object = None      # (N,) census population snapped to nodes, if any
    zone_pop: object = None      # (I,) census population per zone, if any
    settlements: object = None   # DataFrame of settlements (snap, inclusion), if any

    @property
    def I(self) -> int:
        return len(self.zone_node)

    def node_weights(self, zone_w: np.ndarray) -> np.ndarray:
        """Disaggregate zone weights to network nodes.

        Zones with census population are split among their settlement nodes in
        proportion to population (so the result is the settlement-level demand);
        other zones are split among all their nodes in proportion to road length.
        """
        zl = np.bincount(self.node_zone, weights=self.node_len_km, minlength=self.I)
        out = zone_w[self.node_zone] * self.node_len_km / zl[self.node_zone]
        if self.node_pop is not None:
            zp = np.bincount(self.node_zone, weights=self.node_pop, minlength=self.I)
            pz = zp[self.node_zone] > 0
            out[pz] = zone_w[self.node_zone[pz]] * self.node_pop[pz] / zp[self.node_zone[pz]]
        return out


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x / x.sum()


def build_demand(net: RoadNetwork, cfg: Config) -> DemandModel:
    xy = net.xy
    node_len = np.bincount(np.r_[net.u, net.v], weights=np.r_[net.length_m, net.length_m],
                           minlength=net.n) / 2000.0          # km, half of incident length
    origin = np.floor(xy.min(0) / cfg.zone_size_m) * cfg.zone_size_m
    cell = np.floor((xy - origin) / cfg.zone_size_m).astype(int)
    keys, node_zone = np.unique(cell[:, 0] * 100000 + cell[:, 1], return_inverse=True)
    I = len(keys)
    zone_len = np.bincount(node_zone, weights=node_len, minlength=I)
    cx = np.bincount(node_zone, weights=node_len * xy[:, 0], minlength=I) / zone_len
    cy = np.bincount(node_zone, weights=node_len * xy[:, 1], minlength=I) / zone_len

    # census settlements (optional): snapped to the network before the zone
    # representatives are chosen, so that populated zones are anchored to the
    # settlements themselves rather than to the road-length centroid.
    sett, node_pop = None, None
    if cfg.settlements_path:
        sett = load_settlements(net, cfg)
        node_pop_pt, node_pop = disaggregate_population(net, sett, cfg)

    deg_all = net.degree()
    rep = np.empty(I, dtype=int)
    rep_rule = np.zeros(I, dtype=int)          # 0 = road-length centroid, 1 = population 1-median
    for z in range(I):
        idx = np.where(node_zone == z)[0]
        if node_pop is not None and node_pop[idx].sum() > 0:
            # population-weighted 1-median of the zone's populated nodes, chosen among
            # the zone's junctions (degree >= 3; else degree >= 2; else any node) so
            # that the demand of a whole zone is never anchored to a cul-de-sac
            sn = idx[node_pop[idx] > 0]
            cand_z = idx[deg_all[idx] >= 3]
            if len(cand_z) == 0:
                cand_z = idx[deg_all[idx] >= 2]
            if len(cand_z) == 0:
                cand_z = idx
            dd = np.hypot(xy[cand_z, None, 0] - xy[None, sn, 0], xy[cand_z, None, 1] - xy[None, sn, 1])
            rep[z] = cand_z[np.argmin(dd @ node_pop[sn])]
            rep_rule[z] = 1
        else:
            rep[z] = idx[np.argmin((xy[idx, 0] - cx[z]) ** 2 + (xy[idx, 1] - cy[z]) ** 2)]
    zcell = np.c_[keys // 100000, keys % 100000]

    # urban core and network distance to it
    t = pyproj.Transformer.from_crs(4326, cfg.crs_epsg, always_xy=True)
    core_xy = np.array(t.transform(*cfg.urban_core_lonlat))
    core_node = int(cKDTree(xy).query(core_xy)[1])
    d_core = dijkstra(net.adjacency("length"), indices=core_node)[rep]

    # island outline proxy and coastal band
    outline = shapely.concave_hull(shapely.MultiPoint(xy), ratio=cfg.hull_ratio)
    bnd = outline.boundary
    dist_out = np.array([bnd.distance(shapely.Point(p)) for p in xy[rep]])
    coastal = dist_out <= cfg.coastal_band_m

    dm = DemandModel(zone_node=rep, zone_xy=xy[rep], zone_cell=zcell, zone_len_km=zone_len,
                     node_zone=node_zone, node_len_km=node_len, core_node=core_node,
                     d_core_km=d_core, coastal=coastal, outline=outline)
    dm.node_pop = node_pop
    dm.settlements = sett
    dm.meta.update(zones=I, outline_area_km2=float(outline.area / 1e6),
                   grid_origin=origin.tolist(), zone_size_m=cfg.zone_size_m,
                   coastal_zone_share=float(coastal.mean()),
                   core_node_offset_m=float(np.hypot(*(xy[core_node] - core_xy))))

    # ---------------- population-distribution scenarios
    deg = net.degree()
    junc = xy[deg >= 3]
    h = cfg.kde_bandwidth_m
    tree = cKDTree(junc)
    sip = np.zeros(I)
    for z, p in enumerate(xy[rep]):
        nb = tree.query_ball_point(p, 4 * h)
        if nb:
            d2 = ((junc[nb] - p) ** 2).sum(1)
            sip[z] = np.exp(-d2 / (2 * h * h)).sum()
    dm.weights["uniform"] = _norm(np.ones(I))
    dm.weights["road"] = _norm(zone_len)
    dm.weights["sip"] = _norm(sip + 1e-9)
    dm.baseline = "sip"

    if sett is not None:
        zone_pop = np.bincount(node_zone, weights=node_pop, minlength=I)
        dm.zone_pop = zone_pop
        dm.node_pop_points = node_pop_pt
        dm.weights["census_pt"] = _norm(np.bincount(node_zone, weights=node_pop_pt, minlength=I) + 1e-12)
        dm.weights["census"] = _norm(zone_pop)
        dm.baseline = "census"
        inc = sett["included"].values
        dm.meta.update(
            census_settlements=int(len(sett)),
            census_total_population=float(sett["pop"].sum()),
            census_included_settlements=int(inc.sum()),
            census_included_inhabited=int((inc & (sett["pop"].values > 0)).sum()),
            census_included_population=float(sett["pop"].values[inc].sum()),
            census_excluded_settlements=int((~inc).sum()),
            census_excluded_population=float(sett["pop"].values[~inc].sum()),
            census_far_settlements=int((~inc).sum()),
            census_snap_median_m=float(np.median(sett["snap_m"].values[inc])),
            census_snap_popweighted_m=float(np.average(sett["snap_m"].values[inc],
                                                       weights=sett["pop"].values[inc])),
            census_snap_p95_m=float(np.percentile(sett["snap_m"].values[inc], 95)),
            census_snap_max_inhabited_m=float(sett["snap_m"].values[inc & (sett["pop"].values > 0)].max()),
            census_pop_within_100m=float(sett["pop"].values[inc & (sett["snap_m"].values <= 100)].sum()
                                         / sett["pop"].values[inc].sum()),
            census_populated_zones=int((zone_pop > 0).sum()),
            census_populated_zones_points=int((np.bincount(node_zone, weights=node_pop_pt, minlength=I) > 0).sum()),
            census_spread_settlements=int(sett.attrs.get("spread_settlements", 0)),
            census_spread_pop_share=float(sett.attrs.get("spread_pop_share", 0.0)),
            census_populated_nodes=int((node_pop > 0).sum()),
            census_res_km_used=float(sett.attrs.get("res_km_used", 0.0)),
            census_settlement_nodes=int((node_pop > 0).sum()),
            census_largest_settlement=str(sett.sort_values("pop").iloc[-1]["name"]),
            census_largest_share=float(sett["pop"].max() / sett["pop"].values[inc].sum()),
            census_excluded_groups=sett.loc[~inc].groupby("unit")["pop"].agg(["size", "sum"]).reset_index()
                                       .to_dict("records"))

    # ---------------- emergency-demand scenarios (on the baseline)
    base = dm.weights[dm.baseline]
    dm.weights["ageing"] = _norm(base * (1 + cfg.ageing_beta * d_core / d_core.max()))
    dm.weights["seasonal"] = _norm(base * (1 + cfg.seasonal_gamma * coastal))
    return dm


def stochastic_weights(base: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Mean-preserving multiplicative log-normal perturbation of demand."""
    eps = rng.normal(-sigma ** 2 / 2, sigma, size=len(base))
    return _norm(base * np.exp(eps))


POP_FIELD_CANDIDATES = ("population", "pop", "Μόνιμος_πληθυσμός", "Μόνιμος πληθυσμός", "Μόνιμ",
                        "MONIMOS", "pop2021", "POP")
NAME_FIELD_CANDIDATES = ("OIKISMOS", "name", "NAME", "settlement")
CODE_FIELD_CANDIDATES = ("KALCODE", "code", "CODE")


def _pick_col(cols, cands):
    for c in cands:
        if c in cols:
            return c
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def disaggregate_population(net: RoadNetwork, sett, cfg: Config):
    """Census population at network nodes.

    Returns ``(node_pop_points, node_pop_street)``.  *Points*: every included
    settlement is placed at its nearest network node.  *Street-weighted*
    (dasymetric) disaggregation: each network node is attributed to the
    nearest inhabited settlement (Voronoi cell) if it lies within
    ``cfg.census_disagg_radius_m``; the population of the settlement is then
    spread over the nodes of its cell in proportion to their residential-street
    length (half of the incident residential links).  Settlements whose cell
    contains no residential street keep their population at the snapped node.
    """
    inc = sett["included"].values & (sett["pop"].values > 0)
    s = sett[inc]
    pts = np.bincount(sett["node"].values[sett["included"].values],
                      weights=sett["pop"].values[sett["included"].values], minlength=net.n)
    res = net.highway == "residential"
    rl = np.bincount(np.r_[net.u[res], net.v[res]], weights=np.r_[net.length_m[res], net.length_m[res]],
                     minlength=net.n) / 2.0
    d, k = cKDTree(s[["x", "y"]].values).query(net.xy)
    m = (d <= cfg.census_disagg_radius_m) & (rl > 0)
    L = np.bincount(k[m], weights=rl[m], minlength=len(s))
    pop = s["pop"].values
    street = np.zeros(net.n)
    nm = np.where(m)[0]
    street[nm] = pop[k[nm]] * rl[nm] / L[k[nm]]
    keep = L <= 0
    street += np.bincount(s["node"].values[keep], weights=pop[keep], minlength=net.n)
    sett.attrs["spread_settlements"] = int((~keep).sum())
    sett.attrs["spread_pop_share"] = float(pop[~keep].sum() / pop.sum())
    sett.attrs["res_km_used"] = float(rl[m].sum() / 1000)
    return pts, street


def load_settlements(net: RoadNetwork, cfg: Config):
    """Read a settlement point layer with a population field and snap it to the network.

    Accepts a CSV (``x,y`` in the projected CRS or ``lon,lat``), a shapefile, a
    zipped shapefile or any layer GeoPandas can read.  Each settlement is snapped
    to its nearest network node.  Settlements farther than
    ``cfg.settlements_max_snap_m`` from the network (e.g. on other islands of the
    regional unit, which the road network does not reach) are flagged as
    excluded and carry no demand.
    """
    import pandas as pd
    from .network import _layer_uri
    path = cfg.settlements_path
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
        if {"x", "y"} <= set(df.columns):
            g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs=cfg.crs_epsg)
        else:
            g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=4326)
    else:
        g = gpd.read_file(_layer_uri(path))
        if g.crs is None:
            g = g.set_crs(cfg.crs_epsg)
    g = g.to_crs(cfg.crs_epsg)
    pf = cfg.settlements_pop_field
    if pf == "auto" or pf not in g.columns:
        pf = _pick_col(g.columns, POP_FIELD_CANDIDATES)
        if pf is None:
            num = [c for c in g.columns if c != "geometry" and np.issubdtype(g[c].dtype, np.number)]
            if len(num) != 1:
                raise KeyError(f"cannot identify the population field among {list(g.columns)}")
            pf = num[0]
    nf = _pick_col(g.columns, NAME_FIELD_CANDIDATES)
    cf = _pick_col(g.columns, CODE_FIELD_CANDIDATES)
    pts = np.c_[g.geometry.x, g.geometry.y]
    d, idx = cKDTree(net.xy).query(pts)
    code = g[cf].astype(str).values if cf else np.array([""] * len(g))
    out = pd.DataFrame({
        "code": code,
        "name": g[nf].astype(str).values if nf else np.arange(len(g)).astype(str),
        "unit": [c[:6] for c in code],          # Kallikratis municipal-unit prefix
        "pop": g[pf].fillna(0).astype(float).values,
        "x": pts[:, 0], "y": pts[:, 1], "node": idx, "snap_m": d,
        "included": d <= cfg.settlements_max_snap_m})
    out.attrs["pop_field"] = pf
    return out
