"""GIS-to-graph transformation of the road network.

Pipeline
--------
1. read the node and edge layers (ESRI shapefiles, optionally inside .zip);
2. snap every edge end-point to a node (creating nodes where none exists);
3. remove self-loops and collapse parallel edges (keep the shortest);
4. topological gap repair: connect dangling nodes to a node of a *different*
   connected fragment lying within ``gap_repair_m`` metres;
5. keep the giant connected component;
6. attach impedances (length in km, free-flow travel time in minutes).
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from .config import Config

ROAD_CLASSES = ["primary", "secondary", "tertiary", "unclassified", "residential", "connector"]


# ----------------------------------------------------------------------------- I/O
def _layer_uri(path: str) -> str:
    """Allow a zipped shapefile (``x.zip``) or a plain ``.shp`` path."""
    if path.lower().endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(path) as z:
            shp = [n for n in z.namelist() if n.lower().endswith(".shp")]
        if not shp:
            raise FileNotFoundError(f"no .shp inside {path}")
        return f"zip://{os.path.abspath(path)}!{shp[0]}"
    return path


def load_layers(cfg: Config) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    nodes = gpd.read_file(_layer_uri(cfg.nodes_path))
    edges = gpd.read_file(_layer_uri(cfg.edges_path))
    for name, g in (("nodes", nodes), ("edges", edges)):
        if g.crs is None:
            g.set_crs(epsg=cfg.crs_epsg, inplace=True)
    nodes = nodes.to_crs(epsg=cfg.crs_epsg)
    edges = edges.to_crs(epsg=cfg.crs_epsg)
    edges = edges[edges.geometry.notna() & ~edges.geometry.is_empty].reset_index(drop=True)
    return nodes, edges


# ------------------------------------------------------------------- data class
@dataclass
class RoadNetwork:
    xy: np.ndarray                 # (N, 2) node coordinates [m]
    node_id: np.ndarray            # source node_id (-1 for created nodes)
    u: np.ndarray                  # edge tail index
    v: np.ndarray                  # edge head index
    length_m: np.ndarray
    highway: np.ndarray            # road class per edge
    geoms: list                    # LineString per edge (for maps)
    crs: object
    speeds_kmh: dict
    qa: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.xy)

    @property
    def m(self) -> int:
        return len(self.u)

    @property
    def time_min(self) -> np.ndarray:
        sp_ = np.array([self.speeds_kmh.get(h, 30.0) for h in self.highway])
        return self.length_m / 1000.0 / sp_ * 60.0

    def edge_weight(self, impedance: str = "length") -> np.ndarray:
        if impedance == "length":
            return self.length_m / 1000.0          # km
        if impedance == "time":
            return self.time_min                   # minutes
        raise ValueError(impedance)

    def adjacency(self, impedance: str = "length", edge_mask: np.ndarray | None = None):
        w = self.edge_weight(impedance)
        u, v = self.u, self.v
        if edge_mask is not None:
            u, v, w = u[edge_mask], v[edge_mask], w[edge_mask]
        A = sp.coo_matrix((np.r_[w, w], (np.r_[u, v], np.r_[v, u])), shape=(self.n, self.n))
        return A.tocsr()

    def degree(self) -> np.ndarray:
        return np.bincount(np.r_[self.u, self.v], minlength=self.n)

    def to_geodataframes(self):
        nodes = gpd.GeoDataFrame(
            {"idx": np.arange(self.n), "node_id": self.node_id, "degree": self.degree()},
            geometry=gpd.points_from_xy(self.xy[:, 0], self.xy[:, 1]), crs=self.crs)
        edges = gpd.GeoDataFrame(
            {"u": self.u, "v": self.v, "length_m": self.length_m, "highway": self.highway,
             "time_min": self.time_min}, geometry=self.geoms, crs=self.crs)
        return nodes, edges


# --------------------------------------------------------------------- building
class _DSU:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_network(nodes: gpd.GeoDataFrame, edges: gpd.GeoDataFrame, cfg: Config) -> RoadNetwork:
    qa: dict = {}
    nxy = np.c_[nodes.geometry.x.values, nodes.geometry.y.values]
    idcol = next((c for c in nodes.columns if c.lower() == "node_id"), None)
    nid = nodes[idcol].values if idcol else np.arange(len(nodes))
    hw_col = "highway" if "highway" in edges else None

    geoms = list(edges.geometry.values)
    starts = np.array([g.coords[0][:2] for g in geoms])
    ends = np.array([g.coords[-1][:2] for g in geoms])
    length = np.array([g.length for g in geoms])
    highway = (edges[hw_col].fillna("unclassified").values if hw_col
               else np.array(["unclassified"] * len(edges)))
    qa["raw_nodes"] = int(len(nxy))
    qa["raw_edges"] = int(len(geoms))
    qa["raw_length_km"] = float(length.sum() / 1000)
    qa["raw_km_by_class"] = {k: float(length[highway == k].sum() / 1000) for k in ROAD_CLASSES
                             if (highway == k).any()}
    qa["raw_edges_by_class"] = dict(Counter(highway))
    if "Length_m" in edges:
        qa["max_abs_length_attr_vs_geom_m"] = float(np.abs(edges["Length_m"].values - length).max())

    # --- 1. snap end points ------------------------------------------------
    tree = cKDTree(nxy)
    ds, iu = tree.query(starts)
    de, iv = tree.query(ends)
    qa["max_endpoint_snap_m"] = float(max(ds.max(), de.max()))
    orphan = np.r_[starts[ds > cfg.endpoint_snap_m], ends[de > cfg.endpoint_snap_m]]
    created = 0
    if len(orphan):
        new = np.unique(np.round(orphan, 2), axis=0)
        nxy = np.vstack([nxy, new])
        nid = np.r_[nid, -np.ones(len(new), dtype=int)]
        tree = cKDTree(nxy)
        _, iu = tree.query(starts)
        _, iv = tree.query(ends)
        created = len(new)
    qa["nodes_created"] = int(created)

    # --- 2. self-loops / parallel edges --------------------------------------
    loop = iu == iv
    qa["self_loops_removed"] = int(loop.sum())
    keep = ~loop
    a, b = np.minimum(iu, iv), np.maximum(iu, iv)
    best: dict = {}
    for k in np.where(keep)[0]:
        key = (a[k], b[k])
        if key not in best or length[k] < length[best[key]]:
            best[key] = k
    sel = np.array(sorted(best.values()))
    qa["parallel_edges_removed"] = int(keep.sum() - len(sel))
    u, v, L, H = iu[sel], iv[sel], length[sel], highway[sel]
    G = [geoms[k] for k in sel]

    # --- 3. fragments before repair ------------------------------------------
    N = len(nxy)
    A = sp.coo_matrix((np.ones(len(u)), (u, v)), shape=(N, N))
    ncomp, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    qa["components_raw"] = int(ncomp)
    qa["giant_nodes_raw"] = int(sizes.max())
    qa["isolated_nodes_raw"] = int((np.bincount(np.r_[u, v], minlength=N) == 0).sum())

    # --- 4. gap repair: dangles -> nearest node of another fragment ---------
    deg = np.bincount(np.r_[u, v], minlength=N)
    dsu = _DSU(N)
    for x, y in zip(u, v):
        dsu.union(x, y)
    added_u, added_v, added_L = [], [], []
    for x in np.where(deg == 1)[0]:
        nb = tree.query_ball_point(nxy[x], cfg.gap_repair_m)
        cand = [j for j in nb if j != x and dsu.find(j) != dsu.find(x)]
        if not cand:
            continue
        dist = np.hypot(*(nxy[cand] - nxy[x]).T)
        j = cand[int(np.argmin(dist))]
        added_u.append(x); added_v.append(j); added_L.append(max(float(dist.min()), 0.01))
        dsu.union(x, j)
    qa["connectors_added"] = len(added_u)
    qa["connectors_length_m"] = float(np.sum(added_L)) if added_L else 0.0
    if added_u:
        G += [LineString([nxy[x], nxy[y]]) for x, y in zip(added_u, added_v)]
        u = np.r_[u, added_u]; v = np.r_[v, added_v]
        L = np.r_[L, added_L]; H = np.r_[H, ["connector"] * len(added_u)]

    # --- 5. giant component ---------------------------------------------------
    A = sp.coo_matrix((np.ones(len(u)), (u, v)), shape=(N, N))
    ncomp, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    giant = int(np.argmax(sizes))
    qa["components_after_repair"] = int(ncomp)
    keep_n = lab == giant
    remap = -np.ones(N, dtype=int)
    remap[keep_n] = np.arange(keep_n.sum())
    keep_e = keep_n[u] & keep_n[v]
    qa["dropped_fragments"] = int(ncomp - 1)
    qa["dropped_nodes"] = int((~keep_n).sum())
    qa["dropped_length_km"] = float(L[~keep_e].sum() / 1000)
    qa["dropped_km_by_class"] = dict(Counter({h: round(float(L[~keep_e][H[~keep_e] == h].sum() / 1000), 2)
                                              for h in set(H[~keep_e])}))
    net = RoadNetwork(
        xy=nxy[keep_n], node_id=nid[keep_n], u=remap[u[keep_e]], v=remap[v[keep_e]],
        length_m=L[keep_e], highway=H[keep_e], geoms=[g for g, k in zip(G, keep_e) if k],
        crs=nodes.crs, speeds_kmh=dict(cfg.speeds_kmh), qa=qa)
    qa["final_nodes"] = net.n
    qa["final_edges"] = net.m
    qa["final_length_km"] = float(net.length_m.sum() / 1000)
    qa["retained_length_share"] = qa["final_length_km"] / qa["raw_length_km"]
    return net


# -------------------------------------------------------------- graph analytics
def network_indices(net: RoadNetwork, sample_pairs_min_euclid_m: float = 1000.0) -> dict:
    """Classical transport-geography and graph-analytic descriptors."""
    v, e = net.n, net.m
    deg = net.degree()
    out = {
        "nodes": v, "edges": e, "length_km": float(net.length_m.sum() / 1000),
        "mean_edge_length_m": float(net.length_m.mean()),
        "median_edge_length_m": float(np.median(net.length_m)),
        "mean_degree": float(deg.mean()),
        "dead_ends": int((deg == 1).sum()), "pseudo_nodes_deg2": int((deg == 2).sum()),
        "junctions_deg3plus": int((deg >= 3).sum()),
        "beta_index": e / v,
        "cyclomatic_number": e - v + 1,
        "alpha_index": (e - v + 1) / (2 * v - 5),
        "gamma_index": e / (3 * (v - 2)),
        "km_by_class": {k: float(net.length_m[net.highway == k].sum() / 1000)
                        for k in ROAD_CLASSES if (net.highway == k).any()},
    }
    Dn = dijkstra(net.adjacency("length"), directed=False)
    iu = np.triu_indices(v, 1)
    dn = Dn[iu]
    out["weighted_diameter_km"] = float(dn.max())
    out["mean_shortest_path_km"] = float(dn.mean())
    de = np.hypot(*(net.xy[iu[0]] - net.xy[iu[1]]).T) / 1000
    mask = de * 1000 >= sample_pairs_min_euclid_m
    circ = dn[mask] / de[mask]
    out["circuity_median"] = float(np.median(circ))
    out["circuity_mean"] = float(np.mean(circ))
    out["circuity_p90"] = float(np.percentile(circ, 90))
    closeness = (v - 1) / Dn.sum(1)
    return out, closeness, Dn
