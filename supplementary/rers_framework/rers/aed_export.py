"""Export of the AED / RERS positioning points as ESRI shapefiles.

Every optimal station is a road junction of the processed network.  For each
station the export records its coordinates (GGRS87 / Greek Grid, EPSG:2100,
and WGS84), the nearest inhabited settlement, the incident road classes and,
when census population is available, the residents for whom it is the nearest
station and the residents within the coverage standard.

Shapefile field names are limited to 10 characters; text is written in UTF-8
(a .cpg file is created), so Greek settlement names are preserved.
"""
from __future__ import annotations

import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

MODEL_CODE = {"p-median": "PM", "p-center": "PC", "MCLP": "MC"}
MODEL_FILE = {"p-median": "pmedian", "p-center": "pcenter", "MCLP": "mclp"}

FIELD_DOC = {
    "AED_ID": "station identifier: model code (PM/PC/MC), budget p, rank by residents served",
    "MODEL": "optimisation model (p-median, p-center, MCLP)",
    "P": "number of stations in the deployment",
    "RANK": "rank of the station within the deployment (1 = most residents served)",
    "NODE": "index of the junction in the processed road graph",
    "DEGREE": "number of road links meeting at the junction",
    "ROADS": "road classes of the incident links",
    "X_2100": "easting, GGRS87 / Greek Grid (EPSG:2100), m",
    "Y_2100": "northing, GGRS87 / Greek Grid (EPSG:2100), m",
    "LON": "longitude, WGS84",
    "LAT": "latitude, WGS84",
    "SETTL": "nearest inhabited settlement (ELSTAT 2021 name)",
    "SETTL_CODE": "ELSTAT settlement code (KALCODE) of the nearest settlement",
    "SETTL_M": "straight-line distance to that settlement point, m",
    "RES_SERVED": "residents (2021 census) for whom this is the nearest station by road",
    "RES_5KM": "residents within the coverage standard (road distance) of this station",
    "MEAN_KM": "mean road distance (km) of the residents served by this station",
    "MAX_KM": "maximum road distance (km) of the residents served by this station",
    "STAB_PCT": "share (%) of the 50 stochastic-demand replicates selecting this site (p-median, focus p)",
}


def _road_classes(net, node):
    m = (net.u == node) | (net.v == node)
    order = ["primary", "secondary", "tertiary", "unclassified", "residential", "connector"]
    present = set(net.highway[m])
    return "/".join(c for c in order if c in present)


def station_table(net, dm, model, p, fac_nodes, Dall, radius_km, crs_epsg, stab=None):
    """Attribute table (one row per station) of one deployment."""
    to_wgs = pyproj.Transformer.from_crs(crs_epsg, 4326, always_xy=True)
    deg = net.degree()
    sett = dm.settlements
    if sett is not None:
        inh = sett[sett["included"] & (sett["pop"] > 0)].reset_index(drop=True)
        stree = cKDTree(inh[["x", "y"]].values)
    npop = dm.node_pop
    Df = Dall[:, fac_nodes]
    nearest = np.argmin(Df, axis=1)
    dmin = Df[np.arange(len(Df)), nearest]
    rows = []
    for k, node in enumerate(fac_nodes):
        x, y = net.xy[node]
        lon, lat = to_wgs.transform(x, y)
        r = {"MODEL": model, "P": int(p), "NODE": int(node), "DEGREE": int(deg[node]),
             "ROADS": _road_classes(net, node), "X_2100": round(float(x), 2), "Y_2100": round(float(y), 2),
             "LON": round(float(lon), 6), "LAT": round(float(lat), 6)}
        if sett is not None:
            dd, ii = stree.query([x, y])
            r.update(SETTL=str(inh.loc[ii, "name"]), SETTL_CODE=str(inh.loc[ii, "code"]),
                     SETTL_M=round(float(dd), 1))
        if npop is not None:
            mine = (nearest == k) & (npop > 0)
            served = float(npop[mine].sum())
            r.update(RES_SERVED=int(round(served)),
                     RES_5KM=int(round(float(npop[Df[:, k] <= radius_km + 1e-9].sum()))),
                     MEAN_KM=round(float(npop[mine] @ dmin[mine] / served), 3) if served > 0 else 0.0,
                     MAX_KM=round(float(dmin[mine].max()), 3) if mine.any() else 0.0)
        if stab is not None:
            r["STAB_PCT"] = round(100.0 * float(stab.get(int(node), 0.0)), 1)
        rows.append(r)
    df = pd.DataFrame(rows)
    key = "RES_SERVED" if "RES_SERVED" in df else "NODE"
    df = df.sort_values(key, ascending=(key == "NODE")).reset_index(drop=True)
    df.insert(0, "RANK", np.arange(1, len(df) + 1))
    df.insert(0, "AED_ID", [f"{MODEL_CODE[model]}{p:02d}-{k:02d}" for k in df["RANK"]])
    return df


def _to_shp(df, crs_epsg, path):
    g = gpd.GeoDataFrame(df.copy(), geometry=gpd.points_from_xy(df["X_2100"], df["Y_2100"]),
                         crs=f"EPSG:{crs_epsg}")
    g.to_file(path, driver="ESRI Shapefile", encoding="utf-8")
    return path


def export_aed(net, dm, sols, cand, Dall, cfg, models, out_dir, stab_freq=None, log=print):
    """Write the AED positioning points (and settlement access) as shapefiles.

    Files (all EPSG:2100):
      AED_stations_all.shp          every optimal deployment, all models, p = 1..25
      AED_p{PF}_{model}.shp         the focus deployment of each model
      settlements_access_p{PF}.shp  inhabited settlements with road distance and time
                                    to the nearest station of each focus deployment
    """
    os.makedirs(out_dir, exist_ok=True)
    PF, S = cfg.p_focus, cfg.coverage_radius_km
    stab = None
    if stab_freq is not None:
        stab = {int(n): f for n, f in zip(cand, stab_freq) if f > 0}
    tabs, written = [], []
    for model in models:
        for p in cfg.p_values:
            fac = cand[sols[(model, p)]]
            st = stab if (model == "p-median" and p == PF) else None
            t = station_table(net, dm, model, p, fac, Dall, S, cfg.crs_epsg, st)
            tabs.append(t)
            if p == PF:
                written.append(_to_shp(t, cfg.crs_epsg, os.path.join(out_dir, f"AED_p{PF}_{MODEL_FILE[model]}.shp")))
    allt = pd.concat(tabs, ignore_index=True)
    if "STAB_PCT" in allt:
        allt["STAB_PCT"] = allt["STAB_PCT"].fillna(-1.0)
    written.append(_to_shp(allt, cfg.crs_epsg, os.path.join(out_dir, "AED_stations_all.shp")))
    allt.drop(columns=[]).to_csv(os.path.join(out_dir, "AED_stations_all.csv"), index=False, encoding="utf-8")

    # settlements with access to the focus deployments
    if dm.settlements is not None:
        sett = dm.settlements
        inh = sett[sett["included"] & (sett["pop"] > 0)].reset_index(drop=True)
        At = net.adjacency("time")
        to_wgs = pyproj.Transformer.from_crs(cfg.crs_epsg, 4326, always_xy=True)
        lon, lat = to_wgs.transform(inh["x"].values, inh["y"].values)
        out = pd.DataFrame({"KALCODE": inh["code"], "NAME": inh["name"], "POP2021": inh["pop"].astype(int),
                            "SNAP_M": inh["snap_m"].round(1), "NODE": inh["node"],
                            "LON": np.round(lon, 6), "LAT": np.round(lat, 6),
                            "X_2100": inh["x"].round(2), "Y_2100": inh["y"].round(2)})
        for model in models:
            fac = cand[sols[(model, PF)]]
            t = [x for x in tabs if x["MODEL"].iloc[0] == model and x["P"].iloc[0] == PF][0]
            id_of = dict(zip(t["NODE"], t["AED_ID"]))
            Dn = Dall[np.ix_(inh["node"].values, fac)]
            Tn = dijkstra(At, directed=False, indices=list(fac))[:, inh["node"].values].T
            c = MODEL_CODE[model]
            j = Dn.argmin(1)
            out[f"AED_{c}"] = [id_of[int(fac[k])] for k in j]
            out[f"KM_{c}"] = np.round(Dn.min(1), 3)
            out[f"MIN_{c}"] = np.round(Tn.min(1), 2)
            out[f"IN5KM_{c}"] = (Dn.min(1) <= S + 1e-9).astype(int)
        g = gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out["X_2100"], out["Y_2100"]),
                             crs=f"EPSG:{cfg.crs_epsg}")
        path = os.path.join(out_dir, f"settlements_access_p{PF}.shp")
        g.to_file(path, driver="ESRI Shapefile", encoding="utf-8")
        written.append(path)

    with open(os.path.join(out_dir, "README_AED_fields.txt"), "w", encoding="utf-8") as f:
        f.write("AED / RERS positioning points - field description\n")
        f.write(f"CRS: EPSG:{cfg.crs_epsg} (GGRS87 / Greek Grid); text encoding UTF-8 (.cpg)\n")
        f.write(f"Coverage standard: {S:g} km road distance; focus budget p = {PF}\n\n")
        for k, v in FIELD_DOC.items():
            f.write(f"{k:<11s} {v}\n")
        f.write("\nsettlements_access: AED_xx = nearest station of model xx (PM p-median, PC p-center, MC MCLP),\n"
                "KM_xx / MIN_xx = road distance (km) / free-flow travel time (min) to it,\n"
                "IN5KM_xx = 1 if within the coverage standard.\n")
    log("    AED shapefiles:", ", ".join(os.path.basename(w) for w in written))
    return allt
