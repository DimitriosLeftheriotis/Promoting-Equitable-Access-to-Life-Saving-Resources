#!/usr/bin/env python3
"""Run the complete RERS experimental pipeline.

    python run_experiments.py      # default data: road network with residential streets
                                   # + ELSTAT 2021 settlement populations (data/*.zip)
    python run_experiments.py --nodes n.shp --edges e.shp --settlements s.shp
    python run_experiments.py --settlements none                      # proxy demand only
    python run_experiments.py --quick                                 # fast smoke run

Outputs (default ./outputs):
    results/*.csv|json   all indicators used in the manuscript
    figures/*.pdf|png    manuscript figures
    gis/rers_outputs.gpkg processed network, demand zones, deployments, link criticality
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import zlib

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.cluster import KMeans

from rers import models, plotting
from rers.config import Config
from rers.demand import build_demand, stochastic_weights
from rers.metrics import evaluate, jaccard
from rers.network import load_layers, build_network, network_indices
from rers.resilience import link_criticality, random_disruption, station_outage

MODELS = ["p-median", "p-center", "MCLP"]


class Log:
    def __init__(self, path):
        self.f = open(path, "w")
        self.t0 = time.time()

    def __call__(self, *a):
        msg = f"[{time.time() - self.t0:7.1f}s] " + " ".join(str(x) for x in a)
        print(msg, flush=True)
        self.f.write(msg + "\n"); self.f.flush()


CACHE_DIR = None


def cached(name, fn):
    """Disk checkpoint: every expensive unit is computed once and reused, so an
    interrupted run resumes where it stopped (results are seed-deterministic)."""
    path = os.path.join(CACHE_DIR, name + ".pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    out = fn()
    with open(path + ".tmp", "wb") as f:
        pickle.dump(out, f)
    os.replace(path + ".tmp", path)
    return out


def srng(cfg, *key):
    """Independent, reproducible random stream per experiment unit."""
    return np.random.default_rng([cfg.seed, *[zlib.crc32(k.encode()) if isinstance(k, str) else int(k) for k in key]])


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Config()
    ap.add_argument("--nodes", default=d.nodes_path)
    ap.add_argument("--edges", default=d.edges_path)
    ap.add_argument("--settlements", default=d.settlements_path,
                    help="settlement point layer with a population field ('none' = proxy demand only)")
    ap.add_argument("--pop-field", default="auto")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--radius", type=float, default=None, help="coverage standard S in km (default 5)")
    ap.add_argument("--p-focus", type=int, default=None)
    ap.add_argument("--no-certify", action="store_true", help="skip exact MILP certification of p-median")
    ap.add_argument("--quick", action="store_true", help="reduced replicates/budgets for a smoke test")
    ap.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args()


def main():
    a = parse()
    if a.settlements and a.settlements.lower() == "none":
        a.settlements = None
    cfg = Config(nodes_path=a.nodes, edges_path=a.edges, settlements_path=a.settlements,
                 settlements_pop_field=a.pop_field, out_dir=a.out)
    if a.radius:
        cfg.coverage_radius_km = a.radius
    if a.p_focus:
        cfg.p_focus = a.p_focus
    if a.quick:
        cfg.p_values = tuple(range(1, 13)); cfg.p_scenario = (5, 10); cfg.mc_replicates = 8
        cfg.disruption_reps = 20; cfg.random_baseline_draws = 30; cfg.n_starts = 3
    if a.smoke:   # minimal end-to-end test of the pipeline (not for reporting)
        cfg.p_values = (1, 2, 5, 10); cfg.p_scenario = (5, 10); cfg.mc_replicates = 2
        cfg.disruption_reps = 2; cfg.random_baseline_draws = 3; cfg.n_starts = 1
        cfg.coverage_radii_km = (5.0, 10.0); cfg.lagrangian_iters = 200
    R_DIR, F_DIR, G_DIR = (os.path.join(cfg.out_dir, d) for d in ("results", "figures", "gis"))
    global CACHE_DIR
    CACHE_DIR = os.path.join(cfg.out_dir, "cache")
    for d in (R_DIR, F_DIR, G_DIR, CACHE_DIR):
        os.makedirs(d, exist_ok=True)
    log = Log(os.path.join(cfg.out_dir, "run_log.txt"))
    jdump(cfg.as_dict(), os.path.join(R_DIR, "config.json"))
    S_KM = cfg.coverage_radius_km
    PF = cfg.p_focus
    summary: dict = {}

    # ======================================================== E1  network
    log("E1  building road graph")
    nodes, edges = load_layers(cfg)
    net = build_network(nodes, edges, cfg)
    ind, closeness, Dall = network_indices(net)
    jdump(net.qa, os.path.join(R_DIR, "network_qa.json"))
    jdump(ind, os.path.join(R_DIR, "network_indices.json"))
    log("    nodes", net.n, "edges", net.m, "km", round(ind["length_km"], 1),
        "circuity median", round(ind["circuity_median"], 3))

    # ======================================================== demand, candidates, matrices
    log("E2  demand zones and scenarios")
    dm = build_demand(net, cfg)
    base = dm.baseline
    w0 = dm.weights[base]
    active = w0 > 1e-9
    cand = np.where(net.degree() >= 3)[0]
    Zn = dm.zone_node
    D = Dall[np.ix_(Zn, cand)]                                         # km
    Dt = dijkstra(net.adjacency("time"), directed=False, indices=cand)[:, Zn].T   # minutes
    De = cdist(dm.zone_xy, net.xy[cand]) / 1000.0                      # km (Euclidean control)
    log("    zones", dm.I, "candidates", len(cand), "baseline demand:", base)
    scen = [k for k in ["uniform", "road", "sip", "census_pt", "census", "ageing", "seasonal"] if k in dm.weights]
    rho = pd.DataFrame([[spearmanr(dm.weights[x], dm.weights[y])[0] if x != "uniform" and y != "uniform"
                         else np.nan for y in scen] for x in scen], index=scen, columns=scen)
    rho.to_csv(os.path.join(R_DIR, "demand_spearman.csv"))
    dstat = []
    for k in scen:
        wk = dm.weights[k]
        top = np.sort(wk)[::-1]
        dstat.append({"scenario": k, "top10pct_zone_share": top[: int(np.ceil(0.1 * dm.I))].sum(),
                      "coastal_share": wk[dm.coastal].sum(),
                      "mean_d_core_km": float(wk @ dm.d_core_km),
                      "gini_weights": float(_gini_unweighted(wk))})
    pd.DataFrame(dstat).to_csv(os.path.join(R_DIR, "demand_scenarios.csv"), index=False)
    jdump(dm.meta, os.path.join(R_DIR, "demand_meta.json"))

    # ======================================================== centralised baseline
    core_c = int(np.argmin(Dall[dm.core_node, cand]))
    central = evaluate(D[:, [core_c]], w0, S_KM, active)
    central["mean_time_min"] = float(w0 @ Dt[:, core_c])
    jdump(central, os.path.join(R_DIR, "centralised_baseline.json"))
    log("    centralised baseline mean", round(central["mean"], 2), "km, coverage", round(central["coverage"], 3))

    # ======================================================== E3  budget sweep
    log("E3  budget sweep (baseline demand)")

    def sweep_unit(p):
        r_ = srng(cfg, "sweep", p)
        t = time.time(); S, c = models.solve_pmedian(D, w0, p, cfg.n_starts, r_); th = time.time() - t
        t = time.time(); lb = models.lagrangian_bound(D, w0, p, c, cfg.lagrangian_iters); tl = time.time() - t
        gap = (c - lb) / c
        crow = {"p": p, "heuristic": c, "lagrangian_lb": lb, "gap_pct": 100 * gap,
                "t_heuristic_s": th, "t_lagrangian_s": tl, "certificate": "Lagrangian bound",
                "heuristic_is_optimal": bool(gap <= 1e-6)}
        if gap > 1e-6 and not a.no_certify:
            ex = models.pmedian_exact(D, w0, p, c, time_limit=cfg.milp_time_limit, S_inc=S)
            crow.update(milp_opt=ex["opt"], kept=ex["kept"], fixed_open=ex["fixed_open"],
                        t_milp_s=ex["seconds"], milp_status=ex["status"],
                        milp_rounds=ex["rounds"], milp_vars=ex["milp_vars"],
                        certificate="LR fixing + MILP" if ex["status"] == 0 else "MILP time limit",
                        heuristic_is_optimal=bool(abs(c - ex["opt"]) <= 1e-7 * c))
            if ex["S"] is not None and ex["opt"] < c - 1e-9:
                S, c = ex["S"], ex["opt"]
        t = time.time(); Sc, Rc = models.solve_pcenter(D, w0, p, active); tc = time.time() - t
        t = time.time(); Sm, Cm = models.solve_mclp(D, w0, p, S_KM); tm = time.time() - t
        out_rows = []
        for model, SS, tt in (("p-median", S, th + tl), ("p-center", Sc, tc), ("MCLP", Sm, tm)):
            m = evaluate(D[:, SS], w0, S_KM, active)
            m.update(model=model, runtime_s=tt, mean_time_min=float(w0 @ Dt[:, SS].min(1)),
                     sites=" ".join(str(int(cand[j])) for j in SS), S=list(SS))
            out_rows.append(m)
        crow.update(pcenter_R=Rc, mclp_C=Cm)
        return out_rows, crow

    rows, sols, cert = [], {}, []
    for p in cfg.p_values:
        out_rows, crow = cached(f"sweep_p{p:02d}", lambda p=p: sweep_unit(p))
        for m in out_rows:
            sols[(m["model"], p)] = m["S"]
            rows.append({k: v for k, v in m.items() if k != "S"})
        cert.append(crow)
        log(f"    p={p:2d}  pmed {crow.get('milp_opt', crow['heuristic']):.3f} (LR gap {crow['gap_pct']:.3f}%, "
            f"{crow['certificate']})  pcenter R*={crow['pcenter_R']:.2f}  MCLP {100 * crow['mclp_C']:.1f}%")
    sweep = pd.DataFrame(rows)
    sweep.to_csv(os.path.join(R_DIR, "budget_sweep.csv"), index=False)
    pd.DataFrame(cert).to_csv(os.path.join(R_DIR, "pmedian_certification.csv"), index=False)

    # ======================================================== E4  aggregation error
    log("E4  aggregation error (zone vs node level)")
    wn = dm.node_weights(w0)
    node_D = Dall[:, cand]
    agg = []
    for p in sorted(set(cfg.p_scenario) | {PF}):
        if p not in cfg.p_values:
            continue
        for model in MODELS:
            S = sols[(model, p)]
            ez = evaluate(D[:, S], w0, S_KM, active)
            en = evaluate(node_D[:, S], wn, S_KM)
            agg.append({"model": model, "p": p, "mean_zone": ez["mean"], "mean_node": en["mean"],
                        "mean_err_pct": 100 * (ez["mean"] / en["mean"] - 1),
                        "cov_zone": ez["coverage"], "cov_node": en["coverage"],
                        "cov_err_pp": 100 * (ez["coverage"] - en["coverage"]),
                        "max_zone": ez["max"], "max_node": en["max"]})
    pd.DataFrame(agg).to_csv(os.path.join(R_DIR, "aggregation_error.csv"), index=False)

    # ======================================================== E4b population (head-count) access
    pop_rows = []
    if dm.node_pop is not None:
        log("E4b resident population access (node level, census)")
        npop = dm.node_pop
        At = net.adjacency("time")
        tot = npop.sum()
        for p in sorted(set(cfg.p_scenario) | {PF, 5, 15}):
            if p not in cfg.p_values:
                continue
            for model in MODELS:
                pop_rows.append(_pop_access(model, p, cand[sols[(model, p)]], Dall, At, npop, tot, S_KM, cfg))
        pop_rows.append(_pop_access("Centralised", 1, cand[[core_c]], Dall, At, npop, tot, S_KM, cfg))
        pd.DataFrame(pop_rows).to_csv(os.path.join(R_DIR, "population_access.csv"), index=False)

    # ======================================================== E5  benchmarks
    log("E5  benchmark strategies")
    p_bench = [p for p in (5, 10, 15) if p in cfg.p_values]
    clo_rank = np.argsort(-closeness[cand])
    zone_rank = np.argsort(-w0)

    def bench_unit():
        bench = []
        for p in p_bench:
            r_ = srng(cfg, "bench", p)
            R = [evaluate(D[:, r_.choice(len(cand), p, replace=False)], w0, S_KM, active)
                 for _ in range(cfg.random_baseline_draws)]
            r = {k: float(np.mean([x[k] for x in R])) for k in ("mean", "max", "coverage", "backup", "gini", "far_share")}
            r.update({k + "_sd": float(np.std([x[k] for x in R])) for k in ("mean", "max", "coverage", "gini")})
            bench.append(dict(strategy="Random", p=p, **r))
            S = list(clo_rank[:p])
            bench.append(dict(strategy="Closeness top-p", p=p, **_pick(evaluate(D[:, S], w0, S_KM, active))))
            S = []
            for z in zone_rank:
                j = int(np.argmin(D[z]))
                if j not in S:
                    S.append(j)
                if len(S) == p:
                    break
            bench.append(dict(strategy="Demand top-p", p=p, **_pick(evaluate(D[:, S], w0, S_KM, active))))
            km = KMeans(n_clusters=p, n_init=10, random_state=cfg.seed).fit(dm.zone_xy, sample_weight=w0)
            S = _snap_unique(km.cluster_centers_, net.xy[cand])
            bench.append(dict(strategy="k-means", p=p, **_pick(evaluate(D[:, S], w0, S_KM, active))))
            for model in MODELS:
                bench.append(dict(strategy=model, p=p, **_pick(evaluate(D[:, sols[(model, p)]], w0, S_KM, active))))
        return pd.DataFrame(bench)

    bench = cached("bench", bench_unit)
    bench.to_csv(os.path.join(R_DIR, "benchmarks.csv"), index=False)

    # ======================================================== E6  coverage radius / LSCP
    log("E6  coverage radius sensitivity and LSCP")

    def radius_unit(r):
        cov = [models.solve_mclp(D, w0, p, r, tie_break=False)[1] for p in cfg.p_values]
        coverable = active & (D.min(1) <= r + 1e-9)
        k, _ = models.set_cover(D[coverable] <= r + 1e-9)
        return cov, k, float(w0[coverable].sum()), int((active & ~coverable).sum())

    radius_curves, lscp, lscp_rows = {}, {}, []
    for r in cfg.coverage_radii_km:
        cov, k, cvb, unc = cached(f"radius_{r:g}", lambda r=r: radius_unit(r))
        radius_curves[r] = (list(cfg.p_values), cov)
        lscp[r] = k
        lscp_rows.append({"radius_km": r, "lscp_min_stations": k, "coverable_demand": cvb, "uncoverable_zones": unc,
                          **{f"mclp_cov_p{p}": c for p, c in zip(cfg.p_values, cov) if p in (5, 10, 15, 20, 25)}})
        log(f"    S={r:g} km  LSCP={k}  coverable={100 * cvb:.2f}%")
    pd.DataFrame(lscp_rows).to_csv(os.path.join(R_DIR, "radius_sensitivity.csv"), index=False)

    # ======================================================== E7  demand scenarios
    log("E7  population and emergency-demand scenarios")

    def scen_unit(s):
        ws = dm.weights[s]
        res, rows_ = {}, []
        for p in cfg.p_scenario:
            r_ = srng(cfg, "scen", s, p)
            S, c = models.solve_pmedian(D, ws, p, cfg.n_starts, r_)
            lb = models.lagrangian_bound(D, ws, p, c, cfg.lagrangian_iters)
            Sm, _ = models.solve_mclp(D, ws, p, S_KM)
            res[("p-median", p)] = S
            res[("MCLP", p)] = Sm
            for model, SS in (("p-median", S), ("MCLP", Sm)):
                m = evaluate(D[:, SS], ws, S_KM)
                m.update(scenario=s, model=model,
                         lagrangian_gap_pct=100 * (c - lb) / c if model == "p-median" else np.nan,
                         jaccard_vs_baseline=jaccard(SS, sols[(model, p)]) if p in cfg.p_values else np.nan)
                rows_.append(m)
        Sc, Rc = models.solve_pcenter(D, ws, PF, ws > 1e-9)
        pc = {"scenario": s, "R_star": Rc, **_pick(evaluate(D[:, Sc], ws, S_KM)),
              "jaccard_vs_baseline": jaccard(Sc, sols[("p-center", PF)])}
        return res, rows_, pc

    scen_sols, srows, pc_rows = {}, [], []
    for s in scen:
        res, rows_, pc = cached(f"scen_{s}", lambda s=s: scen_unit(s))
        for (model, p), SS in res.items():
            scen_sols[(s, model, p)] = SS
        srows += rows_
        pc_rows.append(pc)
        log(f"    scenario {s} done")
    pd.DataFrame(srows).to_csv(os.path.join(R_DIR, "scenario_sweep.csv"), index=False)
    pd.DataFrame(pc_rows).to_csv(os.path.join(R_DIR, "scenario_pcenter.csv"), index=False)
    n = len(scen)
    regret = np.zeros((n, n)); jac = np.zeros((n, n)); mclp_loss = np.zeros((n, n))
    for i, sa in enumerate(scen):
        for j, sb in enumerate(scen):
            wb = dm.weights[sb]
            ca = models.median_cost(D, wb, scen_sols[(sa, "p-median", PF)])
            cb = models.median_cost(D, wb, scen_sols[(sb, "p-median", PF)])
            regret[i, j] = 100 * (ca / cb - 1)
            jac[i, j] = jaccard(scen_sols[(sa, "p-median", PF)], scen_sols[(sb, "p-median", PF)])
            cova = wb @ (D[:, scen_sols[(sa, "MCLP", PF)]].min(1) <= S_KM + 1e-9)
            covb = wb @ (D[:, scen_sols[(sb, "MCLP", PF)]].min(1) <= S_KM + 1e-9)
            mclp_loss[i, j] = 100 * (covb - cova)
    for nm, M in (("regret_pmedian", regret), ("jaccard_pmedian", jac), ("coverage_loss_mclp_pp", mclp_loss)):
        pd.DataFrame(M, index=scen, columns=scen).to_csv(os.path.join(R_DIR, f"cross_{nm}_p{PF}.csv"))

    log("    stochastic demand replicates")
    Sb = sols[("p-median", PF)]

    def mc_unit(k):
        r_ = srng(cfg, "mc", k)
        wk = stochastic_weights(w0, cfg.mc_sigma, r_)
        S, c = models.solve_pmedian(D, wk, PF, max(2, cfg.n_starts // 2), r_, init=Sb)
        cb = models.median_cost(D, wk, Sb)
        _, Cm = models.solve_mclp(D, wk, PF, S_KM, tie_break=False)
        return S, {"rep": k, "opt": c, "baseline_sol_cost": cb, "regret_pct": 100 * (cb / c - 1),
                   "jaccard": jaccard(S, Sb), "mclp_opt": Cm,
                   "mclp_baseline_cov": float(wk @ (D[:, sols[("MCLP", PF)]].min(1) <= S_KM + 1e-9))}

    freq = np.zeros(len(cand)); mc = []
    for k in range(cfg.mc_replicates):
        S, row = cached(f"mc_{k:03d}", lambda k=k: mc_unit(k))
        freq[S] += 1
        mc.append(row)
    mc = pd.DataFrame(mc)
    mc["mclp_loss_pp"] = 100 * (mc.mclp_opt - mc.mclp_baseline_cov)
    mc.to_csv(os.path.join(R_DIR, "stochastic_demand.csv"), index=False)
    freq /= cfg.mc_replicates
    pd.DataFrame({"node": cand[freq > 0], "x": net.xy[cand[freq > 0], 0], "y": net.xy[cand[freq > 0], 1],
                  "frequency": freq[freq > 0]}).to_csv(os.path.join(R_DIR, "stochastic_selection_frequency.csv"), index=False)

    # ======================================================== E8  impedance: time & Euclid
    log("E8  impedance sensitivity (travel time, Euclidean)")

    def imp_unit(p):
        r_ = srng(cfg, "imp", p)
        Sd = sols[("p-median", p)]
        St, ct = models.solve_pmedian(Dt, w0, p, cfg.n_starts, r_)
        Se, ce = models.solve_pmedian(De, w0, p, cfg.n_starts, r_)
        Sme, Ce = models.solve_mclp(De, w0, p, S_KM, tie_break=False)
        cd = models.median_cost(D, w0, Sd)
        return {
            "p": p,
            "time_opt_min": ct, "time_of_distance_sol_min": models.median_cost(Dt, w0, Sd),
            "time_regret_pct": 100 * (models.median_cost(Dt, w0, Sd) / ct - 1),
            "dist_regret_of_time_sol_pct": 100 * (models.median_cost(D, w0, St) / cd - 1),
            "jaccard_time_vs_dist": jaccard(St, Sd),
            "euclid_sol_network_mean_km": models.median_cost(D, w0, Se), "network_opt_mean_km": cd,
            "euclid_regret_pct": 100 * (models.median_cost(D, w0, Se) / cd - 1),
            "euclid_apparent_mean_km": ce,
            "euclid_mclp_apparent_cov": Ce,
            "euclid_mclp_actual_cov": float(w0 @ (D[:, Sme].min(1) <= S_KM + 1e-9)),
            "network_mclp_cov": float(w0 @ (D[:, sols[("MCLP", p)]].min(1) <= S_KM + 1e-9)),
            "jaccard_euclid_vs_network": jaccard(Se, Sd)}

    imp = [cached(f"imp_p{p:02d}", lambda p=p: imp_unit(p)) for p in cfg.p_scenario]
    pd.DataFrame(imp).to_csv(os.path.join(R_DIR, "impedance_sensitivity.csv"), index=False)
    rt = []
    for model in MODELS + ["Centralised"]:
        S = sols[(model, PF)] if model != "Centralised" else [core_c]
        row = {"model": model, "p": PF if model != "Centralised" else 1}
        for th in cfg.time_thresholds_min:
            row[f"within_{th:g}min"] = evaluate(Dt[:, S], w0, th, active)["coverage"]
        e = evaluate(Dt[:, S], w0, cfg.time_thresholds_min[0], active)
        row.update(mean_min=e["mean"], p90_min=e["p90"], max_min=e["max"])
        rt.append(row)
    pd.DataFrame(rt).to_csv(os.path.join(R_DIR, "response_time.csv"), index=False)

    # ======================================================== E9  resilience
    log("E9  resilience")

    def res_unit(model):
        r_ = srng(cfg, "res", model)
        S = sols[(model, PF)]
        b, rows_o = station_outage(D[:, S], w0, S_KM)
        _, rows_d = random_disruption(net, cand[S], Zn, w0, S_KM, cfg.disruption_fractions,
                                      cfg.disruption_reps, r_)
        _, loss, iso, _ = link_criticality(net, cand[S], Zn, w0, S_KM)
        return b, rows_o, rows_d, loss, iso

    outage, disruption, res_rows, crit = {}, {}, [], {}
    for model in MODELS:
        b, rows_o, rows_d, loss, iso = cached(f"res_{model}", lambda model=model: res_unit(model))
        outage[model], disruption[model], crit[model] = rows_o, rows_d, (loss, iso)
        res_rows.append({
            "model": model, "p": PF, "coverage": b["coverage"], "backup": b["backup"],
            "outage_mean_increase_avg_pct": np.mean([r["mean_increase_pct"] for r in rows_o]),
            "outage_mean_increase_worst_pct": np.max([r["mean_increase_pct"] for r in rows_o]),
            "outage_cov_loss_avg_pp": np.mean([r["coverage_loss_pp"] for r in rows_o]),
            "outage_cov_loss_worst_pp": np.max([r["coverage_loss_pp"] for r in rows_o]),
            "outage_max_after_worst_km": np.max([r["max_after"] for r in rows_o]),
            "links_with_cov_loss": int((loss > 1e-9).sum()), "links_with_cov_loss_ge1pct": int((loss >= 0.01).sum()),
            "links_isolating_demand": int((iso > 1e-9).sum()),
            "worst_link_cov_loss_pp": 100 * loss.max(), "worst_link_isolated_pct": 100 * iso.max(),
            **{f"rand{r['fraction'] * 100:g}_cov": r["coverage_mean"] for r in rows_d},
            **{f"rand{r['fraction'] * 100:g}_retention": r["retention_mean"] for r in rows_d},
            **{f"rand{r['fraction'] * 100:g}_isolated": r["isolated_mean"] for r in rows_d}})
        log(f"    {model} done")
    pd.DataFrame(res_rows).to_csv(os.path.join(R_DIR, "resilience.csv"), index=False)
    jdump({"outage": outage, "disruption": disruption}, os.path.join(R_DIR, "resilience_detail.json"))

    # ======================================================== figures
    log("Figures")
    plotting.framework_diagram(F_DIR)
    plotting.study_area(net, dm, F_DIR)
    plotting.demand_scenarios(net, dm, F_DIR)
    plotting.budget_curves(sweep, central, F_DIR, S_KM)
    node_dist = {m: Dall[:, cand[sols[(m, PF)]]].min(1) for m in MODELS}
    vmax = float(np.percentile(np.concatenate(list(node_dist.values())), 99))
    plotting.deployment_maps(net, {m: cand[sols[(m, PF)]] for m in MODELS}, node_dist, vmax, F_DIR, PF)
    cdf = {}
    for m in MODELS + ["Centralised"]:
        dd = D[:, sols[(m, PF)]].min(1) if m != "Centralised" else D[:, core_c]
        o = np.argsort(dd)
        cdf[m] = (dd[o], np.cumsum(w0[o]))
    plotting.equity_plots(cdf, sweep[sweep.p >= 2], F_DIR, S_KM)
    plotting.benchmark_bars(bench, F_DIR, S_KM)
    lab = {"uniform": "Uniform", "road": "Road", "sip": "SIP", "census_pt": "Census pts", "census": "Census",
           "ageing": "Ageing", "seasonal": "Seasonal"}
    sel = freq > 0
    plotting.sensitivity_plots(radius_curves, lscp, regret, [lab[s] for s in scen], net,
                               net.xy[cand[sel]], freq[sel], F_DIR)
    plotting.resilience_plots(outage, disruption, net, crit["p-median"][0], crit["p-median"][1],
                              net.xy[cand[sols[("p-median", PF)]]], F_DIR, S_KM,
                              base_cov={m: float(sweep[(sweep.model == m) & (sweep.p == PF)].coverage.iloc[0])
                                        for m in MODELS})

    # ======================================================== GIS export
    log("GIS export")
    try:
        import geopandas as gpd
        from shapely.geometry import box
        gn, ge = net.to_geodataframes()
        ge["crit_cov_loss_pmed"] = crit["p-median"][0]
        ge["crit_isolated_pmed"] = crit["p-median"][1]
        gpkg = os.path.join(G_DIR, "rers_outputs.gpkg")
        if os.path.exists(gpkg):
            os.remove(gpkg)
        ge.to_file(gpkg, layer="road_edges", driver="GPKG")
        gn.to_file(gpkg, layer="road_nodes", driver="GPKG")
        ox, oy = dm.meta["grid_origin"]; s = cfg.zone_size_m
        zones = gpd.GeoDataFrame({"zone": np.arange(dm.I), "rep_node": Zn, "road_km": dm.zone_len_km,
                                  "d_core_km": dm.d_core_km, "coastal": dm.coastal,
                                  **{f"w_{k}": v for k, v in dm.weights.items()}},
                                 geometry=[box(ox + cx * s, oy + cy * s, ox + (cx + 1) * s, oy + (cy + 1) * s)
                                           for cx, cy in dm.zone_cell], crs=net.crs)
        zones.to_file(gpkg, layer="demand_zones", driver="GPKG")
        st = []
        for m in MODELS:
            for p in sorted(set((5, PF, 15)) & set(cfg.p_values)):
                for j in sols[(m, p)]:
                    st.append({"model": m, "p": p, "node": int(cand[j]), "x": net.xy[cand[j], 0], "y": net.xy[cand[j], 1]})
        st = pd.DataFrame(st)
        gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st.x, st.y), crs=net.crs).to_file(
            gpkg, layer="rers_stations", driver="GPKG")
    except Exception as ex:  # GIS export is a convenience, never fatal
        log("    GIS export skipped:", ex)

    # ======================================================== AED positioning points (shapefiles)
    log("AED positioning points -> shapefiles")
    from rers.aed_export import export_aed
    aed = export_aed(net, dm, sols, cand, Dall, cfg, MODELS, os.path.join(G_DIR, "aed_shapefiles"),
                     stab_freq=freq, log=log)
    aed.to_csv(os.path.join(R_DIR, "aed_stations.csv"), index=False, encoding="utf-8")
    plotting.aed_positions(net, dm, aed[aed.P == PF], F_DIR, PF)

    # ======================================================== summary
    f = sweep[sweep.p == PF].set_index("model")
    summary.update(
        network=ind, qa=net.qa, demand=dm.meta, centralised=central,
        population_access=pop_rows,
        focus={m: _pick(f.loc[m].to_dict()) for m in MODELS},
        certification=pd.DataFrame(cert).to_dict("records"),
        lscp={str(k): v for k, v in lscp.items()},
        stochastic={"regret_mean": mc.regret_pct.mean(), "regret_p95": mc.regret_pct.quantile(0.95),
                    "jaccard_mean": mc.jaccard.mean(), "mclp_loss_mean_pp": mc.mclp_loss_pp.mean(),
                    "mclp_loss_p95_pp": mc.mclp_loss_pp.quantile(0.95),
                    "always_selected": int((freq >= 0.999).sum()), "ever_selected": int((freq > 0).sum())})
    jdump(summary, os.path.join(R_DIR, "summary.json"))
    log("done.")


def _pop_access(model, p, fac_nodes, Dall, At, npop, tot, S_KM, cfg):
    """Resident-population indicators at node level (census population)."""
    dn = Dall[:, fac_nodes].min(1)
    tn = dijkstra(At, directed=False, indices=list(fac_nodes), min_only=True)
    m = npop > 0
    row = {"model": model, "p": p, "residents": float(tot),
           "mean_km_per_resident": float(npop @ dn / tot),
           "p90_km": float(_wq(dn[m], npop[m], 0.9)),
           "max_km": float(dn[m].max()),
           "mean_min_per_resident": float(npop @ tn / tot),
           "max_min": float(tn[m].max())}
    for r in sorted(set(cfg.coverage_radii_km) | {S_KM}):
        row[f"res_within_{r:g}km"] = float(npop[dn <= r + 1e-9].sum())
    row["res_beyond_10km"] = float(npop[dn > 10.0].sum())
    for th in cfg.time_thresholds_min:
        row[f"res_within_{th:g}min"] = float(npop[tn <= th + 1e-9].sum())
    return row


def _wq(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return x[o][np.searchsorted(cw, q).clip(0, len(x) - 1)]


def _pick(d):
    keys = ("mean", "median", "p90", "max", "coverage", "backup", "far_share", "gini", "theil", "cv",
            "uncovered_zones", "load_max", "load_cv", "coverage_per_station", "mean_time_min", "runtime_s")
    return {k: d[k] for k in keys if k in d}


def _snap_unique(points, cand_xy):
    S = []
    dist = cdist(points, cand_xy)
    for i in range(len(points)):
        for j in np.argsort(dist[i]):
            if j not in S:
                S.append(int(j)); break
    return S


def _gini_unweighted(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


if __name__ == "__main__":
    main()
