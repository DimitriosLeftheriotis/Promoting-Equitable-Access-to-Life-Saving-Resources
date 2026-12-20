"""Generate LaTeX table bodies for the manuscript from outputs/results."""
import json, os, sys
import pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "outputs/results"
out = []
def emit(name, lines): out.append(f"%%%% {name}\n" + "\n".join(lines) + "\n")
f = lambda x, d=2: f"{x:.{d}f}"
pc = lambda x, d=1: f"{100*x:.{d}f}"

# certification
c = pd.read_csv(f"{R}/pmedian_certification.csv")
L = []
for _, r in c[c.milp_opt.notna()].iterrows():
    dev = 100 * (r.heuristic - r.milp_opt) / r.milp_opt
    L.append(f"{int(r.p)} & {r.heuristic:.4f} & {r.lagrangian_lb:.4f} & {r.gap_pct:.3f} & {int(r.kept)} & {r.milp_opt:.4f} & {r.t_milp_s:.1f} & {dev:.3f} \\\\")
emit("cert", L)

# main comparison
s = pd.read_csv(f"{R}/budget_sweep.csv")
cen = json.load(open(f"{R}/centralised_baseline.json"))
L = [f"Centralised & 1 & {f(cen['mean'])} & {f(cen['p90'])} & {f(cen['max'])} & {pc(cen['coverage'])} & {pc(cen['backup'])} & {pc(cen['far_share'])} & {f(cen['gini'],3)} & {f(cen['theil'],3)} \\\\", "\\midrule"]
for p in (5, 10, 15):
    for m in ("p-median", "p-center", "MCLP"):
        r = s[(s.model == m) & (s.p == p)].iloc[0]
        L.append(f"{m} & {p} & {f(r['mean'])} & {f(r.p90)} & {f(r['max'])} & {pc(r.coverage)} & {pc(r.backup)} & {pc(r.far_share)} & {f(r.gini,3)} & {f(r.theil,3)} \\\\")
    if p != 15: L.append("\\midrule")
emit("compare", L)

# response time
t = pd.read_csv(f"{R}/response_time.csv")
L = [f"{r.model} & {int(r.p)} & {f(r.mean_min)} & {f(r.p90_min)} & {f(r.max_min)} & {pc(r.within_8min)} & {pc(r.within_15min)} \\\\" for _, r in t.iterrows()]
emit("time", L)

# benchmarks
b = pd.read_csv(f"{R}/benchmarks.csv")
L = []
for st in ["Random", "Closeness top-p", "Demand top-p", "k-means", "p-median", "p-center", "MCLP"]:
    row = [st.replace("top-p", "top-$p$").replace("k-means", "$k$-means")]
    for p in (5, 10, 15):
        r = b[(b.strategy == st) & (b.p == p)].iloc[0]
        row += [f(r['mean']), f(r['max'],1), pc(r.coverage)]
    L.append(" & ".join(row) + " \\\\")
emit("bench", L)

# impedance
im = pd.read_csv(f"{R}/impedance_sensitivity.csv")
L = []
for _, r in im.iterrows():
    L.append(f"{int(r.p)} & {f(r.network_opt_mean_km)} & {f(r.euclid_apparent_mean_km)} & {f(r.euclid_sol_network_mean_km)} & {f(r.euclid_regret_pct,1)} & {pc(r.network_mclp_cov)} & {pc(r.euclid_mclp_apparent_cov)} & {pc(r.euclid_mclp_actual_cov)} & {f(r.time_regret_pct,1)} & {f(r.jaccard_time_vs_dist)} \\\\")
emit("impedance", L)

# radius
rd = pd.read_csv(f"{R}/radius_sensitivity.csv")
L = [f"{r.radius_km:g} & {int(r.lscp_min_stations)} & {int(r.uncoverable_zones)} & {pc(r.mclp_cov_p5)} & {pc(r.mclp_cov_p10)} & {pc(r.mclp_cov_p15)} & {pc(r.mclp_cov_p20)} & {pc(r.mclp_cov_p25)} \\\\" for _, r in rd.iterrows()]
emit("radius", L)

# scenarios at p=10
sc = pd.read_csv(f"{R}/scenario_sweep.csv")
reg = pd.read_csv(f"{R}/cross_regret_pmedian_p10.csv", index_col=0)
jac = pd.read_csv(f"{R}/cross_jaccard_pmedian_p10.csv", index_col=0)
cl = pd.read_csv(f"{R}/cross_coverage_loss_mclp_pp_p10.csv", index_col=0)
lab = {"uniform": "Uniform", "road": "Road exposure", "sip": "Settlement intensity", "ageing": "Ageing hinterland", "seasonal": "Seasonal coast"}
L = []
for k in reg.index:
    pm = sc[(sc.scenario == k) & (sc.model == "p-median") & (sc.p == 10)].iloc[0]
    mc = sc[(sc.scenario == k) & (sc.model == "MCLP") & (sc.p == 10)].iloc[0]
    off = [reg.loc[k, j] for j in reg.columns if j != k]
    offc = [cl.loc[k, j] for j in cl.columns if j != k]
    L.append(f"{lab[k]} & {f(pm['mean'])} & {pc(mc.coverage)} & {f(jac.loc[k, 'sip'])} & {f(sum(off)/len(off),1)} & {f(max(off),1)} & {f(sum(offc)/len(offc),1)} & {f(max(offc),1)} \\\\")
emit("scen", L)

# resilience
rs = pd.read_csv(f"{R}/resilience.csv")
L = []
for _, r in rs.iterrows():
    L.append(f"{r.model} & {pc(r.coverage)} & {f(r.outage_mean_increase_avg_pct,1)} & {f(r.outage_mean_increase_worst_pct,1)} & {f(r.outage_cov_loss_worst_pp,1)} & {int(r.links_with_cov_loss_ge1pct)} & {f(r.worst_link_cov_loss_pp,1)} & {pc(r.rand5_cov)} & {pc(r.rand10_cov)} & {pc(r.rand10_isolated)} \\\\")
emit("res", L)

# aggregation
ag = pd.read_csv(f"{R}/aggregation_error.csv")
emit("agg", [f"mean err range {ag.mean_err_pct.min():.2f}..{ag.mean_err_pct.max():.2f}%; cov err {ag.cov_err_pp.min():.2f}..{ag.cov_err_pp.max():.2f} pp; max underest {(ag.max_node-ag.max_zone).min():.2f}..{(ag.max_node-ag.max_zone).max():.2f} km"])
print("\n".join(out))
