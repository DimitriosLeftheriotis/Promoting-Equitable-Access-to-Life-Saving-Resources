"""Regenerate every data-driven table of the manuscript from outputs/results and
compare it cell by cell with the LaTeX source. Usage: verify_tables.py RESULTS_DIR TEX"""
import sys, re, json
import pandas as pd
R, TEX = sys.argv[1], sys.argv[2]
tex = open(TEX, encoding="utf-8").read()
def strip(s):
    s = re.sub(r"\\textcolor\{(?:blue|red)\}\{([^{}]*)\}", r"\1", s)
    return s
def table_rows(label):
    i = tex.index(r"\label{%s}" % label); j = tex.index(r"\bottomrule", i)
    rows = []
    for line in strip(tex[i:j]).split("\\\\"):
        cells = [c.strip() for c in line.split("&")]
        if len(cells) > 3: rows.append(cells)
    return rows
def num(c):
    m = re.search(r"-?\d[\d\s\\,]*\.?\d*", c.replace("\\,", "").replace("~", ""))
    return m.group(0).replace(" ", "") if m else None
issues = []; nchecked = 0
def cmp(tab, key, expected, got):
    global nchecked; nchecked += 1
    if str(expected) != str(got): issues.append(f"{tab} {key}: manuscript={got} code={expected}")
f = lambda x, d=2: f"{x:.{d}f}"; pc = lambda x, d=1: f"{100*x:.{d}f}"
res = lambda n: pd.read_csv(f"{R}/{n}")
# --- Table 1 network
net = json.load(open(f"{R}/network_indices.json")); qa = json.load(open(f"{R}/network_qa.json"))
exp1 = {"Nodes": (qa["raw_nodes"], net["nodes"]), "Links": (qa["raw_edges"], net["edges"]),
        "Total length": (f(qa["raw_length_km"],1), f(net["length_km"],1))}
for r in table_rows("tab:network"):
    for k,(a,b) in exp1.items():
        if r[0].startswith(k): cmp("T1", k, f"{a}|{b}", f"{num(r[1])}|{num(r[2])}")
# --- Table 2 demand surfaces
ds = res("demand_scenarios.csv").set_index("scenario"); sp = pd.read_csv(f"{R}/demand_spearman.csv", index_col=0)
lab = {"Uniform":"uniform","Road exposure":"road","Settlement intensity":"sip","Census points":"census_pt",
       "Census":"census","Ageing hinterland":"ageing","Seasonal coast":"seasonal"}
for r in table_rows("tab:demand"):
    k = lab.get(r[0]);
    if not k: continue
    e = [pc(ds.loc[k,"top10pct_zone_share"]), pc(ds.loc[k,"coastal_share"]), f(ds.loc[k,"mean_d_core_km"])]
    g = [num(r[2]), num(r[3]), num(r[4])]
    cmp("T2", r[0]+" top/coast/dcore", e, g)
    if k != "uniform": cmp("T2", r[0]+" rho", f(sp.loc[k,"census"]), num(r[5]))
# --- Table 4 certification
c = res("pmedian_certification.csv")
for r in table_rows("tab:cert"):
    if not r[0].isdigit(): continue
    x = c[c.p == int(r[0])].iloc[0]; dev = 100*(x.heuristic-x.milp_opt)/x.milp_opt
    e = [f"{x.heuristic:.4f}", f"{x.lagrangian_lb:.4f}", f"{x.gap_pct:.3f}", str(int(x.kept)), f"{x.milp_opt:.4f}", f"{x.t_milp_s:.1f}", f"{abs(dev):.3f}" if abs(dev)<5e-4 else f"{dev:.3f}"]
    cmp("T4", f"p={r[0]}", e, [num(v) for v in r[1:8]])
# --- Table 5 comparison
s = res("budget_sweep.csv"); cen = json.load(open(f"{R}/centralised_baseline.json"))
def row5(x): return [f(x["mean"]), f(x["p90"]), f(x["max"]), pc(x["coverage"]), pc(x["backup"]), pc(x["far_share"]), f(x["gini"],3), f(x["theil"],3)]
for r in table_rows("tab:compare"):
    m = r[0].replace("\\midrule","").strip()
    if m == "Centralized": e = row5(cen)
    elif m in ("p-median","p-center","MCLP"): e = row5(s[(s.model==m)&(s.p==int(r[1]))].iloc[0])
    else: continue
    cmp("T5", f"{m} p={r[1]}", e, [num(v) for v in r[2:10]])
# --- Table 6 time
t = res("response_time.csv").replace({"Centralised":"Centralized"})
for r in table_rows("tab:time"):
    x = t[t.model == r[0]]
    if len(x)==0: continue
    x = x.iloc[0]; cmp("T6", r[0], [f(x.mean_min), f(x.p90_min), f(x.max_min), pc(x.within_8min), pc(x.within_15min)], [num(v) for v in r[2:7]])
# --- Table 7 population
pa = res("population_access.csv").replace({"Centralised":"Centralized"})
th = lambda v: f"{v/1000:.1f}"
for r in table_rows("tab:pop"):
    m = r[0].replace("\\midrule","").strip(); x = pa[(pa.model==m)&(pa.p==int(num(r[1])))] if num(r[1]) else []
    if len(x)==0: continue
    x = x.iloc[0]
    e = [f(x.mean_km_per_resident), f(x.mean_min_per_resident), th(x.res_within_3km), th(x.res_within_5km), th(x.res_within_8min), th(x.res_within_15min), th(x.res_beyond_10km)]
    cmp("T7", f"{m} p={r[1]}", e, [num(v) for v in r[2:9]])
# --- Table 8 AED
a = res("aed_stations.csv")
for r in table_rows("tab:aed"):
    x = a[a.AED_ID == r[0]]
    if len(x)==0: continue
    x = x.iloc[0]
    e = [f"{x.LAT:.5f}", f"{x.LON:.5f}", str(int(x.RES_SERVED)), str(int(x.RES_5KM)), f(x.MEAN_KM), str(int(x.STAB_PCT))]
    cmp("T8", r[0], e, [num(r[2]), num(r[3]), num(r[5]).replace("\\",""), num(r[6]).replace("\\",""), num(r[7]), num(r[8])])
# --- Table 10 benchmarks
b = res("benchmarks.csv")
nm = {"Random":"Random","Closeness top-$p$":"Closeness top-p","Demand top-$p$":"Demand top-p","$k$-means":"k-means","p-median":"p-median","p-center":"p-center","MCLP":"MCLP"}
for r in table_rows("tab:bench"):
    st = nm.get(r[0].replace("\\midrule","").strip())
    if not st: continue
    e = []
    for p in (5,10,15):
        x = b[(b.strategy==st)&(b.p==p)].iloc[0]; e += [f(x["mean"]), f(x["max"],1), pc(x.coverage)]
    cmp("T10", st, e, [num(v) for v in r[1:10]])
# --- Table 11 impedance
im = res("impedance_sensitivity.csv")
for r in table_rows("tab:impedance"):
    if not re.fullmatch(r"\d+", r[0].strip()): continue
    x = im[im.p==int(num(r[0]))].iloc[0]
    e = [f(x.network_opt_mean_km), f(x.euclid_apparent_mean_km), f(x.euclid_sol_network_mean_km), f(x.euclid_regret_pct,1), pc(x.network_mclp_cov), pc(x.euclid_mclp_apparent_cov), pc(x.euclid_mclp_actual_cov), f(x.time_regret_pct,1), f(x.jaccard_time_vs_dist)]
    cmp("T11", f"p={r[0]}", e, [num(v) for v in r[1:10]])
# --- Table 12 radius
rs = res("radius_sensitivity.csv")
for r in table_rows("tab:radius"):
    if not re.fullmatch(r"[\d.]+", r[0].strip()): continue
    x = rs[rs.radius_km==float(num(r[0]))].iloc[0]
    e = [str(int(x.lscp_min_stations)), str(int(x.uncoverable_zones))] + [pc(x[f"mclp_cov_p{p}"]) for p in (5,10,15,20,25)]
    cmp("T12", f"S={r[0]}", e, [num(v) for v in r[1:8]])
# --- Table 13 scenarios
rg = pd.read_csv(f"{R}/cross_regret_pmedian_p10.csv", index_col=0); cl = pd.read_csv(f"{R}/cross_coverage_loss_mclp_pp_p10.csv", index_col=0)
jc = pd.read_csv(f"{R}/cross_jaccard_pmedian_p10.csv", index_col=0); sw = res("scenario_sweep.csv")
lab13 = dict(lab); lab13["Census (baseline)"] = "census"
for r in table_rows("tab:scen"):
    k = lab13.get(r[0])
    if not k: continue
    off = [rg.loc[k,c] for c in rg.columns if c != k]; offc = [cl.loc[k,c] for c in cl.columns if c != k]
    pm = sw[(sw.scenario==k)&(sw.model=="p-median")&(sw.p==10)].iloc[0]; mc = sw[(sw.scenario==k)&(sw.model=="MCLP")&(sw.p==10)].iloc[0]
    e = [f(pm["mean"]), pc(mc.coverage), f(jc.loc[k,"census"]), f(sum(off)/6,1), f(max(off),1), f(sum(offc)/6,1), f(max(offc),1)]
    cmp("T13", r[0], e, [num(v) for v in r[1:8]])
# --- Table 14 resilience
rz = res("resilience.csv")
for r in table_rows("tab:res"):
    x = rz[rz.model == r[0]]
    if len(x)==0: continue
    x = x.iloc[0]
    e = [pc(x.coverage), f(x.outage_mean_increase_avg_pct,1), f(x.outage_mean_increase_worst_pct,1), f(x.outage_cov_loss_worst_pp,1), str(int(x.links_with_cov_loss_ge1pct)), f(x.worst_link_cov_loss_pp,1), pc(x.rand5_cov), pc(x.rand10_cov), pc(x.rand10_isolated)]
    cmp("T14", r[0], e, [num(v) for v in r[1:10]])
print(f"checked {nchecked} rows; mismatches: {len(issues)}")
for i in issues: print("  ", i)
