"""Figures for the manuscript (vector PDF + 300 dpi PNG)."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})

MODEL_COLORS = {"p-median": "#1f5fa8", "p-center": "#c0392b", "MCLP": "#1e8449",
                "Centralised": "#7f7f7f"}
CLASS_STYLE = {"primary": ("#c0392b", 1.6), "secondary": ("#e67e22", 1.1),
               "tertiary": ("#2471a3", 0.8), "unclassified": ("#9aa5ab", 0.5),
               "residential": ("#c7cdd1", 0.35), "connector": ("#000000", 1.0)}


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- map helpers
def _segments(net):
    return [np.asarray(g.coords)[:, :2] for g in net.geoms]


def map_axes(ax, net, title=None, north=True, scale=True):
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    x0, y0 = net.xy.min(0)
    x1, y1 = net.xy.max(0)
    pad = 1500
    ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y0 - pad, y1 + pad)
    # scale bar (10 km) and north arrow
    if scale:
        bx, by = x0, y0 - 300
        ax.plot([bx, bx + 10000], [by, by], color="k", lw=2, solid_capstyle="butt")
        ax.text(bx + 5000, by + 700, "10 km", ha="center", va="bottom", fontsize=7)
    if north:
        ax.annotate("N", xy=(x1 - 1000, y1), xytext=(x1 - 1000, y1 - 5000), ha="center",
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=1), fontsize=8, fontweight="bold")
    if title:
        ax.set_title(title, loc="left", fontweight="bold")


def draw_network(ax, net, color="#b8c1c6", lw=0.5, zorder=1):
    ax.add_collection(LineCollection(_segments(net), colors=color, linewidths=lw, zorder=zorder))


def draw_network_by_class(ax, net):
    segs = _segments(net)
    for cls in ["residential", "unclassified", "tertiary", "secondary", "primary", "connector"]:
        idx = np.where(net.highway == cls)[0]
        if len(idx) == 0:
            continue
        c, lw = CLASS_STYLE[cls]
        L = net.length_m[idx].sum()
        lab = f"{cls} ({L / 1000:.0f} km)" if L >= 1000 else f"{cls} gap repair ({L:.0f} m)"
        ax.add_collection(LineCollection([segs[i] for i in idx], colors=c, linewidths=lw, label=lab))


def _trunc(name, a=0.12, b=1.0):
    from matplotlib.colors import LinearSegmentedColormap
    base = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(f"{name}_t", base(np.linspace(a, b, 256)))


DIST_CMAP = _trunc("viridis_r", 0.0, 0.92)


def draw_network_values(ax, net, node_val, cmap=None, vmin=0, vmax=None, lw=1.0):
    cmap = cmap or DIST_CMAP
    segs = _segments(net)
    ev = (node_val[net.u] + node_val[net.v]) / 2
    lc = LineCollection(segs, cmap=cmap, linewidths=lw)
    lc.set_array(np.where(np.isfinite(ev), ev, np.nan))
    lc.set_clim(vmin, vmax if vmax is not None else np.nanmax(ev[np.isfinite(ev)]))
    ax.add_collection(lc)
    return lc


def draw_zones(ax, dm, values, cmap="YlOrRd", vmin=None, vmax=None, alpha=0.9, log=False):
    ox, oy = dm.meta["grid_origin"]
    s = dm.meta["zone_size_m"]
    patches = [Rectangle((ox + cx * s, oy + cy * s), s, s) for cx, cy in dm.zone_cell]
    pc = PatchCollection(patches, cmap=cmap, alpha=alpha, linewidths=0)
    pc.set_array(np.asarray(values))
    if log:
        from matplotlib.colors import LogNorm
        pc.set_norm(LogNorm(vmin=vmin, vmax=vmax))
    else:
        pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    return pc


def draw_stations(ax, xy, color="#ffffff", edge="#000000", size=110, marker="*", label=None, z=6):
    ax.scatter(xy[:, 0], xy[:, 1], s=size, marker=marker, c=color, edgecolors=edge,
               linewidths=0.9, zorder=z, label=label)


# ---------------------------------------------------------------- framework
def framework_diagram(out_dir, name="fig1_framework"):
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    stages = [
        ("1  GIS data layer", "OpenStreetMap roads (primary, secondary, tertiary, unclassified, residential)\n"
         "Multipart→Singlepart · FeatureToLine (planarisation) · FeatureVerticesToPoints\n"
         "DeleteIdentical → nodes / edges  ·  ELSTAT 2021 settlements with resident population",
         "#d6eaf8"),
        ("2  Graph construction", "end-point snapping · self-loop & parallel-link removal\n"
         "topological gap repair (≤25 m) · giant component · impedances (km, min)", "#d4efdf"),
        ("3  Demand & candidate sites", "census population snapped to the network and spread along residential streets\n"
         "1 km demand zones (weighted 1-median representatives) · proxies (uniform, road, SIP)\n"
         "emergency scenarios (ageing hinterland, seasonal coast, stochastic) · junction candidates",
         "#fdebd0"),
        ("4  Shortest-path matrices", "network distance  ·  free-flow travel time  ·  Euclidean (control)",
         "#ebdef0"),
        ("5  Facility-location models", "p-median (accessibility)  ·  p-center (worst case)  ·  MCLP (coverage)\n"
         "LSCP (minimum budget) · exact MILP + Lagrangian bounds · heuristic tie-breaking",
         "#fadbd8"),
        ("6  Evaluation & sensitivity", "accessibility · coverage & backup · spatial equity (Gini, Theil)\n"
         "resilience (station outage, link closures) · budgets · radii · impedance · demand",
         "#e5e8e8"),
    ]
    gap, top, line_h, head_h = 2.6, 99.0, 2.45, 5.2
    y = top
    for k, (t, body, col) in enumerate(stages):
        nl = body.count("\n") + 1
        h = head_h + nl * line_h + 1.6
        y -= h
        ax.add_patch(FancyBboxPatch((3, y), 94, h, boxstyle="round,pad=0.35,rounding_size=1.5",
                                    fc=col, ec="#34495e", lw=0.8))
        ax.text(5, y + h - 1.4, t, fontweight="bold", fontsize=9, va="top")
        ax.text(5, y + h - head_h + 0.2, body, fontsize=7.6, va="top", linespacing=1.38)
        if k < len(stages) - 1:
            ax.annotate("", xy=(50, y - gap + 0.4), xytext=(50, y - 0.5),
                        arrowprops=dict(arrowstyle="-|>", color="#34495e", lw=1.1))
        y -= gap
    ax.text(50, y - 0.5, "Output: decision-support maps, deployment plans and indicator tables for RERS siting",
            ha="center", va="top", fontsize=8, style="italic")
    ax.text(50, y - 3.6, "AED positioning points exported as ESRI shapefiles (EPSG:2100)",
            ha="center", va="top", fontsize=8, style="italic")
    ax.set_ylim(y - 7.0, 100)
    save(fig, out_dir, name)


# ---------------------------------------------------------------- study area
def study_area(net, dm, out_dir, name="fig2_study_area"):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.0))
    ax = axes[0]
    map_axes(ax, net, "(a) Processed road network")
    draw_network_by_class(ax, net)
    c = net.xy[dm.core_node]
    ax.scatter(*c, marker="s", s=40, c="k", zorder=5, label="urban core (Kerkyra)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.07), frameon=False, fontsize=6.2, handlelength=1.3)
    ax = axes[1]
    census = dm.baseline == "census"
    map_axes(ax, net, "(b) Resident population, 1 km zones" if census else "(b) Demand zones (1 km)")
    draw_network(ax, net, lw=0.3)
    wb = dm.weights[dm.baseline] * 100
    pos = wb > 1e-7
    vmin = max(wb[pos].min(), 1e-3)
    pc = draw_zones(ax, dm, np.where(pos, np.clip(wb, vmin, None), np.nan), cmap="YlOrRd",
                    vmin=vmin, vmax=wb.max(), log=True)
    ax.plot(*dm.outline.exterior.xy, color="#2c3e50", lw=0.6, ls="--")
    if census and dm.settlements is not None:
        st = dm.settlements[dm.settlements["included"] & (dm.settlements["pop"] > 0)]
        ax.scatter(st["x"], st["y"], s=1.5 + 60 * np.sqrt(st["pop"] / st["pop"].max()), facecolors="none",
                   edgecolors="#1b2631", linewidths=0.35, zorder=4)
    cb = fig.colorbar(pc, ax=ax, shrink=0.55, pad=0.01)
    cb.set_label("share of residents per zone (%)" if census else "baseline demand share per zone (%)")
    save(fig, out_dir, name)


def demand_scenarios(net, dm, out_dir, name="fig3_demand_scenarios"):
    if dm.baseline == "census":
        keys = [("census_pt", "(a) Census, points"), ("sip", "(b) SIP proxy"),
                ("ageing", "(c) Ageing hinterl."), ("seasonal", "(d) Seasonal coast")]
    else:
        keys = [("road", "(a) Road exposure"), ("sip", "(b) SIP (baseline)"),
                ("ageing", "(c) Ageing hinterland"), ("seasonal", "(d) Seasonal coast")]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 3.7))
    allv = np.concatenate([dm.weights[k] * 100 for k, _ in keys])
    allv = allv[allv > 1e-7]
    vmin, vmax = max(np.percentile(allv, 1), 1e-3), allv.max()
    for k, (ax, (key, t)) in enumerate(zip(axes, keys)):
        map_axes(ax, net, None, north=(k == 0), scale=(k == 0))
        ax.set_title(t, fontsize=8, loc="left", fontweight="bold")
        draw_network(ax, net, lw=0.2)
        wk = dm.weights[key] * 100
        pc = draw_zones(ax, dm, np.where(wk > 1e-7, np.clip(wk, vmin, None), np.nan), vmin=vmin, vmax=vmax, log=True)
        if key == "seasonal":
            ax.plot(*dm.outline.exterior.xy, color="#2c3e50", lw=0.5, ls="--")
    cb = fig.colorbar(pc, ax=axes, shrink=0.6, pad=0.02, orientation="horizontal", aspect=40)
    cb.set_label("demand share per zone (%, log scale)")
    save(fig, out_dir, name)


# ---------------------------------------------------------------- sweep curves
def budget_curves(sweep, central, out_dir, radius, name="fig4_budget_curves"):
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8))
    specs = [("mean", "mean distance (km)", "(a) Average accessibility", 1),
             ("max", "maximum distance (km)", "(b) Worst-case access", 1),
             ("coverage", f"demand within {radius:g} km (%)", "(c) Coverage", 100),
             ("backup", f"demand with 2 stations ≤{radius:g} km (%)", "(d) Backup coverage", 100),
             ("far_share", "demand beyond 10 km (%)", "(e) Underserved demand", 100),
             ("gini", "Gini of access distance", "(f) Relative inequality", 1)]
    for ax, (col, yl, t, f) in zip(axes.ravel(), specs):
        for model in ["p-median", "p-center", "MCLP"]:
            g = sweep[sweep.model == model]
            ax.plot(g["p"], g[col] * f, marker="o", ms=2.2, lw=1.1, color=MODEL_COLORS[model], label=model)
        ax.axhline(central[col] * f, color=MODEL_COLORS["Centralised"], ls=":", lw=1,
                   label="centralised (p=1)")
        ax.set_xlabel("number of stations p"); ax.set_ylabel(yl); ax.set_title(t, loc="left")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    save(fig, out_dir, name)


def deployment_maps(net, sols, node_dist, vmax, out_dir, p, name="fig5_deployments"):
    fig, axes = plt.subplots(1, len(sols), figsize=(7.4, 4.6))
    for ax, (model, nodes) in zip(axes, sols.items()):
        map_axes(ax, net, None)
        ax.set_title(f"{model} (p = {p})", loc="left", fontweight="bold")
        lc = draw_network_values(ax, net, node_dist[model], vmax=vmax, lw=0.9)
        draw_stations(ax, net.xy[nodes], color=MODEL_COLORS[model])
    cb = fig.colorbar(lc, ax=axes, shrink=0.6, orientation="horizontal", pad=0.02, aspect=40)
    cb.set_label("network distance to the nearest RERS (km)")
    save(fig, out_dir, name)


def equity_plots(cdf_data, pareto, out_dir, radius, name="fig6_equity_tradeoff"):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    for model, (x, cw) in cdf_data.items():
        ax.step(x, cw * 100, where="post", color=MODEL_COLORS.get(model, "k"), lw=1.3, label=model,
                ls=":" if model == "Centralised" else "-")
    ax.axvline(radius, color="k", lw=0.6, ls="--")
    ax.set_xlabel("network distance to nearest station (km)")
    ax.set_ylabel("cumulative demand served (%)")
    ax.set_title("(a) Distribution of access distance", loc="left")
    ax.set_xlim(0, None); ax.grid(alpha=0.25); ax.legend(frameon=False, loc="lower right")
    ax = axes[1]
    for model in ["p-median", "p-center", "MCLP"]:
        g = pareto[pareto.model == model].sort_values("p")
        ax.plot(g["mean"], g["max"], color=MODEL_COLORS[model], lw=0.8, alpha=0.6)
        ax.scatter(g["mean"], g["max"], s=14, color=MODEL_COLORS[model], zorder=3,
                   marker={"p-median": "o", "p-center": "^", "MCLP": "s"}[model], label=model)
        off = {"p-median": (4, 3), "p-center": (4, -9), "MCLP": (-11, 4)}[model]
        for _, r in g[g.p.isin([2, 5, 10, 20])].iterrows():
            ax.annotate(f"{int(r.p)}", (r["mean"], r["max"]), textcoords="offset points", xytext=off,
                        fontsize=6.5, color=MODEL_COLORS[model], fontweight="bold")
    ax.set_xlabel("mean access distance (km)"); ax.set_ylabel("maximum access distance (km)")
    ax.set_title("(b) Efficiency–equity trade-off (labels: p)", loc="left")
    ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, out_dir, name)


def benchmark_bars(bench, out_dir, radius, name="fig7_benchmarks"):
    strategies = ["Random", "Closeness top-p", "Demand top-p", "k-means", "MCLP", "p-center", "p-median"]
    colors = ["#bdc3c7", "#95a5a6", "#d7bde2", "#f5cba7", MODEL_COLORS["MCLP"],
              MODEL_COLORS["p-center"], MODEL_COLORS["p-median"]]
    ps = sorted(bench["p"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    for ax, (col, yl) in zip(axes, [("mean", "mean distance (km)"), ("max", "max distance (km)"),
                                    ("coverage", f"coverage ≤{radius:g} km (%)")]):
        wdt = 0.8 / len(strategies)
        for k, (s, c) in enumerate(zip(strategies, colors)):
            g = bench[bench.strategy == s].set_index("p").reindex(ps)
            y = g[col].values * (100 if col == "coverage" else 1)
            err = g.get(col + "_sd")
            yerr = None if err is None or err.isna().all() else err.values * (100 if col == "coverage" else 1)
            ax.bar(np.arange(len(ps)) + (k - len(strategies) / 2 + 0.5) * wdt, y, wdt, color=c,
                   label=s, yerr=yerr, error_kw=dict(lw=0.6, capsize=1))
        ax.set_xticks(np.arange(len(ps))); ax.set_xticklabels([f"p={p}" for p in ps])
        ax.set_ylabel(yl); ax.grid(axis="y", alpha=0.25)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(h, l, loc="upper center", ncol=7, frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, 1.0))
    save(fig, out_dir, name)


def sensitivity_plots(radius_curves, lscp, regret, labels, net, freq_xy, freq, out_dir,
                      name="fig8_sensitivity"):
    fig = plt.figure(figsize=(7.4, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.1, 0.9])
    ax = fig.add_subplot(gs[0])
    cmap = plt.get_cmap("viridis")
    radii = sorted(radius_curves.keys())
    for k, r in enumerate(radii):
        x, y = radius_curves[r]
        ax.plot(x, np.asarray(y) * 100, color=cmap(k / max(1, len(radii) - 1)), lw=1.3,
                label=f"S = {r:g} km (LSCP: {lscp.get(r, float('nan')):.0f})")
    ax.set_xlabel("number of stations p"); ax.set_ylabel("MCLP coverage (%)")
    ax.set_title("(a) Coverage radius", loc="left"); ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax = fig.add_subplot(gs[1])
    im = ax.imshow(regret, cmap="Reds", vmin=0)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{regret[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if regret[i, j] > regret.max() * 0.6 else "black")
    ax.set_xlabel("evaluated under"); ax.set_ylabel("optimised for")
    ax.set_title("(b) p-median regret (%)", loc="left")
    ax = fig.add_subplot(gs[2])
    map_axes(ax, net, None, north=False)
    ax.set_title("(c) Site stability", loc="left")
    draw_network(ax, net, lw=0.25)
    o = np.argsort(freq)
    sc = ax.scatter(freq_xy[o, 0], freq_xy[o, 1], c=freq[o] * 100, s=12 + 50 * freq[o], cmap="plasma",
                    vmin=0, vmax=100, edgecolors="k", linewidths=0.3, zorder=5)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.06); cb.set_label("% of demand replicates")
    fig.tight_layout()
    save(fig, out_dir, name)


def resilience_plots(outage, disruption, net, crit_loss, crit_iso, stations_xy, out_dir, radius,
                     base_cov=None, name="fig9_resilience"):
    fig = plt.figure(figsize=(7.4, 3.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9])
    ax = fig.add_subplot(gs[0])
    models = list(outage.keys())
    data = [[r["mean_increase_pct"] for r in outage[m]] for m in models]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55)
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(MODEL_COLORS[m]); patch.set_alpha(0.6)
    ax.set_xticks(range(1, len(models) + 1)); ax.set_xticklabels(models)
    ax.set_ylabel("increase of mean distance (%)"); ax.set_title("(a) Single-station outage", loc="left")
    ax.grid(axis="y", alpha=0.25)
    ax = fig.add_subplot(gs[1])
    for m, rows in disruption.items():
        b0 = [] if base_cov is None else [base_cov[m] * 100]
        q = ([0.0] if b0 else []) + [r["fraction"] * 100 for r in rows]
        mean = b0 + [r["coverage_mean"] * 100 for r in rows]
        lo = b0 + [r["coverage_p05"] * 100 for r in rows]
        ax.plot(q, mean, marker="o", ms=3, color=MODEL_COLORS[m], label=m)
        ax.fill_between(q, lo, mean, color=MODEL_COLORS[m], alpha=0.12)
    ax.set_xlabel("road links closed at random (%)"); ax.set_ylabel(f"coverage ≤{radius:g} km (%)")
    ax.set_title("(b) Random link closures", loc="left"); ax.grid(alpha=0.25); ax.legend(frameon=False)
    ax = fig.add_subplot(gs[2])
    map_axes(ax, net, None, north=False); ax.set_title("(c) Critical links (p-median)", loc="left")
    draw_network(ax, net, lw=0.3)
    val = np.maximum(crit_loss, crit_iso) * 100
    idx = np.where(val >= 0.5)[0]
    idx = idx[np.argsort(val[idx])]
    segs = _segments(net)
    lc = LineCollection([segs[i] for i in idx], cmap=_trunc("Reds", 0.35, 1.0), linewidths=3.0)
    lc.set_array(val[idx]); lc.set_clim(0.5, max(1.0, val.max()))
    ax.add_collection(lc)
    draw_stations(ax, stations_xy, color=MODEL_COLORS["p-median"], size=60)
    cb = fig.colorbar(lc, ax=ax, shrink=0.7, pad=0.01); cb.set_label("coverage lost / isolated (% demand)")
    fig.tight_layout()
    save(fig, out_dir, name)


def aed_positions(net, dm, aed, out_dir, p, name="fig10_aed_positions"):
    """AED / RERS positioning points of the focus budget for the three models."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 4.7))
    st = None
    if dm.settlements is not None:
        st = dm.settlements[dm.settlements["included"] & (dm.settlements["pop"] > 0)]
    marker = {"p-median": "*", "p-center": "^", "MCLP": "s"}
    for k, (ax, model) in enumerate(zip(axes, ["p-median", "p-center", "MCLP"])):
        map_axes(ax, net, None, north=(k == 0), scale=(k == 0))
        ax.set_title(f"({'abc'[k]}) {model}, p = {p}", loc="left", fontweight="bold")
        draw_network(ax, net, color="#c9d1d6", lw=0.25)
        if st is not None:
            ax.scatter(st["x"], st["y"], s=1.5 + 70 * np.sqrt(st["pop"] / st["pop"].max()),
                       facecolors="#f5b041", edgecolors="#7e5109", linewidths=0.3, alpha=0.75, zorder=3,
                       label="settlement (2021 pop.)")
        g = aed[aed.MODEL == model]
        ax.scatter(g["X_2100"], g["Y_2100"], s=95 if model == "p-median" else 45, marker=marker[model],
                   c=MODEL_COLORS[model], edgecolors="k", linewidths=0.7, zorder=6, label="AED station")
        for _, r in g.iterrows():
            ax.annotate(f"{int(r.RANK)}", (r.X_2100, r.Y_2100), textcoords="offset points", xytext=(4, 3),
                        fontsize=6.5, fontweight="bold", color="k", zorder=7)
        if k == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.06), frameon=False, fontsize=6.2,
                      handlelength=1.2, markerscale=0.8)
    fig.tight_layout()
    save(fig, out_dir, name)
