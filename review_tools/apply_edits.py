import sys
p = sys.argv[1]; t = open(p, encoding="utf-8").read()
R = lambda s: (" " if s.startswith(" ") else "") + r"\textcolor{red}{" + s.lstrip(" ") + "}"
edits = []
def E(old, new): edits.append((old, new))

# ---------------- preamble / comments (not visible, no colour)
E(r"""%	TODO: add the ORCID iDs of A.P. Nikolouzou, D. Leftheriotis and M. Anagnostou                  %
%	(\newcommand{\orcidauthorB}{...} etc.) and append \orcidB{} ... to the names below.            %""",
r"""%	TODO: add the ORCID iD of D. Leftheriotis in \orcidauthorB and re-enable \orcidB{} below      %
%	(an empty ORCID produces a logo with a broken link, so \orcidB{} is commented out for now).    %""")
E("\t\tDimitrios Leftheriotis\\orcidB{},", "\t\tDimitrios Leftheriotis, %\\orcidB{}")
E(r"""\MSC{{90B80,90C10,90B06,05C85,90C90,91B72}
}""", r"""\MSC{90B80; 90C10; 90B06; 05C85; 90C90; 91B72}""")

# ---------------- abstract (shortened to ~200 words, MDPI guideline)
a0 = t.index(r"\abstract{"); a1 = t.index("% NOTE: the abstract now exceeds")
a1 = t.index("\n", a1) + 1
t = t[:a0] + r"""\abstract{""" + R(r"""Rural communities often wait longer for emergency medical assistance because of low population density, geographical isolation, and limited healthcare infrastructure. Placing life-saving resources, such as Automated External Defibrillators (AEDs), first-aid kits, and trauma equipment, within reach of trained volunteers can bridge the interval before professional care arrives. This study presents a GIS-driven, graph-theoretic framework for deploying Rural Emergency Response Stations (RERSs) on rural road networks. Road-network GIS layers and census settlement points are transformed into a weighted, topologically consistent graph with a street-weighted population surface, and three classical facility location models, the p-median, the p-center, and the maximal covering location problem (MCLP), are solved on shortest-path distances, with proven optimality for the p-median budget sweep. Deployments are compared on accessibility, coverage, backup coverage, spatial equity, and resilience to station outages and road closures, and sensitivity analyses vary the budget, coverage standard, demand surface, and travel impedance. Applied to the 1827~km road network of Corfu, Greece, with the 2021 census population as demand, ten p-median stations reduce the mean network distance from 15.0 to 3.2~km and raise the share of residents within 8~minutes of one-way free-flow travel from 41\% to 83\%, whereas planning with Euclidean distances overstates coverage by up to 59 percentage points. The optimal AED positioning points are exported as GIS shapefiles, giving local authorities a transferable decision-support tool.""") + "}\n% NOTE: abstract shortened to about 200 words (MDPI guideline); the previous long version is kept in manuscript_recovered_original.tex.\n" + t[a1:]

# ---------------- introduction / contribution
E(r"""as demand  and release the complete""", r"""as demand""" + R(",") + r""" and release the complete""")

# ---------------- 3.3 SIP abbreviation
E(r"""\item \emph{Settlement-intensity proxy} ($w^{\mathrm{S}}$):""", r"""\item \emph{Settlement-intensity proxy} (""" + R("SIP; ") + r"""$w^{\mathrm{S}}$):""")

# ---------------- 3.4 double bold
E(r"""\textbf{\textbf{Heuristic tie-breaking.}}""", r"""\textbf{Heuristic tie-breaking.}""")

# ---------------- 3.6 Theil convention
E(r"""$T = \sum_i w_i (d_i / \bar{d}) \ln (d_i / \bar{d})$~\cite{Theil1967},""",
  r"""$T = \sum_i w_i (d_i / \bar{d}) \ln (d_i / \bar{d})$~\cite{Theil1967}""" + R(r" (with $0 \ln 0 = 0$ for zones whose representative node hosts a station)") + ",")

# ---------------- 3.6 GIS service-area paragraph
E(r"""Settlement coverage was determined using the Intersect spatial matching option.""",
  R(r"""Each settlement point was assigned to the travel-time ring whose polygon it intersects (spatial join with the Intersect match option); settlements that intersect no polygon are reported as outside the service areas."""))
E(r"""This complementary analysis represents population at the census settlement points rather than through the street-weighted population distribution.""",
  r"""This complementary analysis represents population at the census settlement points rather than through the street-weighted population distribution""" + R(r""", and its 10-, 15-, and 20-min intervals complement the 8- and 15-min thresholds used for the graph-based indicators""") + ".")

# ---------------- 3.7 justification of S = 5 km (re-cites Pons2002, Blackwell2002)
E(r"""and a coverage threshold of $S = 5$~km. Travel-time coverage is evaluated separately using thresholds of 8 and 15~minutes.""",
  r"""and a coverage threshold of $S = 5$~km""" + R(r""", which corresponds to about 6--7~min of free-flow driving (the mean travel time per kilometer of access distance is 1.3--1.4~min for the ten-station deployments) and is therefore consistent with the commonly used 8-minute EMS response benchmark~\cite{Pons2002, Blackwell2002}""") + r""". Travel-time coverage is evaluated separately using thresholds of 8 and 15~minutes.""")

# ---------------- Table 2 and Section 4.1 numbers
E(r"""& \textcolor{blue}{25.5\%} & \textcolor{blue}{33.2\%} & \textcolor{blue}{21.96} & \textcolor{blue}{0.67} \\""",
  r"""& \textcolor{blue}{25.5\%} & \textcolor{blue}{33.2\%} & \textcolor{blue}{21.96} & """ + R("0.66") + r""" \\""")
E(r"""& \textcolor{blue}{78.5\%} & \textcolor{blue}{41.6\%}""", r"""& """ + R(r"78.4\%") + r""" & \textcolor{blue}{41.6\%}""")
E(r"""hold 62.0\% of the residents (78.5\% if every settlement""", r"""hold 62.0\% of the residents (""" + R(r"78.4\%") + r""" if every settlement""")
E(r"""less than road exposure ($\rho = 0.67$)""", r"""less than road exposure ($\rho = """ + R("0.66") + r"""$)""")

# ---------------- Table 4 caption: define gap
E(r"""``Kept'' is the number of the""", R(r"""``Gap'' is $(UB - L^{*})/UB$;""") + r""" ``Kept'' is the number of the""")

# ---------------- 4.2 optimality tolerance
E(r"""All p-median solutions reported for the baseline are therefore proven optimal.""",
  r"""All p-median solutions reported for the baseline are therefore proven optimal""" + R(r""" (to the relative MIP tolerance of $10^{-7}$ stated in Section~\ref{subsec:solution})""") + ".")

# ---------------- 4.3 Perithia TODO resolved
E(r"""% TODO (authors): confirm the locality of this zone (39.765 N, 19.875 E; ELSTAT settlement "Perithia").""",
  r"""% Checked against the GIS export (settlements_access_p10): Perithia, 6 residents (2021), 39.763 N, 19.876 E, 11.83 km from the nearest p-median station.""")

# ---------------- 4.4
E(r"""With census demand the price of the minimax objective is much higher than with the network-derived proxies,""",
  r"""With census demand the price of the minimax objective is much higher than with the network-derived proxies""" + R(r""" (68\%, compared with 9--45\% when both models are optimized and evaluated under the uniform, road-exposure, or settlement-intensity surfaces)""") + ",")
E(r"""up to 21.3~km away, 2.5 times the underserved share""", r"""up to 21.3~km away, """ + R("2.6") + r""" times the underserved share""")

# ---------------- 4.5 isochrones: independent cross-check
E(r"""These findings  highlight the trade-off between population coverage and geographical accessibility across settlements.""",
  R(r"""As an independent check, the settlement-level network travel times computed by the Python framework (settlement layer of the GIS export) place 73.0\%, 76.3\%, and 67.0\% of the settlements and 90.7\%, 89.3\%, and 91.7\% of the residents within 10~min for the p-median, p-center, and MCLP, respectively, and leave 10.0\% of the settlements (0.9\% of the residents) beyond 20~min under the MCLP; all shares agree with Table~\ref{tab:isochrone_coverage} to within 1.2~pp.""") + r""" These findings highlight the trade-off between population coverage and geographical accessibility across settlements.""")

# ---------------- Table 12 header
E(r"""\textbf{No reachable zones}""", R(r"\textbf{Zones Not Coverable}"))

# ---------------- 4.9 stable sites
E(r"""and three others (in the north-west, at Kato Korakiana, and in Kerkyra town) in 38--44\%;""",
  r"""and three others (""" + R(r"""a junction in the north-west, the Kato Korakiana site of Table~\ref{tab:aed}, and a junction in Kerkyra town that differs from site PM10-01""") + r""") in 38--44\%;""")

# ---------------- 5.1 RQ2
E(r"""and even a demand-weighted $k$-means clustering leaves 10--21~pp of coverage unrealized.""",
  r"""and even a demand-weighted $k$-means clustering leaves """ + R(r"13--21~pp of coverage unrealized at $p = 10$ (9--17~pp at $p = 5$)") + ".")

# ---------------- data availability
E(r"""the settlement-level access layer,} and the complete Python""",
  r"""the settlement-level access layer,} """ + R(r"""the ArcGIS travel-time service-area polygons of Figure~\ref{fig:isochrones},""") + r""" and the complete Python""")

# ---------------- abbreviations
E(r"""LSCP & Location set covering problem \\""", r"""LR & """ + R("Lagrangian relaxation") + r""" \\
LSCP & Location set covering problem \\""")
E(r"""OSM & OpenStreetMap \\""", r"""OSM & OpenStreetMap \\
pp & """ + R("Percentage points") + r""" \\""")
E(r"""RERS & Rural Emergency Response Station \\""", r"""RERS & Rural Emergency Response Station \\
RQ & """ + R("Research question") + r""" \\
SIP & """ + R("Settlement-intensity proxy") + r""" \\""")

for old, new in edits:
    n = t.count(old)
    assert n == 1, (n, old[:80])
    t = t.replace(old, new)
open(p, "w", encoding="utf-8").write(t)
print("applied", len(edits) + 1, "edits")
