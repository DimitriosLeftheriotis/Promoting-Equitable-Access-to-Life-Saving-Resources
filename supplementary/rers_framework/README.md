# RERS facility-location framework

Code for the paper *"Promoting Equitable Access to Life-Saving Resources: A GIS-Based Facility
Location Framework for Intelligent Deployment and Optimization of Rural Emergency Response
Stations"* (Nikolouzou, Leftheriotis, Anagnostou, Polenakis; Ionian University).

The pipeline turns road-network GIS layers (nodes + edges shapefiles) into a weighted graph,
builds demand zones and scenarios, solves the p-median, p-center, MCLP and LSCP on network
shortest-path distances, and evaluates accessibility, coverage, equity and resilience.

## Install

```bash
python -m venv .venv && source .venv/bin/activate      # Python >= 3.10 (tested with 3.12)
pip install -r requirements.txt
```

No commercial solver is needed: exact models use HiGHS through `scipy.optimize.milp`.

## Run

```bash
python run_experiments.py      # default data (data/*.zip): road network with residential
                               # streets + ELSTAT 2021 settlement populations
python run_experiments.py --nodes path/nodes.shp --edges path/edges.shp --settlements path/settl.shp --out outputs
python run_experiments.py --settlements none    # network-derived proxy demand only
python run_experiments.py --quick               # reduced test run
```

The full run takes about 90 minutes on one CPU core (peak memory about 3.5 GB); two thirds of
it is the exact certification of the p-median budget sweep.

**Checkpointing.** Every expensive unit (one budget, one radius, one scenario, one model) is
cached in `outputs/cache/`. An interrupted run resumes where it stopped, and each unit uses its
own seeded random stream, so results are identical whether or not the run was interrupted.
**Delete `outputs/cache/` after changing the code, the data or `rers/config.py`**, otherwise
stale results are reused.

## Data and census population

* `data/edges_with_residential.zip`, `data/nodes_with_residential.zip`: OSM roads of Corfu
  (primary, secondary, tertiary, unclassified, residential), EPSG:2100.
* `data/settlements_with_population.zip`: ELSTAT 2021 settlement points of the Regional Unit
  of Corfu with permanent population (field detected automatically).
* `data_v1/`: the earlier network without residential streets (first manuscript version).

Each settlement is snapped to its nearest network node; settlements more than 3 km from the
network (Paxoi, Antipaxoi, Othonoi, Ereikoussa, Mathraki) are excluded and reported in
`results/demand_meta.json`. The population of each settlement is then spread along the
residential streets of its Voronoi cell within 1 km (street-weighted dasymetric mapping) and
becomes the baseline demand; "census points" (no spreading) and the network-derived proxies
are kept as sensitivity surfaces. The settlement file can also be a CSV with `x,y` (EPSG:2100)
or `lon,lat` (WGS84) and a population column.

## AED positioning points (shapefiles)

`outputs/gis/aed_shapefiles/` (EPSG:2100, UTF-8):
* `AED_stations_all.shp` - every optimal station, three models x p = 1..25 (975 points)
* `AED_p10_pmedian.shp`, `AED_p10_pcenter.shp`, `AED_p10_mclp.shp` - focus budget
* `settlements_access_p10.shp` - inhabited settlements with nearest station, road distance
  and travel time under each model
* `README_AED_fields.txt` - field description

## Layout

```
rers/config.py       all parameters (speeds, zone size, radii, budgets, scenario settings)
rers/network.py      shapefile loading, topology repair, graph, Kansky indices, circuity
rers/demand.py       1 km demand zones, demand surfaces, emergency scenarios, census hook
rers/models.py       p-median (vertex substitution, Lagrangian bound, variable fixing,
                     truncated radius MILP),
                     p-center (binary search over set covers), MCLP, LSCP, tie-breaking
rers/metrics.py      accessibility, coverage, backup, Gini, Theil, underserved share
rers/resilience.py   station outage, random link closures, single-link criticality
rers/aed_export.py   AED/RERS positioning points and settlement access as ESRI shapefiles
rers/plotting.py     manuscript figures
run_experiments.py   experiments E1-E9 (see manuscript, Table "Overview of the experiments")
tools/make_tables.py LaTeX table rows generated from outputs/results
```

## Outputs

```
outputs/results/     CSV/JSON for every table and figure
outputs/figures/     fig1 ... fig9 as PDF (vector) and PNG (300 dpi)
outputs/gis/rers_outputs.gpkg   processed network (with link criticality), nodes,
                     demand zones (all scenario weights), and stations for p = 5, 10, 15
outputs/run_log.txt  log of the last run
```

Open the GeoPackage in ArcGIS Pro or QGIS to produce publication maps.

| Manuscript item | Result file |
|---|---|
| Table network / Kansky indices | `network_qa.json`, `network_indices.json` |
| Table demand surfaces | `demand_scenarios.csv`, `demand_spearman.csv` |
| Certification table | `pmedian_certification.csv` |
| Budget curves, comparison table | `budget_sweep.csv`, `centralised_baseline.json` |
| Response time | `response_time.csv` |
| Aggregation check | `aggregation_error.csv` |
| Benchmarks | `benchmarks.csv` |
| Euclidean / travel time | `impedance_sensitivity.csv` |
| Coverage standard, LSCP | `radius_sensitivity.csv` |
| Demand scenarios, regret | `scenario_sweep.csv`, `cross_*_p10.csv`, `scenario_pcenter.csv` |
| Stochastic demand | `stochastic_demand.csv`, `stochastic_selection_frequency.csv` |
| Resilience | `resilience.csv`, `resilience_detail.json` |
| Residents served | `population_access.csv` |
| AED positioning points | `aed_stations.csv`, `gis/aed_shapefiles/` |

Regenerate the LaTeX table rows after a rerun with
`python tools/make_tables.py outputs/results`.

## Main assumptions (edit in `rers/config.py`)

* gap repair tolerance 25 m; giant component retained
* speeds: primary 60, secondary 50, tertiary 40, unclassified 30, residential 25, connector 20 km/h
* demand zones 1 km; candidate sites = junctions (degree >= 3)
* coverage standard 5 km (sensitivity 3, 5, 8, 10 km); budgets p = 1..25; focus p = 10
* census: settlements > 3 km from the network excluded; street-weighted spreading within 1 km
* ageing multiplier 1 + d_core / max d_core; seasonal x3 within 1 km of the island outline
* stochastic demand: 50 log-normal replicates, sigma = 0.5
* random link closures 1, 2, 5, 10 % with 200 replicates
