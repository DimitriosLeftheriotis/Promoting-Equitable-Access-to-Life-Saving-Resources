"""Central configuration of the RERS facility-location framework.

Every assumption used in the experiments lives here so that it can be
reported in the manuscript and changed in one place.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class Config:
    # ------------------------------------------------------------------ data
    nodes_path: str = "data/nodes_with_residential.zip"     # .zip or .shp
    edges_path: str = "data/edges_with_residential.zip"     # .zip or .shp
    settlements_path: str | None = "data/settlements_with_population.zip"  # census layer
    settlements_pop_field: str = "auto"         # "auto": detect the population column
    settlements_max_snap_m: float = 3000.0      # settlements farther from the network
                                                # (other islands) are excluded
    census_disagg_radius_m: float = 1000.0      # street-weighted (dasymetric) disaggregation:
                                                # a settlement's population is spread along the
                                                # residential streets of its Voronoi cell within
                                                # this radius (point snapping if there are none)
    out_dir: str = "outputs"
    crs_epsg: int = 2100                        # GGRS87 / Greek Grid

    # ------------------------------------------------- network pre-processing
    endpoint_snap_m: float = 0.5                # edge end -> node matching tolerance
    gap_repair_m: float = 25.0                  # dangle-to-fragment connector tolerance
    speeds_kmh: dict = field(default_factory=lambda: {
        "primary": 60.0, "secondary": 50.0, "tertiary": 40.0,
        "unclassified": 30.0, "residential": 25.0, "connector": 20.0})

    # ------------------------------------------------------- demand model
    zone_size_m: float = 1000.0                 # demand-zone grid resolution
    kde_bandwidth_m: float = 1000.0             # settlement-intensity proxy bandwidth
    urban_core_lonlat: tuple = (19.9217, 39.6243)   # Kerkyra town (WGS84)
    hull_ratio: float = 0.08                    # concave hull used as island outline proxy
    coastal_band_m: float = 1000.0              # zones this close to the outline = coastal
    ageing_beta: float = 1.0                    # remote-ageing multiplier 1 + beta * d/dmax
    seasonal_gamma: float = 2.0                 # coastal multiplier 1 + gamma (summer)
    mc_replicates: int = 50                     # stochastic demand replicates
    mc_sigma: float = 0.5                       # log-normal noise of stochastic demand

    # ------------------------------------------------------- optimisation
    coverage_radius_km: float = 5.0             # baseline MCLP / coverage standard
    coverage_radii_km: tuple = (3.0, 5.0, 8.0, 10.0)
    time_thresholds_min: tuple = (8.0, 15.0)
    p_values: tuple = tuple(range(1, 26))       # infrastructure budgets (full sweep)
    p_scenario: tuple = (5, 10, 15, 20)         # budgets used for scenario sweeps
    p_focus: int = 10                           # budget used for detailed comparison
    n_starts: int = 6                           # multi-start interchange
    lagrangian_iters: int = 3000
    milp_time_limit: float = 900.0

    # ---------------------------------------------------- benchmarks / resilience
    random_baseline_draws: int = 200
    disruption_fractions: tuple = (0.01, 0.02, 0.05, 0.10)
    disruption_reps: int = 200
    seed: int = 2026

    def as_dict(self) -> dict:
        return asdict(self)
