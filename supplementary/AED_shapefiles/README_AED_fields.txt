AED / RERS positioning points - field description
CRS: EPSG:2100 (GGRS87 / Greek Grid); text encoding UTF-8 (.cpg)
Coverage standard: 5 km road distance; focus budget p = 10

AED_ID      station identifier: model code (PM/PC/MC), budget p, rank by residents served
MODEL       optimisation model (p-median, p-center, MCLP)
P           number of stations in the deployment
RANK        rank of the station within the deployment (1 = most residents served)
NODE        index of the junction in the processed road graph
DEGREE      number of road links meeting at the junction
ROADS       road classes of the incident links
X_2100      easting, GGRS87 / Greek Grid (EPSG:2100), m
Y_2100      northing, GGRS87 / Greek Grid (EPSG:2100), m
LON         longitude, WGS84
LAT         latitude, WGS84
SETTL       nearest inhabited settlement (ELSTAT 2021 name)
SETTL_CODE  ELSTAT settlement code (KALCODE) of the nearest settlement
SETTL_M     straight-line distance to that settlement point, m
RES_SERVED  residents (2021 census) for whom this is the nearest station by road
RES_5KM     residents within the coverage standard (road distance) of this station
MEAN_KM     mean road distance (km) of the residents served by this station
MAX_KM      maximum road distance (km) of the residents served by this station
STAB_PCT    share (%) of the 50 stochastic-demand replicates selecting this site (p-median, focus p)

settlements_access: AED_xx = nearest station of model xx (PM p-median, PC p-center, MC MCLP),
KM_xx / MIN_xx = road distance (km) / free-flow travel time (min) to it,
IN5KM_xx = 1 if within the coverage standard.
