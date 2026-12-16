<p align="center">
  <a href="https://geophilo.com/planx_sdk/"><img src="https://geophilo.com/assets/sdk_icons/planx_sdk.svg" width="140" height="140" alt="PlanX SDK logo"></a>
</p>

# PlanX SDK

[![PyPI version](https://img.shields.io/pypi/v/planx-sdk.svg)](https://pypi.org/project/planx-sdk/)
[![Python versions](https://img.shields.io/pypi/pyversions/planx-sdk.svg)](https://pypi.org/project/planx-sdk/)
[![Pipeline](https://gitlab.com/geophilo1/planx_sdk/badges/main/pipeline.svg)](https://gitlab.com/geophilo1/planx_sdk/-/pipelines)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://gitlab.com/geophilo1/planx_sdk/-/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20753169.svg)](https://doi.org/10.5281/zenodo.20753169)
[![Downloads](https://static.pepy.tech/badge/planx-sdk/month)](https://pepy.tech/project/planx-sdk)

**Urban planning analytics as plain Python functions: accessibility (2SFCA, 15-minute city), space syntax, multi-criteria siting, spatial statistics and hazard screening on NumPy arrays, with the engines of the PlanX QGIS plugin and no GIS stack to install.**

<p align="center"><img src="https://gitlab.com/geophilo1/planx_sdk/-/raw/main/docs/assets/hero.svg" width="820" alt="Three maps of one synthetic 3.6 km town computed with planx-sdk on street-network distances: street segments coloured by directed space syntax integration, highest on two diagonal avenues; GP accessibility per 10,000 residents from the enhanced two-step floating catchment area around six clinics; and a 15-minute city score showing the share of five amenity categories within 1.2 km. A river crossed by five bridges splits the town."></p>

*One synthetic town, three planx-sdk analyses: space syntax integration, E2SFCA clinic access and the 15-minute city score ([source](https://gitlab.com/geophilo1/planx_sdk/-/blob/main/docs/assets/make_assets.py)).*

## Why PlanX SDK?

- **No GIS stack to install.** The only runtime dependencies are NumPy and SciPy: no QGIS,
  GDAL or Qt. It runs in notebooks, web back-ends, containers and CI jobs.
- **One package for the planning workflow.** Network routing and centrality, accessibility
  (2SFCA, E2SFCA, gravity, Huff, 15-minute city), space syntax, multi-criteria decisions (AHP,
  TOPSIS, VIKOR, PROMETHEE), facility location (maximal covering, p-median), spatial statistics
  (Getis-Ord Gi\*, Moran's I, GWR) and seismic, flood and heat screening.
- **The PlanX QGIS plugin, scriptable.** `planx.engine` holds the 44 engine modules of the
  plugin without the QGIS layer, including a directed segment-end space syntax engine normalised
  after Hillier, Yang and Turner (2012).
- **Tested and typed.** 671 tests and 91 % branch coverage (pytest-cov). CI runs the tests on
  Python 3.9, 3.11 and 3.13, plus ruff and mypy. The package ships `py.typed`.
- **Fast on a laptop.** E2SFCA for 5,000 origins and 500 facilities runs in 70 ms and
  Getis-Ord Gi\* on 10,000 points in 0.2 s (AMD Ryzen 5 4600H, Python 3.12, NumPy 2.5).
- **Citable.** Zenodo DOI and `CITATION.cff`. Tagged releases are built and uploaded by GitLab
  CI through PyPI Trusted Publishing, with PEP 740 attestations.

## Installation

```bash
pip install planx-sdk
```

| Extra | Adds | Needed for |
| :--- | :--- | :--- |
| `planx-sdk[ml]` | scikit-learn, statsmodels | the machine-learning forecasting back-ends in `planx.geostats` |
| `planx-sdk[dev]` | pytest, pytest-cov, ruff, mypy, pre-commit | running the tests and linters |

Pure Python with no compiled extensions of its own; supports Python 3.9 to 3.13.

## Quickstart

```python
import numpy as np
from planx.spatial import enhanced_2sfca
from planx.suitability import ahp_weights, topsis_method

# Accessibility: 3 neighbourhoods -> 2 clinics (distances in metres), 1500 m catchment
dists = np.array([[350.0, 1200.0], [800.0, 450.0], [1500.0, 2000.0]])
access = enhanced_2sfca(dists, supply=np.array([120.0, 250.0]),
                        demand=np.array([1200.0, 3400.0, 1800.0]), cutoff=1500.0)
print("E2SFCA:", access.round(4))

# MCDA: AHP weights for 3 criteria, then TOPSIS ranking of 3 candidate sites
w, cr = ahp_weights([[1, 3, 5], [1/3, 1, 2], [1/5, 1/2, 1]])
sites = np.array([[0.8, 120.0, 3.0], [0.6, 80.0, 1.0], [0.9, 200.0, 4.0]])  # access, cost, noise
scores, ranks = topsis_method(sites, w, benefit_criteria=np.array([True, False, False]))
print("AHP weights:", w.round(3), "CR:", round(cr, 3))
print("TOPSIS ranks:", ranks)
```

```text
E2SFCA: [0.0731 0.0731 0.0188]
AHP weights: [0.648 0.23  0.122] CR: 0.003
TOPSIS ranks: [1 3 2]
```

The [manual](https://geophilo.com/planx_sdk/) has a runnable example with real output for every
module: Getis-Ord hot spots, maximal covering siting, seismic Monte Carlo, Spacemate, BPR
congestion, the 15-minute city score and the legacy and directed space syntax engines.

## What you can do

- **Accessibility and networks** (`planx.spatial`): `enhanced_2sfca`, `three_step_2sfca`,
  `gravity_accessibility`, `huff_gravity_model`, `calculate_15m_city_score`, `many_to_many`,
  `brandes_betweenness`, `spatial_equity_gini`.
- **Space syntax** (`planx.engine`): `graphs.build_segment_graph`,
  `syntax.segment_angular_analysis` (default `engine="directed"`, NAIN = NC^1.2 / (TD + 2) after
  Hillier, Yang & Turner 2012; `engine="legacy"` is deprecated),
  `syntax.intelligibility_synergy`; integration (NAIN), choice (NACH) and intelligibility.
- **Spatial statistics** (`planx.geostats`): `calculate_getis_ord`, `calculate_global_moran`,
  `calculate_local_moran`, `calculate_gwr`, `fit_spatial_lag_model`, `create_knn_weights`,
  `idw_to_grid`, `kriging_to_grid`.
- **Decisions and siting** (`planx.suitability`): `ahp_weights`, `entropy_weights`,
  `critic_weights`, `topsis_method`, `vikor_method`, `promethee_ii_method`, `greedy_mclp`,
  `greedy_p_median`, `greedy_lscp`.
- **Hazards and resilience** (`planx.resilience`, `planx.engine`): `simulate_seismic_debris`,
  `gmpe.predict`, `fragility.damage_probabilities`, `impact.casualties`,
  `liquefaction.zhu_probability`, `pluvial_flood_susceptibility`, `social_vulnerability_index`,
  `multi_hazard_composite`.
- **Transport** (`planx.mobility`, `planx.engine`): `bpr_link_performance_function`,
  `frank_wolfe_user_equilibrium`, `furness_matrix_balancing`, `assignment.equilibrium`,
  `ptal.accessibility_index`.
- **Urban form and climate** (`planx.urban_morphology`, `planx.urban_physics`,
  `planx.engine`): `spacemate_density_matrix`, `frontal_area_index_canopy`,
  `compute_3d_sky_view_factor`, `landscape.metrics`, `costdistance.cost_distance`.
- **Reporting helpers** (`planx.quality`): `array_summary`, `weighted_quantile`,
  `gini_coefficient`, `classify_values`, `bootstrap_mean_ci`, `pareto_front`.

The hazard engines carry published coefficients (ASB2014 ground motion, Hazus 6.1 fragility,
casualty and shelter tables) and are screening tools: the Hazus design levels are mapped onto
Turkish regulation years without local calibration.

## Documentation

- **Manual:** [geophilo.com/planx_sdk](https://geophilo.com/planx_sdk/), with installation,
  a page per module (runnable example, real output, key formulas with sources) and the
  reference manual of the 69 PlanX QGIS tools whose engines `planx.engine` ports.
- **All Geophilo SDKs:** [geophilo.com/sdk-dashboard](https://geophilo.com/sdk-dashboard/).
- **Changelog:** [CHANGELOG.md](https://gitlab.com/geophilo1/planx_sdk/-/blob/main/CHANGELOG.md).

| Module | What it covers |
| :--- | :--- |
| `planx.spatial` | Routing, centrality, accessibility, 15-minute city, equity |
| `planx.geostats` | Hot spots, autocorrelation, GWR, spatial regression, interpolation, weights |
| `planx.suitability` | MCDA weights and ranking, facility location |
| `planx.resilience` | Seismic, flood, heat, wildfire, social vulnerability, multi-hazard priorities |
| `planx.urban_morphology` | Spacemate density, fractal dimension, block porosity |
| `planx.urban_physics` | Frontal area, roughness, albedo cooling, wind, sky view factor |
| `planx.mobility` | BPR delay, Frank-Wolfe equilibrium, gravity OD, Furness balancing |
| `planx.climate`, `planx.cellular_automata` | Canopy carbon, green roofs, growth automata, Markov transitions |
| `planx.realestate`, `planx.generative` | Hedonic prices, value uplift, parcel subdivision, solar envelopes |
| `planx.quality` | Weighted statistics, classification, bootstrap intervals, Pareto screening |
| `planx.engine` | The PlanX QGIS plugin engines: 2SFCA, assignment, PTAL, space syntax, seismic chain, landscape metrics |

## Related packages

- [routematrix](https://pypi.org/project/routematrix/): travel-time and distance matrices from
  OSRM, Valhalla, GraphHopper or openrouteservice as NumPy arrays (NaN for unreachable pairs),
  ready to pass as `dists` to `enhanced_2sfca` and `calculate_15m_city_score`.
- [spacematrix](https://pypi.org/project/spacematrix/): FSI, GSI, OSR and L from lot, block and
  district geometries; `spacemate_density_matrix` turns an FSI and GSI pair into a typology.
- [facloc](https://pypi.org/project/facloc/): p-median, p-center, set covering and capacitated
  location-allocation for the siting problems that `planx.suitability` solves greedily.
- [urban-mcp](https://pypi.org/project/urban-mcp/): an MCP server for urban planning whose
  accessibility, decision and seismic tools call planx-sdk.

## Citation

If you use PlanX SDK in research, please cite the Zenodo record
([10.5281/zenodo.20753169](https://doi.org/10.5281/zenodo.20753169)); `CITATION.cff` holds the
same metadata.

```text
@software{planx_sdk_2026,
  author    = {Emino{\u{g}}lu, Yusuf},
  title     = {{PlanX SDK: Headless Spatial Analytics, Spatial Statistics, and Urban Resilience Engine}},
  year      = {2026},
  publisher = {Zenodo},
  version   = {2.31.0},
  doi       = {10.5281/zenodo.20753169},
  url       = {https://gitlab.com/geophilo1/planx_sdk}
}
```

## License

MIT. See [LICENSE](https://gitlab.com/geophilo1/planx_sdk/-/blob/main/LICENSE).
