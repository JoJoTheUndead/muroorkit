# MuroorKit — quality audit

Generated 2026-12-24 by an audit script that imports every module in `muroorkit/` (101 modules, excluding `__init__.py`), checks module docstrings via AST, counts top-level functions defined in each module (AST, cross-checked at runtime with `inspect`), and checks export from `muroorkit/__init__.py` (both the `from . import ...` list and `__all__`, parsed statically before submodule imports could mask a missing export). Audit only — no code was changed.

## Summary

- Package version: `0.2.0`; total lines across modules: 75,259 (excluding `__init__.py`).
- Modules audited: **101**; imported successfully: **101/101**.
- Modules with a module docstring: **100/101** — missing: `cli`.
- Modules exported in `__init__` (import list and `__all__`): **100/101** — not exported: `cli`.
- Top-level functions defined: **1,970** (1,139 public, 831 private); classes: 0.
- Functions without a docstring: 737 (82 public, 655 private) across 101 modules.
- Modules defining their own `__all__`: 73/101.

## Issues found

1. No import failures — all 101 modules import cleanly, and the package itself imports cleanly.
2. **Missing module docstring** — `muroorkit/cli.py` starts directly with imports; it is the only module without one.
3. **Not exported in `__init__`** — `cli` is in neither the `from . import ...` list nor `__all__`. This looks intentional: `cli` is the command-line entry point (`main()`), normally not part of the library surface — but it does mean `import muroorkit; muroorkit.cli` fails until something imports `muroorkit.cli` explicitly.
4. No phantom exports — every name in `__init__`'s import list / `__all__` (100 modules + `__version__`) corresponds to a real module file, and the import list and `__all__` agree with each other.
5. **Undocumented public functions** — 82 of 1,139 public functions have no docstring (plus 655 private helpers, which matters less). Most affected: `demand` (8/8), `saudi` (7/9), `safety` (6/6), `curb` (5/6), `flow` (5/9).
6. **No module-level `__all__`** in 28 modules (`access`, `airport`, `cli`, `counts`, `curb`, `demand`, `desert`, `environment`, `flow`, `hajj`, `incidents`, `io_counts`, `mosque`, `pedestrian`, `planning`, `report`, `resilience`, `roundabout`, `safety`, `saudi`, `school`, `signals`, `simulate`, `streets`, `transit`, `uturn`, `validate`, `warrants`), while the other 73 define one — inconsistent public-surface convention; `from muroorkit.<mod> import *` would leak imported names in those modules.
7. **Duplicate public function names across modules** (not a bug since each lives in its own module namespace, but a confusion risk in docs/search): `capital_recovery_factor` in `economics`, `mining_transport`, `uturn2`; `gate_lanes_needed` in `defence_logistics`, `ports`; `lifecycle_cost` in `economics`, `uturn2`; `percentile_speed` in `surveys`, `warrants`; `stopping_distance_m` in `children_safety`, `weather_ops`.
8. **Runtime function count differs from defined count** in `surveys` (32 defined, 33 at runtime), `urban_design` (15 defined, 16 at runtime) — explained by module-level aliases (`estimate_stated_preference_logit = estimate_binary_logit` in `surveys`, `majlis_neighbourhood_catchment = neighbourhood_centre_catchment` in `urban_design`), not by missing definitions.
9. **Size spread** — smallest modules: `airport` (9 lines, 2 functions), `desert` (10 lines, 2 functions), `counts` (11 lines, 3 functions), `access` (14 lines, 3 functions), `resilience` (15 lines, 3 functions); largest: `education_transport` (1,866 lines, 38 functions), `children_safety` (1,704 lines, 44 functions), `surveying_roads` (1,663 lines, 39 functions), `structures_traffic` (1,535 lines, 29 functions), `disability_access` (1,528 lines, 30 functions). The very small early modules (e.g. `airport`, `desert`, `counts`) are thin compared with the later ones — worth checking they are not stubs.
10. **Empty/stub modules:** none — every module defines at least one function.

## Per-module table

| Module | Lines | Imports | Docstring | Functions (public/private) | Public fns w/o docstring | Module `__all__` | Exported in `__init__` |
|---|---:|:---:|:---:|---:|---:|:---:|:---:|
| `muroorkit.access` | 14 | ok | yes | 3 (3/0) | 2 | **NO** | yes |
| `muroorkit.agriculture_transport` | 1,398 | ok | yes | 32 (23/9) | 0 | yes | yes |
| `muroorkit.air_quality` | 668 | ok | yes | 14 (10/4) | 0 | yes | yes |
| `muroorkit.airport` | 9 | ok | yes | 2 (2/0) | 2 | **NO** | yes |
| `muroorkit.av` | 972 | ok | yes | 19 (10/9) | 0 | yes | yes |
| `muroorkit.aviation_landside` | 718 | ok | yes | 16 (8/8) | 0 | yes | yes |
| `muroorkit.behaviour` | 1,092 | ok | yes | 35 (15/20) | 0 | yes | yes |
| `muroorkit.bridges_traffic` | 908 | ok | yes | 27 (18/9) | 0 | yes | yes |
| `muroorkit.children_safety` | 1,704 | ok | yes | 44 (27/17) | 0 | yes | yes |
| `muroorkit.cities_saudi` | 807 | ok | yes | 19 (9/10) | 0 | yes | yes |
| `muroorkit.cli` | 47 | ok | **NO** | 1 (1/0) | 1 | **NO** | **NO** |
| `muroorkit.climate_roads` | 747 | ok | yes | 20 (15/5) | 0 | yes | yes |
| `muroorkit.construction_traffic` | 1,102 | ok | yes | 31 (19/12) | 0 | yes | yes |
| `muroorkit.counts` | 11 | ok | yes | 3 (3/0) | 2 | **NO** | yes |
| `muroorkit.curb` | 21 | ok | yes | 6 (6/0) | 5 | **NO** | yes |
| `muroorkit.data_quality` | 1,018 | ok | yes | 30 (18/12) | 0 | yes | yes |
| `muroorkit.defence_logistics` | 871 | ok | yes | 30 (22/8) | 0 | yes | yes |
| `muroorkit.demand` | 39 | ok | yes | 8 (8/0) | 8 | **NO** | yes |
| `muroorkit.desert` | 10 | ok | yes | 2 (2/0) | 2 | **NO** | yes |
| `muroorkit.disability_access` | 1,528 | ok | yes | 30 (17/13) | 0 | yes | yes |
| `muroorkit.drainage_roads` | 1,223 | ok | yes | 26 (13/13) | 0 | yes | yes |
| `muroorkit.earthworks` | 1,033 | ok | yes | 20 (10/10) | 0 | yes | yes |
| `muroorkit.economics` | 719 | ok | yes | 26 (17/9) | 0 | yes | yes |
| `muroorkit.education_transport` | 1,866 | ok | yes | 38 (24/14) | 0 | yes | yes |
| `muroorkit.elderly_access` | 1,496 | ok | yes | 30 (18/12) | 0 | yes | yes |
| `muroorkit.emergency_ops` | 673 | ok | yes | 16 (10/6) | 0 | yes | yes |
| `muroorkit.emissions` | 356 | ok | yes | 12 (9/3) | 0 | yes | yes |
| `muroorkit.energy_transport` | 995 | ok | yes | 19 (9/10) | 0 | yes | yes |
| `muroorkit.environment` | 22 | ok | yes | 4 (4/0) | 3 | **NO** | yes |
| `muroorkit.film_events` | 1,003 | ok | yes | 21 (5/16) | 0 | yes | yes |
| `muroorkit.finance_transport` | 577 | ok | yes | 14 (6/8) | 0 | yes | yes |
| `muroorkit.flow` | 30 | ok | yes | 9 (9/0) | 5 | **NO** | yes |
| `muroorkit.freight` | 635 | ok | yes | 28 (20/8) | 0 | yes | yes |
| `muroorkit.future_mobility` | 1,297 | ok | yes | 20 (5/15) | 0 | yes | yes |
| `muroorkit.geometry` | 733 | ok | yes | 34 (25/9) | 0 | yes | yes |
| `muroorkit.geotech_roads` | 1,282 | ok | yes | 24 (12/12) | 0 | yes | yes |
| `muroorkit.gis_tools` | 843 | ok | yes | 38 (24/14) | 0 | yes | yes |
| `muroorkit.goods_movement` | 738 | ok | yes | 21 (12/9) | 0 | yes | yes |
| `muroorkit.hajj` | 34 | ok | yes | 9 (9/0) | 5 | **NO** | yes |
| `muroorkit.hajj2` | 1,077 | ok | yes | 18 (6/12) | 0 | yes | yes |
| `muroorkit.health_transport` | 1,470 | ok | yes | 46 (30/16) | 0 | yes | yes |
| `muroorkit.heat2` | 1,362 | ok | yes | 25 (16/9) | 0 | yes | yes |
| `muroorkit.heritage` | 1,239 | ok | yes | 24 (9/15) | 0 | yes | yes |
| `muroorkit.hydraulics_roads` | 1,254 | ok | yes | 25 (11/14) | 0 | yes | yes |
| `muroorkit.incidents` | 25 | ok | yes | 3 (3/0) | 1 | **NO** | yes |
| `muroorkit.io_counts` | 25 | ok | yes | 3 (3/0) | 1 | **NO** | yes |
| `muroorkit.its` | 751 | ok | yes | 23 (16/7) | 0 | yes | yes |
| `muroorkit.landuse` | 1,056 | ok | yes | 33 (26/7) | 0 | yes | yes |
| `muroorkit.lighting` | 939 | ok | yes | 20 (9/11) | 0 | yes | yes |
| `muroorkit.logistics_city` | 816 | ok | yes | 24 (16/8) | 0 | yes | yes |
| `muroorkit.maintenance` | 955 | ok | yes | 27 (16/11) | 0 | yes | yes |
| `muroorkit.materials_roads` | 1,123 | ok | yes | 26 (11/15) | 0 | yes | yes |
| `muroorkit.metro` | 633 | ok | yes | 16 (10/6) | 0 | yes | yes |
| `muroorkit.micromobility` | 498 | ok | yes | 12 (9/3) | 0 | yes | yes |
| `muroorkit.mining_transport` | 901 | ok | yes | 22 (11/11) | 0 | yes | yes |
| `muroorkit.ml_traffic` | 927 | ok | yes | 32 (18/14) | 0 | yes | yes |
| `muroorkit.mosque` | 38 | ok | yes | 7 (7/0) | 4 | **NO** | yes |
| `muroorkit.mosque2` | 1,049 | ok | yes | 18 (5/13) | 0 | yes | yes |
| `muroorkit.network` | 720 | ok | yes | 31 (15/16) | 0 | yes | yes |
| `muroorkit.night_transport` | 1,085 | ok | yes | 25 (13/12) | 0 | yes | yes |
| `muroorkit.noise` | 1,289 | ok | yes | 29 (10/19) | 0 | yes | yes |
| `muroorkit.optimization` | 1,267 | ok | yes | 39 (15/24) | 0 | yes | yes |
| `muroorkit.parking_deep` | 1,026 | ok | yes | 21 (10/11) | 0 | yes | yes |
| `muroorkit.pavement` | 668 | ok | yes | 26 (17/9) | 0 | yes | yes |
| `muroorkit.pedestrian` | 29 | ok | yes | 5 (5/0) | 1 | **NO** | yes |
| `muroorkit.planning` | 24 | ok | yes | 5 (5/0) | 2 | **NO** | yes |
| `muroorkit.ports` | 820 | ok | yes | 24 (13/11) | 0 | yes | yes |
| `muroorkit.project_mgmt` | 790 | ok | yes | 17 (6/11) | 0 | yes | yes |
| `muroorkit.public_realm` | 1,028 | ok | yes | 20 (10/10) | 0 | yes | yes |
| `muroorkit.rail_freight` | 991 | ok | yes | 17 (8/9) | 0 | yes | yes |
| `muroorkit.religious_travel` | 1,136 | ok | yes | 18 (6/12) | 0 | yes | yes |
| `muroorkit.report` | 36 | ok | yes | 3 (3/0) | 1 | **NO** | yes |
| `muroorkit.resilience` | 15 | ok | yes | 3 (3/0) | 2 | **NO** | yes |
| `muroorkit.risk` | 1,292 | ok | yes | 51 (31/20) | 0 | yes | yes |
| `muroorkit.roundabout` | 19 | ok | yes | 3 (3/0) | 2 | **NO** | yes |
| `muroorkit.safety` | 24 | ok | yes | 6 (6/0) | 6 | **NO** | yes |
| `muroorkit.saudi` | 55 | ok | yes | 9 (9/0) | 7 | **NO** | yes |
| `muroorkit.school` | 17 | ok | yes | 2 (2/0) | 2 | **NO** | yes |
| `muroorkit.signage` | 1,118 | ok | yes | 31 (8/23) | 0 | yes | yes |
| `muroorkit.signals` | 34 | ok | yes | 7 (7/0) | 3 | **NO** | yes |
| `muroorkit.simulate` | 39 | ok | yes | 2 (2/0) | 2 | **NO** | yes |
| `muroorkit.simulation2` | 899 | ok | yes | 26 (16/10) | 0 | yes | yes |
| `muroorkit.space_transport` | 1,105 | ok | yes | 23 (6/17) | 0 | yes | yes |
| `muroorkit.sports_events` | 1,113 | ok | yes | 20 (6/14) | 0 | yes | yes |
| `muroorkit.standards` | 1,042 | ok | yes | 30 (18/12) | 0 | yes | yes |
| `muroorkit.streets` | 29 | ok | yes | 5 (5/0) | 2 | **NO** | yes |
| `muroorkit.structures_traffic` | 1,535 | ok | yes | 29 (15/14) | 0 | yes | yes |
| `muroorkit.surveying_roads` | 1,663 | ok | yes | 39 (25/14) | 0 | yes | yes |
| `muroorkit.surveys` | 1,125 | ok | yes | 32 (15/17) | 0 | yes | yes |
| `muroorkit.tourism` | 820 | ok | yes | 16 (6/10) | 0 | yes | yes |
| `muroorkit.transit` | 24 | ok | yes | 6 (6/0) | 5 | **NO** | yes |
| `muroorkit.tunnels` | 1,160 | ok | yes | 23 (16/7) | 0 | yes | yes |
| `muroorkit.urban_design` | 873 | ok | yes | 15 (7/8) | 0 | yes | yes |
| `muroorkit.uturn` | 74 | ok | yes | 9 (9/0) | 1 | **NO** | yes |
| `muroorkit.uturn2` | 894 | ok | yes | 30 (24/6) | 0 | yes | yes |
| `muroorkit.validate` | 18 | ok | yes | 5 (5/0) | 3 | **NO** | yes |
| `muroorkit.viz_data` | 1,127 | ok | yes | 23 (12/11) | 0 | yes | yes |
| `muroorkit.warrants` | 27 | ok | yes | 5 (5/0) | 2 | **NO** | yes |
| `muroorkit.water_transport` | 986 | ok | yes | 22 (9/13) | 0 | yes | yes |
| `muroorkit.weather_ops` | 829 | ok | yes | 17 (12/5) | 0 | yes | yes |
| `muroorkit.weekend_travel` | 1,017 | ok | yes | 16 (6/10) | 0 | yes | yes |

Notes: function counts are top-level `def`s in the file (AST); runtime counts via `inspect` match except for the two alias cases noted above. "Exported" means present in both the `from . import ...` list and `__all__` in `muroorkit/__init__.py`.
