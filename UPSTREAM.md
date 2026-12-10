# Upstream base

This folder started as a fresh clone of TUM-VT/FleetPy:

- Repository: https://github.com/TUM-VT/FleetPy
- Commit: `c813728` ("Merge pull request #57 from TUM-VT/dev/merge_to_master"), release 1.1.0 (2025-12-18)
- License: MIT (notice reproduced at the end of this file)

FleetPy's top-level folder is AMS-560-Group8 itself (`src/`, `data/`, `results/` sit next to `event_processing/`). Upstream git history was dropped to save 673 MB. Everything removed from or changed in upstream is logged below,
with the reason, so it can be restored from the commit above.

## Removed

| Round | Removed | Reason |
|---|---|---|
| 1 | `FleetPy_gym.py`, `RL_test.py`, `src/RLBatchOfferSimulation.py` (+ its `init_modules` entry) | Reinforcement-learning wrapper; experiments use `ImmediateDecisionsSimulation` |
| 1 | `ScenarioCreatorGUI.py`, `src/scenario_gui/` | GUI config builder; replaced by layered YAML configs |
| 1 | `replay_pyplot.py`, `src/ReplayFromResult.py` | Post-run route animation; experiments run with replay and route output off |
| 1 | `zip_study.py` | Study packaging tool; not part of running or analyzing experiments |
| 2 | `src/BatchOfferSimulation.py`, `src/BrokerSimulation.py` | Batch-offer and multi-operator broker simulation modes; experiments use `ImmediateDecisionsSimulation` |
| 2 | `src/coupling/` (MATSim/Eqasim, SUMO) | External traffic simulator links; we use FleetPy's travel-time matrix |
| 2 | `src/ptctrl/`, `src/routing/pt/`, `src/broker/PTBroker*.py`, `src/evaluation/intermodal.py`, `data/pt/` | Public-transport / intermodal stack; experiments are taxi-only |
| 2 | `src/routing/road/*` except `NetworkBase.py`, `NetworkTTMatrix.py`; `src/routing/NetworkBasicWithStoreOnlineMatrixCpp.py` | Alternative routers; travel-time tables are precomputed and read by `NetworkTTMatrix` |
| 2 | Matching registry entries in `src/misc/init_modules.py` | Keep the registry consistent with the files present |
| 3 | `src/preprocessing/` | Builds inputs from raw OSM/GTFS/SUMO data; Manhattan inputs are already built |
| 3 | `src/python_plots/`, `src/result_analysis/`, `src/evaluation/{temporal,tutorial_analysis}.py`, `src/misc/{plotting,gis,sobol,safe_pathname}.py` | Plotting/analysis extras; replaced by our metrics and dashboards (realtime plot flag must stay 0) |
| 3 | `src/demand/SoDTravelerModels.py` (+ registry entry), `data/demand/SoD_demand/` | Stop-on-demand requests; experiments use `BasicRequest` |
| 4 | Fleet controllers other than `PoolingIRSOnly` (BrokerAndExchange, PoolingIRSBatchOptimization, RPP, RidePoolingBatch*, SemiOnDemand, SoDZonal); `pooling/batch/`; `pooling/immediate/singleVehicleDARP.py`; `rideparcelpooling/` | Experiments use `PoolingIRSOnly` with immediate insertion |
| 4 | `charging/Threshold.py`, `fleetsizing/{TimeBased,UtilizationBased}FS.py`, `pricing/{TimeBased,UtilizationBased}DP.py`, `src/infra/ChargingInfrastructure.py` | Strategies not used; base classes kept because `FleetControlBase` imports them |
| 4 | `reservation/` except `ReservationBase.py`, `RollingHorizon.py` | FleetPy advance bookings are not used; `RollingHorizon` is `PoolingIRSOnly`'s default |
| 4 | Upstream `forecast/*` except `ForecastZoneSystemBase.py`; upstream `repositioning/*` except `RepositioningBase.py` | Replaced by our forecasters and repositioning policies |
| 4 | 37 matching registry entries in `src/misc/init_modules.py` | Keep the registry consistent with the files present |
| 5 | `studies/*` (case studies, paper applications, SUMO coupling, module tests, example study) | Our experiments live in `experiments/`, results in `results/`; module tests covered removed modules |
| 5 | `data/*` except `data/vehicles/single_user_vehtype.csv` | Example/other-city inputs; Manhattan inputs were added in a flat layout (see below) |
| 5 | `README.md`, `changelog.md`, `Input_Parameters.md`, `environment.yml`, `CITATION.cff` | Replaced by project-level docs and environment; upstream docs describe removed modules |
| 6 | `src/fleetctrl/{charging,pricing,fleetsizing}/` (strategy base classes) and their loaders in `init_modules.py` | Optional strategies never configured; `FleetControlBase` now sets them to `None` and raises if a config asks for one |
| 7 | `__init__.py` (FleetPy root) | Nothing imports FleetPy as a package |
| 8 | `src/__init__.py` | Empty; once AMS-560-Group8's own `src/` became `event_processing/`, nothing else named `src` is on the import path |
| 7 | All request classes in `src/demand/TravelerModels.py` except `RequestBase`, `BasicRequest` (+ registry entries); `SlaveDemand` in `src/demand/demand.py` | Experiments use `BasicRequest`; slave/parcel/intermodal/decision requests served removed modes |
| 7 | `src/evaluation/multipleboardingpoints_eval.py` | Only applies with boarding-point infrastructure; it returned nothing for our runs |
| 8 | `run_scenarios.py`, `.gitignore` | FleetPy's CSV runner, replaced by `experiments/run.py`; upstream ignore rules named removed folders (AMS-560-Group8 has its own `.gitignore`) |

## Changed

| File | Change | Why |
|---|---|---|
| `src/FleetSimulationBase.py` | `run()` returns early if the simulation already started | `keep_old=True` returns from `__init__` before plot/vehicle attributes exist |
| `src/fleetctrl/PoolingIRSOnly.py` | Calls `repo.prepare_booking_plan(...)` before assigning a booked plan, when the strategy defines it | Lets our repositioning strategies release optional repositioning waypoints once a rider books |
| `src/fleetctrl/FleetControlBase.py` | Charging, dynamic pricing and dynamic fleet sizing are always `None`; setting `op_charging_method`, `op_dyn_pricing_method` or `op_dyn_fs_method` raises `NotImplementedError` | Their strategy folders were removed (round 6) |
| `src/FleetSimulationBase.py` | Broker loading accepts only the default `BrokerBasic`; MobiTopp/MATSim demand raises `NotImplementedError` | PT brokers and `SlaveDemand` were removed (rounds 2 and 7) |
| `src/evaluation/standard.py` | No multiple-boarding-point metrics | Module removed (round 7) |
| `src/misc/init_modules.py` | Registry entries for our forecasters and repositioning strategies | So configs can select them by name |
| `experiments/` (ours) | Config layers, scenarios, `compose.py`, `run.py` | Replaces `run_scenarios.py` and per-study CSV configs |
| `src/misc/globals.py`, `src/FleetSimulationBase.py` | Output folder and initial-state lookup are `results/<study>/<scenario>/` instead of `studies/<study>/results/<scenario>/` | Results live in `results/`; no `studies/` folder |
| `data/` | Flat layout: `networks/` (nodes, edges, crs.info, tt/distance tables, traffic factor), `demand/` (request CSVs), `zones/` (general_information + node_zone_info), plus `vehicles/`, `fare/`, `models/`, `events/`, `initial_states/` | One network, zone system and demand set, so no `<name>/matched/<network>/` or `base/`, `ff/tables/` levels |
| `src/misc/globals.py` `get_directory_dict` | Network, demand and zone folders no longer include `network_name`, `demand_name`, `zone_system_name` (now labels; `zone_system_name` still switches zones on) | Flat data layout |
| `src/routing/road/NetworkTTMatrix.py` | Reads `crs.info`, `nodes.csv`, `edges.csv` directly from the network folder; travel-time/distance tables from compressed `nn_fastest_*.npz` (array `table`), falling back to `.npy` | Flat data layout; the uncompressed tables (148 MB each) exceed GitHub's 100 MB file limit |
| `src/infra/Zoning.py` | `general_information.csv` is read from the same folder as `node_zone_info.csv`; zone system name comes from `zone_system_name` | Flat data layout |

## Added (ours)

`src/fleetctrl/forecast/`: ZoneForecastAdapter (shared base; replaced DummyZoneForecast and its persistence model), GaussianNoiseForecast, XGBoostDemandForecast, XGBoostGaussianEventForecast and their model files.
`src/fleetctrl/repositioning/`: GreedyZone, ResponsiveZone, ReservedSurge, CommittedSurge, EventAware and their policy files.

## Data moved out of AMS-560-Group8/data (ours)

- `contracts.Zones` is now built from the FleetPy zone system (`general_information.csv` for TLC IDs and names; each zone's `is_centroid` node in `node_zone_info.csv`, located via `nodes.csv`, for centroids). It has 63 zones instead of 66 (Marble Hill, Randalls Island and Roosevelt Island dropped), and centroids are network nodes rather than TLC polygon centroids.
- Fares: `data/fare/fare.csv` (`taxi_zone`, `fare`), read with `contracts.load_fares()` by `EventAwareRepositioning`. Values equal the old `fare.npy`.
- Removed `AMS-560-Group8/data/processed/` (`zones.csv`, `fare.npy`, unused `cost_matrix.npy`) and `CostModel.from_processed`.

## FleetPy license (MIT)

```
MIT License

Copyright (c) 2021 TUM-VT

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
