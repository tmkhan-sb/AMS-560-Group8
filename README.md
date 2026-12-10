# AMS-560-Group8

A minimal FleetPy setup for the event-aware repositioning experiments.

```
AMS-560-Group8/                           # FleetPy (TUM-VT c813728, pruned; see UPSTREAM.md) plus our experiment code
├── src/                         # FleetPy simulator; our modules sit in src/fleetctrl/{forecast,repositioning}/
├── data/                        # all inputs, flat: networks/ demand/ zones/ vehicles/ fare/ models/ events/ initial_states/
├── Demand_Predictor/            # demand model: training data, data pipeline, training script
├── experiments/
│   ├── configs/                 # small layer files, one home per parameter
│   │   ├── base.yaml            # simulator, network, fixed traffic factor, service rules
│   │   ├── demand/  fleet/  events/  execution/
│   │   └── policy_configs/{repositioning, forecaster, event_verification_controller}/
│   ├── scenarios/               # which layers to combine, and which to vary
│   ├── README.md                # how runs and configs work + plan for integrating the full architecture
│   ├── compose.py               # builds full configs from layers
│   ├── run.py                   # runs a scenario through FleetPy
│   └── tools/add_event_riders.py   # adds events' riders to a request file (from a stream JSON)
├── results/<study>/             # <run>/ outputs, configs/<run>.yaml (composed config + layer hashes)
├── event_processing/            # stream generator, ingestor, contracts.py (zones, fares, data types), llm_backend.py
├── database/                    # synthetic event messages (8,400: half true, half misinformation) + generate_event_database.py
├── UPSTREAM.md                  # what was removed from / changed in upstream FleetPy, and its MIT notice
├── requirements.txt             # Python packages (pinned)
├── environment.yml              # conda: Python 3.10 + OpenMP, then requirements.txt
└── .gitignore
```

## Run

```bash
conda env create -f environment.yml          # or, without conda (macOS: brew install libomp first):
conda activate fresh                         #   python3.10 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python experiments/run.py experiments/scenarios/surge_x2.yaml --dry-run   # show the 6 composed configs
python experiments/run.py experiments/scenarios/surge_x2.yaml             # run them
```

`keep_old: true` (in `configs/execution/sequential.yaml`) skips any run that already has a `final_state.csv` in its results folder.

## Demand model (XGBoost)

The forecaster loads the trained models from `data/models/xgboost/`. They were produced by the code in
`Demand_Predictor/` (originally in chanelfraikin/AMS-560-Project, commit 5c427e8):

| File | What it does |
|---|---|
| `training_data.csv` | 118,813 zone-hours of NYC yellow-taxi pickups, 27 Aug - 30 Sep 2026, 262 TLC zones, with PredictHQ events (1,522 event-hours) |
| `data_pipeline.py` | Builds `training_data.csv`: hourly pickups per zone from the TLC trip records, joined with PredictHQ events (attendance >= 300) |
| `fit_event_uplift.py` | Trains the three XGBoost quantile models (0.1 / 0.5 / 0.9) on quiet zone-hours and fits the additive event-uplift table; writes the models, `metadata.json` and `event_uplift.json` (with the hold-out errors) to `data/models/xgboost/` |
| `demand_predictor.py` | Standalone version of the model class, for quick predictions |

Retrain the models from the committed data:

```bash
python Demand_Predictor/fit_event_uplift.py
```

Rebuilding the training data from scratch needs `pip install duckdb geopandas predicthq` and a PredictHQ
access token (PredictHQ is a licensed data source). The TLC trip files are public and are downloaded automatically:

```bash
export PREDICTHQ_TOKEN=...
python Demand_Predictor/data_pipeline.py
```

## Building a config

A scenario lists layers. `compose.py` merges them in order, and refuses a key that two layers both set,
so no value is overridden silently. A layer can `extends:` a sibling to change a few keys, for example
`surge_reservation_15` = `surge_reservation_5` with `op_repo_timestep: 900`. `_meta.tag` values name the runs.
`${data}` and `${root}` expand to absolute paths.

## Status

- `surge_x2` reproduces surge_policy_comparison X2: configs match the originals parameter for parameter,
  and input data match by hash.
- Event-aware controller, CommittedSurge and GaussianNoiseForecast are ported but not exercised by a scenario yet.
- The LLM link (`op_event_llm_url`) still goes through the old `src/run_system.py`, which is not ported;
  without it the ingestor uses its regex extractor.
- Planned layers not built yet: stream/threat model, event processing (LLM), evaluation (warm-up 00:00–08:00, baseline).
