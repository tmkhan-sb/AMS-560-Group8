# AMS-560-Group8: event-aware taxi repositioning

A FleetPy simulation of a Manhattan taxi fleet that reads posts about events, decides which events to believe and
when to pay for a check, and moves taxis ahead of the crowd. Posts are generated from a list of true events (plus
planted errors and fake events), Gemini reads them, a decision-aware verification controller turns them into
beliefs and commitments, and the Surge Reservation repositioner stages taxis on the forecast those beliefs inform.
This README explains how the code runs and how to reproduce the report's results tables.

## Repository & frozen version

- Repository: FILL IN: GitHub link of this repository
- Frozen version: the tag `report-final` marks the commit behind the report's tables.
  ```bash
  git clone FILL-IN-GITHUB-LINK.git AMS-560-Group8
  cd AMS-560-Group8
  git checkout report-final
  ```
- Simulator: FleetPy (TUM-VT, commit `c813728`), pruned and changed as logged in `UPSTREAM.md` (MIT notice there).

```
AMS-560-Group8/
├── src/                         # FleetPy simulator; our modules: src/fleetctrl/{forecast,repositioning,event_control}/
├── data/                        # inputs: networks/ demand/ zones/ vehicles/ fare/ models/ events/ initial_states/
├── Demand_Predictor/            # demand model: training data, data pipeline, training script
├── event_processing/            # post generator, event ingestor (reads posts with Gemini), database_truth.py
├── database/                    # synthetic event database (true events and misinformation)
├── experiments/
│   ├── configs/                 # small layer files, one home per parameter
│   ├── scenarios/               # one file per experiment: which layers to combine and vary
│   ├── streams/                 # stream JSONs: true events, planted errors, fake events
│   ├── compose.py  run.py       # build one parameter set per run; run them through FleetPy
│   └── tools/                   # compare.py, make_tables.py, add_event_riders.py
├── results/<study>/             # <run>/ outputs; configs/<run>.yaml = parameters + layer hashes (not in git)
├── docs/diagrams/               # architecture sheets (open in a browser)
├── requirements.txt             # pinned Python packages
└── environment.yml              # conda: Python 3.10 + OpenMP, then requirements.txt
```

## Architecture & execution path

**How a run is made.** A scenario file names config layers. `experiments/compose.py` merges them (two layers
setting the same parameter is an error, so nothing is overridden silently), expands the `vary` block into one
parameter set per run, and `experiments/run.py` saves each set with the sha256 of every layer file to
`results/<study>/configs/<run>.yaml` and runs FleetPy on it. Outputs land in `results/<study>/<run>/`.

```
experiments/scenarios/<file>.yaml ─► compose.py ─► run.py ─► FleetPy (src/) ─► results/<study>/<run>/
      layers in experiments/configs/   merge, expand     save configs, simulate   1_user-stats.csv, standard_eval.csv, 4-0_event_*.csv
```

**Inside an event run (Tables T4 and T5)**, every 15 simulated minutes:

```
stream JSON (true events, planted errors, fake events)        experiments/streams/
 ─► posts written for each event                              event_processing/scenario_stream_generator.py
 ─► spam and duplicate filters, Gemini reads the posts,       event_processing/event_ingestor.py, llm_backend.py
    claims merged into a belief per event                     (Gemini settings: experiments/configs/event_processing/llm_gemini.yaml)
 ─► verification controller: check an event when the check   src/fleetctrl/event_control/EventVerificationController.py,
    is worth its $6.25 cost (a trusted source answers from    src/fleetctrl/repositioning/event_aware_policy.py,
    the true events), commit to each event by least expected  optimizer_rt_pricer.py, OptimizerRT.py
    regret, priced with OptimizerRT
 ─► XGBoost forecast plus the believed events × commitment    src/fleetctrl/forecast/XGBoostDemandForecast.py
 ─► Surge Reservation stages taxis on that forecast           src/fleetctrl/repositioning/EventInformedSurgeRepositioning.py,
                                                              ReservedSurgeRepositioning.py
 ─► FleetPy dispatches riders                                 src/
```

The baselines use the same layers without the controller (`ReservedSurgeRepositioning`, `GreedyZoneRepositioning`),
so they read no posts. `docs/diagrams/` has a sheet for each part, and `experiments/README.md` describes the layers
and the event pipeline in detail.

## Environment & dependencies

- Python 3.10 (`environment.yml`); also tested with Python 3.13. Packages are pinned in `requirements.txt`
  (numpy 2.2.6, pandas 2.2.3, SciPy 1.15.2, xgboost 3.2.0, scikit-learn 1.7.2, PyYAML 6.0.2, pyproj 3.7.0).
- Tested on macOS and Linux. A laptop is enough.

```bash
conda env create -f environment.yml && conda activate fresh
# or without conda (macOS: brew install libomp first, for xgboost):
python3.10 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

- **Gemini API key (Tables T4 and T5).** The runs with the controller call Gemini (`gemini-3.5-flash-lite`,
  temperature 0). Get a key at https://aistudio.google.com/apikey and set it in the terminal you run from:
  ```bash
  export GEMINI_API_KEY="your-key"              # macOS / Linux
  $env:GEMINI_API_KEY="your-key"                # Windows PowerShell
  ```
  Never put the key in a file or commit it. Without the key, a run that reads posts stops before it starts; one
  test call at start-up also stops it on a bad key. The runs without the controller need no key.

## Reproduction procedure

All commands run from the repository root. `keep_old: true` skips a run whose folder already has
`final_state.csv`, so delete `results/<study>/<run>/` to rerun it.

### Tables T4 and T5

```bash
export GEMINI_API_KEY="your-key"
python experiments/run.py experiments/scenarios/T4_midtown.yaml                # 3 runs, 15:00-21:00
python experiments/run.py experiments/scenarios/T4_full_information.yaml       # 1 run, no key needed
python experiments/run.py experiments/scenarios/T4_repositioner_ablation.yaml  # 4 runs
python experiments/run.py experiments/scenarios/T5_database_day.yaml           # 3 runs, full day
python experiments/tools/make_tables.py T4 T5 --check
```

| Table | Scenario files | Results folder | Gemini runs |
|---|---|---|---|
| T4 | `T4_midtown.yaml`, `T4_full_information.yaml`, `T4_repositioner_ablation.yaml` | `results/T4/` | the 4 controller runs |
| T5 | `T5_database_day.yaml` | `results/T5/` | the 2 controller runs |

`make_tables.py` prints each table in the report's layout and, with `--check`, compares every value with the
report. Add `--latex results/tables` or `--csv results/tables` to write the tables as files.

`python experiments/tools/compare.py T4_midtown` (or `T5_database_day`) writes every metric of every run, each
against its no-information baseline, to `results/<study>/comparison.csv`.

### Tables T1 to T3

T1 fleet calibration is `experiments/scenarios/T1.yaml` (20% sample; 20, 200, 500 and 1,000 taxis).
T2 reproduces the no-event 10% sample with 400 taxis, scored 08:00-24:00:

```bash
python experiments/tools/make_uniform_fleet.py 400 --rng python
python experiments/run.py experiments/scenarios/T2_baseline.yaml
python experiments/run.py experiments/scenarios/T2.yaml
python experiments/tools/make_tables.py T2 --check --csv results/tables --latex results/tables
python experiments/tools/compare.py T2
```

T2 uses the original historical placement RNG (`--rng python`); the generator's default remains NumPy for
T1. Both placements are uniform, but seed 0 alone does not specify which zones get the extra cars. T2 has
no event riders or event table, no LLM/controller, Gaussian relative noise std 0.2 (seed 0, scale 1), and the
saved median XGBoost model at scale 0.10 (10% sampling, without a calibration multiplier). Both greedy runs
use 15-minute decisions and a 60-minute horizon. Repositioning trips in T2 count whole-day dispatch
instructions, not necessarily completed relocation legs. Wait statistics include served riders only.
Configs and raw results are committed under `results/T2/`; verification/provenance are described there.

T3 (known-event surge) reuses the `surge_x2` layers: 5% Monday sample, 200 taxis, exactly 200 event
pickups during 18:00-18:20 at each venue, with destinations from historical same-origin-zone trips.
Midtown and Flatiron use paired request IDs and arrival times. XGBoost median background counts use
scale 0.10 (5% sample x2); Gaussian event-only oracle uses relative std 0.2, seed 0, scale 1.
Greedy decides every 15 minutes with a 60-minute horizon. Surge Reservation decides every 5 or 15
minutes, with a 90-minute detector, 85% coverage target and 90% fleet staging cap; all parameters stay
in the existing policy layers. No LLM or event verification controller is used.

```bash
python experiments/run.py experiments/scenarios/T3.yaml
python experiments/tools/make_tables.py T3 --check
python experiments/tools/compare.py T3
```

The six rows and raw results are under `results/T3/`. Scoring is by request time, 08:00-24:00, after a
midnight-08:00 warm-up; accepted trips may finish after midnight. Background service in the two
impact hours uses separate [17:00,18:00) and [18:00,19:00) cohorts. Mean wait uses all served
00:00-24:00 requests, including warm-up and event riders; service percentages use 08:00-24:00. `--check` compares all
six displayed metrics with Table T3. The original `surge_x2.yaml` remains available unchanged.

### Demand model (optional)

The forecaster loads the trained models in `data/models/xgboost/`. `python Demand_Predictor/fit_event_uplift.py`
retrains them from the committed `Demand_Predictor/training_data.csv` in about a minute. Rebuilding the training
data itself needs `pip install duckdb geopandas predicthq` and a PredictHQ token (`export PREDICTHQ_TOKEN=...`,
licensed data): `python Demand_Predictor/data_pipeline.py`.

## Verification & ownership

**Checks you can run**

- `make_tables.py --check` compares every printed value with the report. Rows from runs without Gemini must match
  exactly. Gemini at temperature 0 is close to, but not exactly, deterministic, so a Gemini row that differs is
  marked `~` instead of failing.
- Under each table, `make_tables.py` lists every Gemini run's calls and failed posts (posts whose Gemini call
  failed). Failed posts should be 0. Every prompt and answer is in the run's `4-0_event_llm_log.jsonl`.
- `results/<study>/configs/<run>.yaml` holds each run's full parameters and the sha256 of every layer file used,
  so a run can be traced to its exact configuration.

**What we checked.** Every T4 and T5 row without Gemini was rerun from a clean copy of this repository on a
second machine (Linux, Python 3.13) and matched the report exactly.

**Ownership**

| Component | Code | Owner |
|---|---|---|
| Simulation setup, layered configs, run and table tools | `experiments/`, `UPSTREAM.md` | FILL IN |
| Demand model and forecaster | `Demand_Predictor/`, `src/fleetctrl/forecast/` | FILL IN |
| Event database and true events | `database/`, `event_processing/database_truth.py` | FILL IN |
| Post generator and Gemini ingestor | `event_processing/` | FILL IN |
| Verification controller | `src/fleetctrl/event_control/`, `event_aware_policy.py`, `optimizer_rt_pricer.py` | FILL IN |
| OptimizerRT | `src/fleetctrl/repositioning/OptimizerRT.py` | FILL IN |
| Repositioning policies | `src/fleetctrl/repositioning/` (Greedy, Surge Reservation, event-informed) | FILL IN |
| Experiments and report tables | `experiments/scenarios/`, `experiments/tools/make_tables.py` | FILL IN |
