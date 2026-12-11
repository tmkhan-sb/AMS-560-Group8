# AMS-560-Group8: Reliable LLM Event Interpretation for Dynamic Fleet Optimization

Taxi fleets could stage vehicles for crowd surges if they knew about events in advance, but
event information arrives as noisy, sometimes adversarial text. We built a pipeline in the FleetPy
simulator: an ingestor fuses posts into beliefs about each event’s location, end time and size; a
decision-aware controller checks a fact only when a wrong decision, priced with a repositioning
linear program, would cost more than the check; and a surge-reservation repositioner stages
taxis on the resulting forecast.

This README explains how the code runs and how to reproduce each results table (T1–T5) in the report.

## Repository & frozen version

- Repository: https://github.com/tmkhan-sb/AMS-560-Group8
- Frozen version: the tag `report-final` marks the commit behind the report's tables.
  ```bash
  git clone https://github.com/tmkhan-sb/AMS-560-Group8.git
  cd AMS-560-Group8
  git checkout report-final
  ```
- Simulator: FleetPy (TUM-VT, commit `c813728`), pruned and extended. Its MIT license is in `src/LICENSE`.

```
AMS-560-Group8/
├── src/                         # FleetPy simulator; our modules: src/fleetctrl/{forecast,repositioning,event_control}/
├── data/                        # inputs: networks/ demand/ zones/ vehicles/ fare/ models/ events/ initial_states/
├── demand_predictor/            # demand model: training data, data pipeline, training script
├── event_processing/            # post generator, event ingestor (reads posts with Gemini), database_truth.py
├── database/                    # synthetic event database (true events and misinformation)
├── experiments/
│   ├── configs/                 # small layer files, one home per parameter
│   ├── scenarios/               # one file per experiment: which layers to combine and vary
│   ├── streams/                 # stream JSONs: true events, planted errors, fake events
│   ├── compose.py  run.py       # build one parameter set per run; run them through FleetPy
│   └── tools/                   # compare.py, make_tables.py, add_event_riders.py, make_uniform_fleet.py
├── results/                     # one folder per results table, committed to git
│   ├── T1/ … T5/                # <run>/ simulation outputs for each run of that table
│   └── T*/configs/              # <run>.yaml: the run's full parameters + sha256 of every layer file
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

**What the five tables test.** Every table uses this same run path on Monday 2018-11-12 in Manhattan. Each
one adds a part of the system on top of the one before: fleet size, then forecasting, then repositioning for a
known event, then events learned from posts.

| Table | Question | Setup | What changes between runs |
|---|---|---|---|
| T1 | How many taxis does the day need? | 20% sample, no repositioning, no forecast | fleet size: 20, 200, 500, 1,000 |
| T2 | Does a better forecast help repositioning? | 10% sample, 400 taxis, greedy repositioning | forecast: none, noisy oracle, XGBoost |
| T3 | Which repositioner handles a known surge? | 5% sample, 200 taxis, 200 event riders at 18:00–18:20, true event given in advance | repositioner (Greedy, Surge Reservation every 5 or 15 min) and venue (Midtown, Flatiron) |
| T4 | Can the controller learn one event from posts? | one 15,000-person event at Midtown ending 18:00, 15:00–21:00 | event information: none, controller reading posts, perfect information, controller plus a fake-event campaign; also the repositioner |
| T5 | Does it hold up over a whole day of events? | four events from the event database, full day | posts: noisy or with misinformation; with and without the controller |

T1 to T3 use no posts, no Gemini and no controller. In T4 and T5, the baseline runs are the same event runs
without the controller (`ReservedSurgeRepositioning`, `GreedyZoneRepositioning`), so they read no posts. The
controller runs follow the event pipeline below.

**Inside an event run (T4 and T5)**, every 15 simulated minutes:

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

`docs/diagrams/` has a sheet for each part, including the layers and the event pipeline.

## Environment & dependencies

- **Python 3.10** (`environment.yml`); also tested with Python 3.13. Tested on macOS and Linux; a laptop is enough.
- **Packages** are pinned in `requirements.txt`: numpy 2.2.6, pandas 2.2.3, SciPy 1.15.2, xgboost 3.2.0,
  scikit-learn 1.7.2, PyYAML 6.0.2, pyproj 3.7.0, tqdm 4.67.1, psutil 7.2.2, plus ftfy for the event modules.

```bash
conda env create -f environment.yml && conda activate fresh
# or without conda (macOS: brew install libomp first, for xgboost):
python3.10 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

- **Gemini API key (T4 and T5 only).** The controller runs call Gemini (`gemini-3.5-flash-lite`, temperature 0)
  over its REST API, so no extra package is needed. Get a key at https://aistudio.google.com/apikey and set it
  in the terminal you run from:
  ```bash
  export GEMINI_API_KEY="your-key"              # macOS / Linux
  $env:GEMINI_API_KEY="your-key"                # Windows PowerShell
  ```
  Never put the key in a file or commit it. A run that reads posts stops before it starts if the key is missing,
  and one test call at start-up stops it on a bad key. Calls are throttled to stay within Gemini's free-tier
  limit, so these runs take longer. T1 to T3 and every run without the controller need no key.
- **Demand model (optional).** Retraining the forecaster needs nothing extra. Rebuilding its training data also
  needs `pip install -r demand_predictor/requirements.txt` (duckdb, geopandas, predicthq) and a PredictHQ token;
  see Reproduction procedure.

## Reproduction procedure

All commands run from the repository root. Every table's results are committed under `results/T1/` to
`results/T5/`, and a run is skipped when its folder already has `final_state.csv`. So there are two ways to
use this section:

- **Check the committed results:** run only the `make_tables.py` line of a table.
- **Reproduce from scratch:** delete the table's results first (for example `rm -rf results/T1`), then run
  all of its commands.

Run times below are wall-clock for a full batch on an Apple M1 laptop.

### T1: fleet size (about 20 min)

```bash
python experiments/run.py experiments/scenarios/T1.yaml          # 4 runs, full day
python experiments/tools/make_tables.py T1 --check
```

### T2: forecasters under greedy repositioning (about 17 min 25 s)

```bash
python experiments/run.py experiments/scenarios/T2_baseline.yaml # 1 run: no repositioning
python experiments/run.py experiments/scenarios/T2.yaml          # 2 runs: noisy oracle, XGBoost
python experiments/tools/make_tables.py T2 --check
```

### T3: repositioners on a known event surge (about 8 min 49 s)

```bash
python experiments/run.py experiments/scenarios/T3.yaml          # 6 runs: 3 repositioners x 2 venues
python experiments/tools/make_tables.py T3 --check
```

### T4: one event learned from posts (needs `GEMINI_API_KEY`)

```bash
python experiments/run.py experiments/scenarios/T4_midtown.yaml                # 3 runs, 15:00-21:00
python experiments/run.py experiments/scenarios/T4_full_information.yaml       # 1 run, no key needed
python experiments/run.py experiments/scenarios/T4_repositioner_ablation.yaml  # 4 runs
python experiments/tools/make_tables.py T4 --check
```

### T5: a day of database events (needs `GEMINI_API_KEY`)

```bash
python experiments/run.py experiments/scenarios/T5_database_day.yaml           # 3 runs, full day
python experiments/tools/make_tables.py T5 --check
```

### T4 and T5 without a Gemini key

These five runs need no key and reproduce the committed files exactly (delete each run's folder first):

```bash
python experiments/run.py experiments/scenarios/T4_midtown.yaml --only reservation5_share50          # accept_reservation5_share50
python experiments/run.py experiments/scenarios/T4_full_information.yaml                             # accept_reservation5_oracle50
python experiments/run.py experiments/scenarios/T4_repositioner_ablation.yaml --only greedy_share50  # accept_greedy_share50
python experiments/run.py experiments/scenarios/T4_repositioner_ablation.yaml --only reservation15   # accept_reservation15_share50
python experiments/run.py experiments/scenarios/T5_database_day.yaml --only noise_reservation        # noise_reservation5_seed0
```

The other six runs (`informed` in the name) use Gemini, so a rerun can move a few riders.

### Summary

| Table | Scenario files | Results folder | Gemini runs |
|---|---|---|---|
| T1 | `T1.yaml` | `results/T1/` | none |
| T2 | `T2_baseline.yaml`, `T2.yaml` | `results/T2/` | none |
| T3 | `T3.yaml` | `results/T3/` | none |
| T4 | `T4_midtown.yaml`, `T4_full_information.yaml`, `T4_repositioner_ablation.yaml` | `results/T4/` | the 4 controller runs |
| T5 | `T5_database_day.yaml` | `results/T5/` | the 2 controller runs |

`make_tables.py` prints each table in the report's layout; with no table names it prints all five. `--check`
compares every value with the reference values (see Verification). Add `--csv results/tables` or
`--latex results/tables` to write the tables as files. `python experiments/tools/compare.py <scenario>`
(for example `T4_midtown`) writes every metric of every run, each against its baseline, to
`results/<study>/comparison.csv`.

### Demand model (optional)

The forecaster loads the trained models in `data/models/xgboost/`. `python demand_predictor/fit_event_uplift.py`
retrains them from the committed `demand_predictor/training_data.csv` in about a minute. Rebuilding the training
data itself needs the extra packages (see Environment) and a PredictHQ token (`export PREDICTHQ_TOKEN=...`,
licensed data): `python demand_predictor/data_pipeline.py`.

## Verification & ownership

**Checks you can run**

- `make_tables.py --check` compares every printed value with the reference values stored in `make_tables.py`
  (`REPORT`), which match the tables in the report. A value that differs is listed under its table, and the
  command exits with status 1.
- `results/<study>/configs/<run>.yaml` holds each run's full parameters and the sha256 of every layer file used,
  so a run can be traced to its exact configuration.

**What we checked**

- T1, T2 and T3: run on an Apple M1 laptop; the committed results under `results/T1/` to `results/T3/` are those runs.
- T4 and T5: every row without Gemini was rerun from a clean copy of this repository on a second machine
  (Linux, Python 3.13) and matched the report exactly.

**Ownership**

| Component | Code | Owner |
|---|---|---|
| Simulation tuning and setup, layered configs, run | `experiments/configs/`, `experiments/compose.py`, `experiments/run.py` | T.K. |
| Demand model and forecaster | `demand_predictor/`, `src/fleetctrl/forecast/` | C.F. |
| Event database and true events | `database/`, `event_processing/database_truth.py` | C.F. |
| LLM API setup | `event_processing/gemini_llm_client.py`, `llm_backend.py`, `experiments/configs/event_processing/` | T.K., S.Y |
| Generator and ingestor | `event_processing/scenario_stream_generator.py`, `event_stream_generator.py`, `event_ingestor.py` | S.Y. |
| Fleet optimization model and LP implementation | `src/fleetctrl/repositioning/OptimizerRT.py` | R.T. |
| Repositioning policies | `src/fleetctrl/repositioning/` (Greedy, Surge Reservation, event-informed) | T.K. |
| Event controller | `src/fleetctrl/event_control/`, `event_aware_policy.py`, `optimizer_rt_pricer.py` | M.M. |
| Experiments and report tables | `experiments/scenarios/`, `experiments/tools/` | M.M., T.K. |

| Non-code work | Owner |
|---|---|
| Report | R.T., C.F. |
| Review | T.K., M.M., R.T, C.F, S.Y |
