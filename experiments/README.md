# Experiments: how runs and configs work, and how to integrate the full architecture

Part 1 explains the current setup (what reproduces X2 today). Part 2 lists what has to change to run the
full event-aware architecture: event database → event generator → event processing (LLM) → verification
controller → surge repositioner → FleetPy → metrics.

---

## Part 1 — The current setup

### The flow

```
experiments/configs/   (small layer files)  ─┐
                                              ├─► compose.py ──► one full parameter set per run ──► run.py ──► FleetPy ──► results/<study>/<run>/
experiments/scenarios/ (experiment design)  ──┘   merge, check, expand                            save config, simulate
```

FleetPy needs one flat dictionary of about 80 parameters per simulation. Instead of copying that dictionary
between experiments, we keep it in small **layers**. Each layer covers one aspect of the experiment, and a
**scenario** says which layers to combine.

### Running

```bash
python experiments/run.py experiments/scenarios/surge_x2.yaml --dry-run              # print the composed configs, run nothing
python experiments/run.py experiments/scenarios/surge_x2.yaml                        # run all combinations
python experiments/run.py experiments/scenarios/surge_x2.yaml --only midtown_reservation5   # runs whose name contains the text
```

Outputs go to `results/<study>/<run>/`. The exact parameters of each run, plus a sha256 hash of every layer
file used, go to `results/<study>/configs/<run>.yaml`.

### Config layers (`experiments/configs/`)

Every FleetPy parameter has exactly **one home**: one layer.

| Layer folder | Holds | X2 uses |
|---|---|---|
| `base.yaml` | The world: simulator, road network, fixed traffic factor, day length and time step, seed, operator and request type, wait and detour limits, fares | everything shared |
| `demand/` | Which day is simulated (`demand_name`) and the forecaster's calendar date | `monday_2018-11-12` |
| `events/` | The rider file (`rq_file`: the day's background sample with event riders merged in), plus the true event riders the oracle forecaster sees | `midtown_1800_200`, `flatiron_1800_200` |
| `fleet/` | Fleet size, vehicle type, starting positions | `fleet200_uniform` |
| `policy_configs/forecaster/` | Demand forecaster and its settings | `xgboost_gaussian_event_x2` |
| `policy_configs/repositioning/` | Repositioning policy and its settings | `greedy_15`, `surge_reservation_5`, `surge_reservation_15` |
| `policy_configs/event_verification_controller/` | Event-aware controller settings | not used yet |
| `execution/` | Parallelism, logging, `keep_old`. These must never change results. | `sequential` |

Inside a layer:

- `_meta: {tag: ...}` gives the short label used in run names. It is never passed to FleetPy.
- `extends: <sibling>` inherits a sibling file from the same folder and changes only some keys. For example,
  `surge_reservation_15` is `surge_reservation_5` with `op_repo_timestep: 900`.
- `${data}` and `${root}` expand to the absolute paths of `data/` and the AMS-560-Group8 folder.

### Scenarios (`experiments/scenarios/`)

A scenario is the experiment design:

```yaml
study: surge_x2                 # results/surge_x2/
layers: [base, demand/..., fleet/..., policy_configs/forecaster/...]   # shared by every run
vary:                           # one run per combination (3 x 2 = 6); the first key is the outer loop
  repositioning: [policy_configs/repositioning/greedy_15, ...]
  events: [events/midtown_1800_200, events/flatiron_1800_200]
name: "{demand}_{sample}_{fleet}_{events}_{repositioning}_seed{random_seed}_{forecaster}"   # filled from tags and parameters
execution: execution/sequential
```

A new experiment is usually a new scenario file that reuses existing layers.

### `compose.py`

1. Loads each layer, follows its `extends` chain, and fills in the placeholders.
2. Merges the layers. If two different layers set the same key, it **raises an error** instead of letting one
   silently win.
3. Expands `vary` into one parameter set per combination and fills the name template.
4. Records provenance: the sha256 hash of every layer file used.

### `run.py`

1. Asks `compose.py` for the runs, filtered by `--only`.
2. Writes each run's parameters and provenance to `results/<study>/configs/`.
3. Runs FleetPy on each one, one after another, or in a process pool if `n_parallel_sim > 1`.

With `keep_old: true`, FleetPy skips a run that already has `final_state.csv` in its results folder. Move or
delete old results to rerun a simulation.

---

## Part 2 — Integrating the full architecture

### Where each component stands

| Diagram component | Code today | Status |
|---|---|---|
| Test runner | `experiments/` (scenarios + `run.py`) | Works. Needs stream, LLM and evaluation layers. |
| Event truth database | `database/messages_input.csv`, `messages_ground_truth.csv`, `generate_event_database.py` | Data only; nothing reads it yet |
| Event generator | `event_processing/event_stream_generator.py` | Works, but makes its own truth from a scenario JSON (in-memory) |
| Event processing and management (+ LLM processor) | `event_processing/event_ingestor.py`, `llm_backend.py`, `run_remote.py` | Works with the regex/mock extractor. **LLM link fixed (D.1):** `op_event_llm_backend` + `op_event_llm_url`, no `run_system.py` needed |
| XGBoost forecaster | `src/fleetctrl/forecast/XGBoostDemandForecast.py` | Works; supports what-if event tables |
| Event-aware verification controller (+ OptimizerRT) | `src/fleetctrl/event_control/EventVerificationController.py` (helper: ingestor, beliefs, verify, logging), `src/fleetctrl/repositioning/event_aware_policy.py` (controller), `optimizer_rt_pricer.py` (regret pricing), `EventInformedSurgeRepositioning.py` (feeds the surge repositioner), `EventAwareRepositioning.py` (comparison: controller moves taxis) | **Done (B).** Informs the surge repositioner through the forecaster; see "Verification controller integration" below |
| Surge repositioner | `src/fleetctrl/repositioning/ReservedSurgeRepositioning.py` | Works, unchanged; with `EventInformedSurgeRepositioning` its forecast includes the controller's believed events |
| FleetPy simulator | `src/` | Works |
| Metrics vs baseline | `standard_eval.csv` per run; dashboards in the original repo | No evaluation layer or comparison script in AMS-560-Group8 yet |

### Verification controller integration (done)

**Data flow, one way.** Each controller step (`op_event_timestep`, default 900 s):

```
reports up to now -> ingestor (regex or LLM) -> beliefs per event (exists, location, end time, size)
  -> controller: filters (size < 200 ignored; size > capacity capped, rejected only if existence is weak;
                 social-only belief capped at 0.55)
              -> verify an attribute or existence when its value of information > check cost ($6.25),
                 answered by the trusted source (the generator's truth), then re-plan
              -> commitment w in {0, 1/4, 1/2, 1} by minimum expected regret, priced with OptimizerRT
                 (events more than 90 min ahead are deferred)
              -> stop-tracking flag for dropped / over events (sent to the ingestor)
  -> forecaster.set_events([{start_time, location_id, expected_attendance = magnitude * w}])
  -> ReservedSurgeRepositioning plans on get_trip_departure_forecasts() (every op_repo_timestep) -> FleetPy
```

The helper is `src/fleetctrl/event_control/EventVerificationController.py` (`controller_step`); the
repositioning methods below only call it. Nothing flows back from the surge repositioner to the controller. OptimizerRT stays inside the controller: it
prices regret (what-if plans for each belief and its alternatives); its vehicle moves are not dispatched.

**Repositioning methods**

| Method (layer) | What moves the taxis | Use |
|---|---|---|
| `ReservedSurgeRepositioning` (`surge_reservation_5`) | Surge Reservation, no event information | baseline |
| `EventInformedSurgeRepositioning` (`event_informed_surge_5`) | Surge Reservation on the controller-informed forecast | **the full system (default)** |
| `EventInformedGreedyRepositioning` (`event_informed_greedy_15`) | Greedy on the controller-informed forecast | comparison |
| `EventAwareRepositioning` (`event_aware_15`) | the controller's own OptimizerRT plan | comparison (old setup) |

All need `policy_configs/forecaster/xgboost_event` (or `_x2`): `XGBoostDemandForecast`, no event oracle.

**Layers**

- `policy_configs/event_verification_controller/decision_aware.yaml`: `op_event_*` only (policy, commit rule,
  pricer, `op_event_pricer_slots: all | peak`, check cost, controller step, module dir).
- `stream/*.yaml`: the threat model, `op_event_scenario_path` to a JSON in `experiments/streams/`
  (events, `error_spec`, fake events). Same riders (`events/` layer) across streams, so only the information changes.
- LLM: add `op_event_llm_backend: colab | ollama | vllm | claude` and `op_event_llm_url` (and optionally
  `op_event_llm_model`, `op_event_llm_usage`) to an `event_processing/` layer. One test call is made at
  start-up, so a dead link fails before the run.

**Run**

```bash
python experiments/run.py experiments/scenarios/event_integration_quick.yaml   # 15:00-21:00, 4 runs
python experiments/run.py experiments/scenarios/event_integration.yaml         # full day
```

**Outputs** (per run, besides FleetPy's): `4-0_event_beliefs.csv` (belief, stakes, commitment per event and
step), `4-0_event_signals.csv` (verify / accept / drop / stop-tracking), `4-0_event_handoff.csv` (desired demand
per zone), `4-0_event_forecast_table.csv` (the event table handed to the forecaster), `4-0_event_decisions.csv`.

**Still open:** C (`database_truth.py`: database -> stream JSON), E (evaluation layer and comparison script),
and running the LLM backends end to end.

### Midtown event test with the 50% taxi rule

One 15,000-attendee event at Midtown Center (TLC zone 161) ending at 18:00. Event riders = attendance x 0.5
(taxi share) x 0.05 (demand sample) = 375 expected, 383 drawn, departing uniformly over the hour after the end.
The forecaster uses the same rule, so injected riders and forecast agree.

**What was added**
- `XGBoostDemandForecast`: `op_forecast_event_model: uplift (default) | taxi_share`, with
  `op_forecast_event_taxi_share` (0.5), `op_forecast_event_duration_h` (2.0), `op_forecast_event_departure_min` (60).
  `uplift` behaves exactly as before.
- `tools/add_event_riders.py`: `--taxi-share` and `--departure-min` (default output unchanged).
- Data: `data/demand/2018-11-12_sample_5_1_midtown_share50.csv` (+ `_riders.csv`), `data/events/midtown_share50/true_event.csv`.
  The demand file is regenerated byte for byte with:
  `python experiments/tools/add_event_riders.py --event experiments/streams/midtown_1800_accept.json --taxi-share 0.5 --event-scale 0.05 --departure-min 60 --out-suffix midtown_share50`
- Layers: `base_1500_2100`, `events/midtown_1800_share50`, `forecaster/xgboost_event_share50` (+ `_oracle`),
  `stream/midtown_accept`, `stream/midtown_adversarial` (adds a fake MSG campaign, zone 186, 18:15).
- Scenario: `scenarios/event_share50_quick.yaml` (15:00-21:00, 200 vehicles).

**Run** (the four reported runs)

```bash
python experiments/run.py experiments/scenarios/event_share50_quick.yaml --only accept_reservation5_share50     # no event info
python experiments/run.py experiments/scenarios/event_share50_quick.yaml --only accept_informed5_share50        # controller
python experiments/run.py experiments/scenarios/event_share50_quick.yaml --only accept_reservation5_oracle50    # full info
python experiments/run.py experiments/scenarios/event_share50_quick.yaml --only adversarial_informed5_share50   # controller + fake event
```

Baselines and the LLM, same event and data:

```bash
python experiments/run.py experiments/scenarios/event_share50_greedy.yaml    # greedy_15, without and with the controller
python experiments/run.py experiments/scenarios/event_share50_surge15.yaml   # surge_reservation_15, without and with the controller
export GEMINI_API_KEY=<key>                                                   # never in a file
python experiments/run.py experiments/scenarios/event_share50_llm.yaml       # the 6 controller runs with Gemini reading the posts
```

Results table (served event riders and other riders, waits in zone 161 from 18:00 to 19:00, verifications, fake
event accepted or rejected, and each informed run minus the same repositioner without event info). The quick, greedy
and surge15 scenarios share the study `event_share50_quick`, so one command covers all their runs:

```bash
python experiments/tools/compare.py event_share50_quick   # writes results/event_share50_quick/comparison.csv
python experiments/tools/compare.py event_share50_llm     # the Gemini runs
```

The settings are in `evaluation/midtown_share50.yaml`. The reported midtown numbers (event riders served: 27.2% no
event info, 54.0% controller, 54.3% full info, 51.7% controller with the fake event) are the
`event_riders_served_%` column.

`event_processing/llm_gemini.yaml` sets `op_event_llm_backend: gemini` (new in `llm_backend.make_backend`: Gemini's
OpenAI-compatible endpoint, key from `GEMINI_API_KEY`). Only runs with the controller read posts, so only those are repeated with the LLM.

### Verification policy comparison (which facts to check)

Compares how the controller chooses what to verify, on the midtown event with misleading reports: the real event's
posts carry the database day's misinformation (wrong location, inflated crowd size, contradictory end times) and a
fake Madison Square Garden campaign is added (`stream/midtown_hard`). Surge Reservation every 5 minutes, informed by
the controller; every policy has the same budget (1 check per step, 6 in all) at $6.25 per check. Seeds change the
posts only; the riders are the same as in the midtown test.

| Policy layer (`policy_configs/event_verification_controller/`) | Tag | What it verifies |
|---|---|---|
| `none` | noverify | nothing: plans on the posts alone |
| `generic` | generic | facts in a fixed rotation |
| `confidence` | confidence | the least certain fact |
| `decision_aware` | decision_aware | a fact or the event's existence, when the check is worth its cost |
| `decision_aware_noexists` | noexists | decision_aware without existence checks (`op_event_verify_exists: false`) |

```bash
python experiments/run.py experiments/scenarios/event_policy_references.yaml    # no event info and full info (2 short runs)
python experiments/run.py experiments/scenarios/event_policy_comparison.yaml    # 5 policies x seeds 0-9 (about 25-45 min each)
python experiments/run.py experiments/scenarios/event_policy_comparison.yaml --only _seed0   # one seed
python experiments/tools/compare.py event_policy_comparison                    # per run -> results/event_policy_comparison/comparison.csv
python experiments/tools/policy_table.py                                        # mean and SE over seeds, gain over noverify
                                                                                # with a paired t-test, share of the full-info gain
```

Reported: seeds 0 and 1. More seeds: add `--only _seed2` etc.; `policy_table.py` uses every finished seed.

### Steps C, D and E: what was built (database events, LLM layers, comparison)

**C. Database truth.** `event_processing/database_truth.py` reads the `true` rows of
`database/messages_ground_truth.csv`, keeps one row per event, and selects one event per TLC zone (its largest,
so nothing overlaps at one place; venues sharing a zone count as one), at most 20,000 people, then the 4 largest
(known problem 1). Times go onto 2018-11-12 with an optional `--offset-h` (problem 2), and each event keeps its
own `event_duration_h` (problem 3). It writes `experiments/streams/db_day_noise.json` and
`db_day_adversarial.json` (same events, they differ only in `error_spec`) and `data/events/db_day/true_event.csv`.
The database's messages are not replayed; the generator writes the posts.
The controller's generator is `event_processing/scenario_stream_generator.py` (S = G(E, error_spec, seed) for the
events of a stream JSON); `event_processing/event_stream_generator.py` is the live storyline generator used by
`run.py --llm-provider gemini`.

| Event | Zone | Venue | Ends | Length | People |
|---|---|---|---|---|---|
| EVT_00605 | 142 | Lincoln Center | 12:00 | 2.0 h | 5,500 |
| EVT_01562 | 161 | Radio City Music Hall | 12:15 | 3.0 h | 6,000 |
| EVT_00729 | 246 | Javits Center | 13:00 | 2.0 h | 20,000 |
| EVT_00425 | 186 | Madison Square Garden | 14:15 | 2.5 h | 20,000 |

- Noise only: `text/medium/single`, `author/medium/duplicated` (garbled text, duplicated posts).
- Adversarial: the same noise plus `location/large/single`, `magnitude/large/spam`, `end_time/medium/contradictory`.
- Each event's posts cover the 3 hours before its own end (`"stream_window": "before_end"` in the JSON).
- Per-event durations: the controller uses each event's own length by zone and hands the end time to the
  forecaster, so the taxi-share rule is keyed on the true end.
- Riders: `add_event_riders.py --event experiments/streams/db_day_noise.json --base 2018-11-12_sample_5_1.csv
  --event-scale 0.05 --taxi-share 0.5 --out-suffix db_day` gives 1,275 riders (`events/database_day`).
- Layers: `stream/noise_only`, `stream/adversarial`, `events/database_day`.

**D. LLM layers.** `event_processing/regex` (no LLM) and `event_processing/llm_gemini` (Gemini on top of the
regex reader; key from `export GEMINI_API_KEY=...`, never a file). `op_event_ingestor_config` keeps its one home
in the controller layer. Every prompt and answer is written to `4-0_event_llm_log.jsonl` in the run folder, with
counts in `4-0_event_llm.csv`; temperature is 0. Repeated seeds: `seed/stream0`, `stream1`, `stream2`
(`op_event_stream_seed`, new report streams for the same events).

**E. Scenario and comparison.** `experiments/scenarios/event_integration_db.yaml` is the README scenario with the
database layers: [surge_reservation_5, event_informed_surge_5] x [noise_only, adversarial] x [regex, llm_gemini],
full day. The forecaster is `xgboost_event_share50` (the same taxi-share rule as the injected riders).
`evaluation/database_day` holds the warm-up (00:00-08:00 excluded), the event window and zones, and the
baseline. `experiments/tools/compare.py event_integration_db` writes `results/event_integration_db/comparison.csv`:
served riders, event riders, event-zone requests and wait times, empty repositioning km, verification spend,
misinformation accepted or rejected, and LLM calls, each against the baseline.

```bash
python event_processing/database_truth.py          # only to rebuild the streams (already included)
python experiments/run.py experiments/scenarios/event_integration_db.yaml --only regex
export GEMINI_API_KEY=...
python experiments/run.py experiments/scenarios/event_integration_db.yaml --only gemini
python experiments/tools/compare.py event_integration_db
```

### A. Forecaster: drop the hybrid, use `XGBoostDemandForecast`

`XGBoostGaussianEventForecast` (the hybrid) gets its event demand from the **true** event riders plus noise.
That is an oracle: in the integrated system, event demand must come only from what the controller believes.

1. Add `policy_configs/forecaster/xgboost_event.yaml`:
   ```yaml
   _meta: {tag: xgb}
   op_fc_type: XGBoostDemandForecast
   op_temporal_resolution: 900
   op_weight_on_fc: 1.0
   op_forecast_model_path: ${data}/models/xgboost
   op_forecast_quantile: median
   op_forecast_scale: 0.05            # = demand sample fraction (5%). Use 0.1 to keep the X2 calibration.
   op_forecast_event_scale: 0.05      # event part; match the --event-scale used to add event riders
   op_forecast_dest_smoothing: 1.0
   op_forecast_seed: 0
   ```
   Leave out `op_forecast_events_path`: the controller fills the event table at run time with `set_events()`.
2. Remove `op_forecast_event_requests_path` from the `events/` layers. Only the hybrid reads it.
3. Keep the hybrid layers only as an **oracle upper bound** ("what if the controller knew the truth").

### B. Controller feeds the surge repositioner

Today `EventAwareRepositioning` is itself a repositioning method. Each step it reads beliefs, runs the
controller, and dispatches the OptimizerRT plan's vehicle moves directly. In the diagram, the controller
produces an *informed zone repositioning command*, and the surge repositioner moves the fleet.

The cleanest connection reuses the forecaster interface the surge repositioner already reads:

```
each repositioning step (sim_time):
  1. feed the ingestor the reports timestamped up to now               (as EventAwareRepositioning does)
  2. plan, signals, log = controller.run_step(state, link)               (verify / accept / drop; OptimizerRT inside)
  3. accepted = events with status != dropped, each with its commit weight (cfg.commit(exists))
  4. forecaster.set_events([{start_time: end_time - event_duration,
                             location_id: TLC zone,
                             expected_attendance: magnitude * commit weight}, ...])
  5. ReservedSurgeRepositioning.determine_and_create_repositioning_plans(sim_time)
     -> get_trip_departure_forecasts() now includes the believed events, so surge detection and staging react to them
```

OptimizerRT stays inside the controller. It prices regret (what-if plans for each belief and its
alternatives), but its vehicle moves are no longer dispatched.

Code changes:

1. **Split out the controller.** Move the event setup and per-step logic from `EventAwareRepositioning.py`
   into a reusable helper, e.g. `src/fleetctrl/event_control/EventVerificationController.py`. That logic
   covers importing the event modules, building the generator, ingestor and `_ReaderAdapter`, the
   `run_step` call, logging (`4-0_event_*.csv`) and verification spending.
2. **Add `EventInformedSurgeRepositioning(ReservedSurgeRepositioning)`** in `src/fleetctrl/repositioning/`.
   Its `__init__` builds the helper; its `determine_and_create_repositioning_plans` does steps 1–5 above.
   Keep `EventAwareRepositioning` as the "controller moves vehicles" variant for comparison.
3. **Register it** in `src/misc/init_modules.py` (`rm_dict[...]`), with its `INPUT_PARAMETERS_...` listing the
   `op_event_*` keys.
4. **Check the timing.** The model's event uplift is keyed on the event **start** hour (offsets −1..+4 h).
   Beliefs carry the **end** time, and the adapter converts with `event_duration_h` (default 2 h). Check this
   against the database's true durations, or carry start-time beliefs.

Config changes:

- `policy_configs/event_verification_controller/decision_aware.yaml` loses all `op_repo_*` keys (they belong to
  repositioning) and keeps only `op_event_*`: policy, optimizer, budget, check cost, module dir.
- Add `policy_configs/repositioning/event_informed_surge_5.yaml` that `extends: surge_reservation_5` and sets
  `op_repo_method: EventInformedSurgeRepositioning`.
- Every forecaster used with it must be `XGBoostDemandForecast` (the controller needs the what-if API).

### C. Event truth database: the generator draws its truth from it

**Decision:** the database supplies the *ground truth* (which events exist, where, when, how big). The event
generator (`event_stream_generator.py`) writes the report stream from that truth, so noise and
misinformation are experiment settings (`error_spec`), not fixed text. The database's own messages are not
replayed into the ingestor.

`database/messages_ground_truth.csv` holds, per message: `event_id`, `label` (true / misinformation),
`tlc_zone_id`, `true_start_time`, `true_end_time`, `true_magnitude`, and the claimed values. The
`label == true` rows give the true events. Read the known problems below before using it: in its current
form it is not one coherent day of events.

Steps:

1. **Database → truth table.** Write `event_processing/database_truth.py`. It reads the `true` rows, keeps
   one row per event (`event_id`, `event_type`, `tlc_zone_id`, start, end, magnitude), and **selects** the
   events for an experiment (see problem 1). It writes a stream JSON in the format `EventAwareRepositioning`
   and `add_event_riders.py` already read:
   ```json
   {"events": [{"event_id": "EVT_00247", "event_type": "hockey game", "location": 186,
                "end_time": "2018-11-12 14:30", "magnitude": 11000, "event_duration_h": 3.5}],
    "error_spec": "location:single:large", "seed": 0, "stream_hours": 3}
   ```
   It maps times onto the simulated day (problem 2) and carries each event's own `event_duration_h` (problem 3).
2. **Generator reads that truth.** `EventAwareRepositioning` (`op_event_source: "scenario"`) already builds
   `contracts.Event`s from `op_event_scenario_path` and asks the generator for each one's stream with its
   `error_spec`. Nothing new is needed beyond passing a database-derived JSON, except honouring a per-event
   `event_duration_h` in the adapter (today it uses one scenario-wide value).
3. **The verify channel answers from the same truth.** The generator's `trusted_reports` already answer from
   the events in the JSON, so verification and the stream agree.
4. **FleetPy gets the events' riders.** Run `experiments/tools/add_event_riders.py` on the same JSON (see
   "Event riders" below) and point an `events/` layer at the file it writes.
5. **Stream layers set the threat model**, one key home each. The JSON files differ only in `error_spec`:
   ```yaml
   # stream/noise_only.yaml
   _meta: {tag: noise}
   op_event_source: scenario
   op_event_scenario_path: ${root}/experiments/streams/db_day_noise.json        # error_spec: noise only
   ```
   ```yaml
   # stream/adversarial.yaml
   _meta: {tag: adversarial}
   op_event_source: scenario
   op_event_scenario_path: ${root}/experiments/streams/db_day_adversarial.json  # same events, misinformation error_spec
   ```
   For the same database selection, the matching `events/` layer (riders) stays fixed across stream layers,
   so only the information changes, not the demand.

### Event riders (`experiments/tools/add_event_riders.py`)

Ported from the original repo (`FleetEval/evaluation/scripts/add_event_riders.py`) and now reads AMS-560-Group8's
`data/`. It turns the events in a stream JSON into extra FleetPy riders:

- Each event's start is `end_time - event_duration_h`; per-event durations are honoured.
- The model's fitted event uplift (`data/models/xgboost/event_uplift.json`, extra trips per hour from one
  hour before the start to four hours after) times `--event-scale` gives the Poisson mean of riders per hour.
- Origins are network nodes in the event's zone. Destinations are sampled from base requests leaving that zone.

```bash
python experiments/tools/add_event_riders.py --event experiments/streams/db_day_noise.json \
    --base 2018-11-12_sample_5_1.csv --event-scale 0.05 --out-suffix db_day
# -> data/demand/2018-11-12_sample_5_1_db_day.csv (+ _riders.csv with event_index per rider)
```

It accepts any number of events, so injecting events later in a run (dynamic injection) only needs a new
JSON. With one event its output is byte-identical to the original script's (checked). The base sample
`data/demand/2018-11-12_sample_5_1.csv` was added for it.

### D. Event processing with the LLM

The ingestor already supports an LLM. It screens each report and extracts event type, location, times and
crowd size, and those claims feed the beliefs and confidences. Batching every 15–30 minutes is the
ingestor's `batch_min` (in `event_processing/file_event_ingestor_config.json`, or a copy per layer).

What is missing:

1. **The link.** `EventAwareRepositioning._connect_llm` imports `run_system` (`install_llm_link`,
   `check_link`), which was not ported. Replace it with what `event_processing/` already has:
   - `llm_backend.make_backend("ollama" | "vllm", model, endpoint)` for a local or self-hosted model;
   - `llm_backend.make_backend("claude", model)` for the Claude API (key from an environment variable, never a config);
   - `run_remote.ColabHTTPBackend(url)` for the notebook server's OpenAI-compatible URL.

   Then do a one-call health check before the run starts, so a dead link fails fast instead of silently
   falling back to regex.
2. **A config layer** `event_processing/`:
   ```yaml
   # event_processing/regex.yaml        -> no LLM (baseline, free, deterministic)
   _meta: {tag: regex}
   op_event_ingestor_config: ${root}/event_processing/file_event_ingestor_config.json
   ```
   ```yaml
   # event_processing/llm_local.yaml
   _meta: {tag: llm}
   op_event_ingestor_config: ${root}/event_processing/file_event_ingestor_config.json
   op_event_llm_backend: ollama         # new key: ollama | vllm | claude | colab
   op_event_llm_model: <model name>
   op_event_llm_url: http://localhost:11434
   op_event_llm_usage: 1.0              # share of reports sent to the LLM
   op_event_llm_generator: false        # true = the LLM also writes the generator's report text
   ```
3. **Reproducibility.** LLM output can vary between calls. Log every prompt and response per run (the adapter
   already logs counts and failures). Fix temperature at 0 where the backend allows it, and treat the LLM
   as an experiment variable with repeated seeds.

### E. Test runner and metrics

With the layers above, one scenario expresses the whole comparison:

```yaml
study: event_integration
layers: [base, demand/monday_2018-11-12, fleet/fleet200_uniform, policy_configs/forecaster/xgboost_event,
         policy_configs/event_verification_controller/decision_aware, events/database_day]
vary:
  repositioning: [policy_configs/repositioning/surge_reservation_5,           # baseline: no event information
                  policy_configs/repositioning/event_informed_surge_5]        # the full system
  stream: [stream/noise_only, stream/adversarial]
  event_processing: [event_processing/regex, event_processing/llm_local]
name: "{stream}_{event_processing}_{repositioning}_seed{random_seed}"
execution: execution/sequential
```

Still to build for "metrics vs baseline":

- an `evaluation/` layer: warm-up window (e.g. 00:00–08:00 excluded), event window, baseline study name;
- a comparison script that reads each run's `standard_eval.csv`, `1_user-stats.csv` and `4-0_event_*.csv` and
  reports, against the baseline: served riders, event-zone wait times, empty repositioning distance,
  verification spend, and misinformation accepted or rejected.

### Suggested order

1. A: forecaster layer `xgboost_event`; run X2 with it to get the non-oracle baseline.
2. B: split out the controller, add `EventInformedSurgeRepositioning`, and update the controller and repositioning layers.
3. Known problems 1–3: decide how to select database events and map their times.
4. C: `database_truth.py`, stream JSONs and `stream/` layers; riders with `add_event_riders.py`.
5. D: LLM link and `event_processing/` layers.
6. E: evaluation layer and comparison script; the integration scenario above.

After each step, rerun one existing X2 simulation and check it still matches (as done throughout the
cleanup), so the integration never changes the baseline.

---

## Known problems found while checking the code and data

1. **The database is not one coherent day of events.** Every `true` message has its own `event_id`: 4,200
   true events across 15 venues on 2026-09-12, with starts between 06:30 and 15:00 and ends between 10:15 and
   18:45. That is roughly 280 overlapping events per venue on one day. Used as-is, the generator truth and the
   rider injection would be meaningless. Before use, either select a small set of non-overlapping events
   (e.g. one per venue, or the few largest), or cluster messages that describe the same real event into one
   event. This belongs in `database_truth.py`.
2. **Different dates.** The database is dated 2026-09-12. The simulation and forecaster run on 2018-11-12
   (`op_forecast_start_date`). Event times must be mapped onto the simulated day (date replaced, plus an
   optional offset as a layer parameter), or no event falls inside the simulation.
3. **Start versus end time.** The forecaster's event effect, and `add_event_riders.py`, are keyed on the event
   **start** hour (uplift from one hour before to four hours after). Beliefs carry the **end** time, and the
   adapter converts with one `event_duration_h` (default 2 h). The database's true durations are 2–4 h (median
   3 h), so a fixed 2 h shifts the predicted surge by up to two hours. Carry per-event durations (the rider
   tool already does), or have beliefs track start time.
4. **"Official Feeds" would be treated as trusted.** The ingestor maps `Official Feeds` to `trusted`
   (reliability 0.99). 1,060 database messages carry it. This matters only if database messages are ever
   streamed into the ingestor (not the chosen option). If so, map them to `feed`, or verification is free.
   The generator's own `trusted` reports are only produced as verification answers.
5. **The LLM link is not ported.** `EventAwareRepositioning._connect_llm` imports `run_system`
   (`install_llm_link`, `check_link`) from the original repo, which AMS-560-Group8 does not have. Setting
   `op_event_llm_url` today fails at start-up. Without it, the ingestor uses its regex/mock extractor. See D.
6. **Uplift-based riders are far fewer than X2's.** X2's rider files (made by the original
   `surge_policy_comparison/prepare.py`) add a fixed 200 riders in 18:00–18:20. `add_event_riders.py` adds
   what the fitted uplift implies. A 15,000-person event at a 5% sample (`--event-scale 0.05`) gives only about
   9 riders spread over six hours. Choose the event scale deliberately, and do not compare surge results
   across the two injection methods without saying so.
7. **The controller moves vehicles itself.** `EventAwareRepositioning` dispatches the OptimizerRT plan instead
   of informing the surge repositioner, and requires `XGBoostDemandForecast`. See B.
8. **`op_event_source: "live_bridge"` depends on code that was not ported** (`run_everything.py`,
   `LiveEventSimulationBridge`). Only `"scenario"` works in AMS-560-Group8.
9. **`keep_old` checks `final_state.csv`, not the folder.** A half-finished run is rerun, and a finished one
   is skipped. Move old results aside to rerun a simulation.
