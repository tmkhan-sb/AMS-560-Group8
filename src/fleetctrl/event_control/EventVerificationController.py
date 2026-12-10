"""Event verification controller: the helper that runs the decision-aware controller inside FleetPy.

Used by the repositioning methods in src/fleetctrl/repositioning/:
  EventInformedSurgeRepositioning, EventInformedGreedyRepositioning: the integrated architecture. The
      controller's believed events (attendance x commitment weight) go to the forecaster, and the
      repositioner plans on that forecast.
  EventAwareRepositioning: comparison. The controller's own OptimizerRT plan moves the taxis.

controller_step(sim_time) does one step and moves no vehicle:
  1. Feed the event ingestor the generated reports timestamped up to now.
  2. Read one belief per event key (location as TLC zone, end time, attendance).
  3. Run the controller (event_aware_policy.EventAwareController): demand from the XGBoost forecaster for
     the belief and its alternatives, OptimizerRT plan, regret-based signals; a verify signal queries the
     generator's trusted channel and the step is re-planned.
  4. Log handoff, signals and beliefs (4-<op>_event_*.csv) and the verification spending.

Requires op_fc_type: XGBoostDemandForecast (for counterfactual event demand) and
op_repo_horizons: [0, period].

Optimizer (op_event_optimizer or the JSON's "optimizer": {"kind": ...}):
  single    - OptimizerRT for the next period (default). Controller thresholds
              default to fleet_controller's divided by 4 ($6.25 / $12.50 / $6.25).
  lookahead - LookaheadOptimizer over horizon_slots 15-minute slots (default 8 =
              2 hours; max_move_minutes default 30); slot 0's moves are carried
              out and the plan is redone every step. Uses fleet_controller's
              thresholds ($25 verify / $50 focus / $25 drop), busy taxis by the
              slot they free up, and the forecaster's observed drop-off shares. The reports come from event_processing/
for the true events described in op_event_scenario_path (JSON), one stream per event, merged:
  {"events": [{"event_id": "msg", "event_type": "basketball game",
               "location": 161, "end_time": "09:00", "magnitude": 15000,
               "error_spec": "end_time/medium/stale"}, ...],
   "error_spec": "location:single:large", "seed": 0, "stream_hours": 3,
   "event_duration_h": 2.0, "cost_per_mile": 1.0,
   "controller": {"tau_verify": 25.0, ...}, "generator": {...}}
end_time is HH:MM on op_forecast_start_date or a full timestamp; location is a
TLC zone ID. An event's own "error_spec" overrides the scenario-level one. An
empty "events" list runs the controller with no event. Event demand is NOT added
to FleetPy's request file here: use experiments/tools/add_event_riders.py
(every event in the JSON) and pass its file as rq_file.

Verification with several events: the ingestor's event keys are its own guesses.
A verify request is matched to the true event most of that key's claims were
generated about; the trusted source answers for that event, and the reports are
added under the key holding most of that event's claims. A key that turns out
to be a wrong-location copy of an event held elsewhere is merged into it.

op_event_source: "scenario" (default) as above. ("live_bridge" needs run_everything.py, which is not in
this repository.) In the original repo "live_bridge" planned on the
ingestor of the running LiveEventSimulationBridge (run_everything.py), whose
rolling storyline keeps many events at once, and answer verify requests from
its generator's truth database (bridge messages carry the storyline event_id).

LLM reading: op_event_llm_backend (colab | ollama | vllm | claude | gemini) and op_event_llm_url / op_event_llm_model.
colab is the model-server notebook's OpenAI-compatible URL (run_remote.ColabHTTPBackend); the others come
from llm_backend.make_backend. The ingestor then uses that model to screen each report and extract event
type, location, start and end time and crowd size. One test call is made at start-up, so a dead link fails
fast. op_event_llm_usage sets IngestorConfig.LLM_usage (1.0 = the LLM's reading wins for every field it fills);
op_event_llm_fast_path false sends every report that passes the spam and duplicate filters to the LLM (true lets
a report the built-in parser reads completely skip it; unset keeps the ingestor config's llm_fast_path).
op_event_llm_generator also writes the report text with the LLM. Without a backend the built-in rule-based parser is
used and no LLM is ever called. LLM calls, errors and the ingestor's llm_failed count are logged per step.

Verification controller settings in the scenario JSON (all optional):
  "controller": {"commit_rule": "regret", "magnitude_bin": 250, ...}   ControllerConfig fields
  "venue_capacity": {"186": 19500, ...}     zone -> capacity, for the plausibility check
  "corroboration": {"social_only_cap": 0.55, "policy": {"known_outlets": [...], ...}}
                                            policy: corroboration_policy.CorroborationPolicy
  "ingest_batch_min": 30                    reports reach the ingestor in batches this long
                                            (op_event_ingest_batch_min); a need_more signal
                                            pulls the next batch early. Absent: every step.
  "executor": "lp" | "greedy"               what turns the controller's desired demand into
                                            moves (op_event_executor): the transport LP, or
                                            greedy_policy.decide on the first period's demand.
  "optimizer": {"pricing_slots": 6,         window (15-minute periods) in which commitments are
                "pricer": "optimizer_rt",   priced (regret rule). pricer: "optimizer_rt" (default:
                "pricer_backend": "file",   the team's src/OptimizerRT.py, run as is; backend
                "pricer_slots": "peak"}     "port" uses its SciPy port) or "lookahead" (the
                                            look-ahead LP). op_event_pricer and op_event_pricer_slots override.
                                            pricer_slots: OptimizerRT prices the event's busiest
                                            slot ("peak") or every slot it adds riders to ("all").
Every step the desired demand per zone (the controller's output) is written to
4-<op>_event_handoff.csv.
"""
import csv
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.fleetctrl.repositioning.corroboration_policy import CorroborationPolicy
from src.fleetctrl.repositioning.optimizer_rt_pricer import OptimizerRTPricer
from src.fleetctrl.repositioning.event_aware_policy import (ATTRS, ControllerConfig, EventAwareController,
                                                            IngestorLink, LookaheadOptimizer, PeriodState,
                                                            TransportOptimizer)
from src.misc.globals import G_DIR_OUTPUT


# op_event_* keys read by the controller (listed by the repositioning methods that use it).
EVENT_CONTROLLER_PARAMETERS = ["op_weight_on_fc", "op_event_policy", "op_event_budget_per_step", "op_event_check_cost", "op_event_risk_tolerance",
                                  "op_event_budget_total", "op_event_module_dir", "op_event_llm_backend",
                                  "op_event_ingestor_config", "op_event_llm_url", "op_event_llm_model",
                                  "op_event_llm_usage", "op_event_llm_generator", "op_event_optimizer",
                                  "op_event_lookahead_slots", "op_event_max_move_minutes",
                                  "op_event_source", "op_event_commit_rule", "op_event_ingest_batch_min",
                                  "op_event_executor", "op_event_pricing_slots", "op_event_pricer",
                                  "op_event_pricer_slots", "op_event_stream_seed", "op_event_llm_fast_path"]

METERS_PER_MILE = 1609.344


def _resolve(path, dir_names):
    path = Path(path)
    return path if path.is_absolute() else Path(dir_names["main"]) / path


class _ReaderAdapter:
    """Gives the EventIngestor the get_beliefs/verify interface IngestorLink expects.

    With several true events, a verify request names one of the ingestor's own event
    keys, which are guesses. `match` maps that key to the true event it is about;
    `trusted` returns that event's official reports. The reports are ingested under
    the key that holds most of that true event's claims (its canonical key), so a
    phantom key made of wrong messages is not turned into a second copy of the event.
    Once the trusted source has tied a phantom key to a real event held under another
    key, the phantom is merged into it: it is no longer handed to the controller.
    """

    SOCIAL = {"twitter", "social", "social media", "social_media"}

    def __init__(self, ingestor, match=None, trusted=None, canonical=None, social_only_cap=None, policy=None):
        self.ing = ingestor
        self.match, self.trusted, self.canonical = match, trusted, canonical
        # Corroboration: an event that only social media reports (no news, feed or official
        # source) is believed at most this much until a check confirms it. None: off.
        self.social_only_cap = social_only_cap
        # The shared adversarial policy (corroboration_policy.CorroborationPolicy): P(exists) is
        # capped by independent voices and source types, so volume alone cannot raise it. None: off.
        self.policy = policy
        self.merged = {}                      # phantom key -> canonical key of the same true event
        self.existence = {}                   # key -> 1.0 (trusted source confirmed) or 0.0 (nothing real)
        self.closed = {}                      # key -> (time, reason): the controller stopped tracking it
        self.more_wanted = {}                 # key -> time of the latest "need_more" request
        self.feedback_log = []

    def get_beliefs(self, now):
        out = {}
        for key in list(self.ing._event_claims.keys()):
            if key in self.merged or key in self.closed:
                continue
            b = self._belief(now, key)
            if b.exists > 0 or any(b.dist(a) for a in ATTRS) or key in self.existence:
                out[key] = b
        return out

    def _belief(self, now, key):
        b = self.ing.get_belief(now, event_key=key)
        claims = self.ing._event_claims.get(key, [])
        if self.social_only_cap is not None and key not in self.existence:
            types = {str(c.source_type).lower() for c in claims}
            if types and types <= self.SOCIAL:
                b.exists = min(b.exists, float(self.social_only_cap))
        if self.policy is not None and key not in self.existence and claims:
            b.exists = min(b.exists, self.policy.p_exists(claims))
        if key in self.existence:
            b.exists = self.existence[key]    # a trusted answer overrides the vote-based P(exists)
        return b

    def assessment(self, key):
        """The adversarial policy's view of an event key (voices, outlets, feeds), for the trace."""
        if self.policy is None:
            return {}
        return self.policy.assess(self.ing._event_claims.get(key, [])).as_dict()

    def feedback(self, signal, now):
        """Minimal feedback from the controller. stop_tracking: the key is no longer handed to the
        controller, and the ingestor's own store drops it when it has one. need_more: remembered,
        so the caller can pull the next batch of reports early (wants_more)."""
        self.feedback_log.append(dict(time=now, kind=signal.kind, event_key=signal.event_id, reason=signal.reason))
        if signal.kind == "stop_tracking":
            self.closed[signal.event_id] = (now, signal.reason)
            store = getattr(self.ing, "store", None)
            if store is not None and hasattr(store, "drop"):
                try:
                    store.drop(signal.event_id, f"controller: {signal.reason}", now)
                except Exception:
                    pass
        elif signal.kind == "need_more":
            self.more_wanted[signal.event_id] = now

    def wants_more(self, since=None) -> bool:
        return any(since is None or t >= since for t in self.more_wanted.values())

    def evidence(self, key):
        """(number of reports, source types) behind an event key, for the decision trace."""
        claims = self.ing._event_claims.get(key, [])
        return len(claims), "|".join(sorted({str(c.source_type) for c in claims}))

    def verify(self, attr, now, event_key=None):
        if self.match is None:
            return self.ing.verify(attr, now, event_key=event_key)
        truth = self.match(event_key, now)
        if truth is None:
            # Nothing real matches this key: the trusted source has nothing to confirm.
            if attr == "exists":
                self.existence[event_key] = 0.0
            self.ing.verify_log.append(dict(time=now, attr=attr, event_key=event_key, n_reports=0, truth=None))
            return self._belief(now, event_key)
        target = (self.canonical(truth, now) if self.canonical else None) or event_key
        if event_key is not None and target != event_key:
            self.merged[event_key] = target
        if attr == "exists":
            # The event is real: confirm it, under the key that holds it.
            self.existence[target] = 1.0
            self.ing.n_verifications += 1
            self.ing.verify_log.append(dict(time=now, attr=attr, event_key=event_key, n_reports=0,
                                            truth=truth.event_id, ingested_as=target))
            return self._belief(now, target)
        reports = self.trusted(truth, attr, now)
        self.ing.ingest(reports, verified=True, event_keys=[target] * len(reports))
        self.ing.n_verifications += 1
        self.ing.verify_log.append(dict(time=now, attr=attr, event_key=event_key, n_reports=len(reports),
                                        truth=truth.event_id, ingested_as=target))
        return self._belief(now, target)


class EventVerificationController:
    def __init__(self, fleetctrl, zone_system, operator_attributes, dir_names, period=900):
        """fleetctrl: the FleetPy operator; zone_system: the repositioner's forecaster (XGBoostDemandForecast),
        shared so that set_events() reaches the repositioner; period: seconds of one controller step."""
        self.fleetctrl = fleetctrl
        self.routing_engine = fleetctrl.routing_engine
        self.zone_system = fc = zone_system
        self.output_dir = dir_names[G_DIR_OUTPUT]
        self.list_horizons = [0, int(period)]
        self.weight = float(operator_attributes.get("op_weight_on_fc", 1.0))
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("op_weight_on_fc must be finite and nonnegative")
        if not hasattr(fc, "get_departure_forecasts_for_events"):
            raise ValueError("The event verification controller requires op_fc_type: XGBoostDemandForecast")
        self.zone_ids = sorted(z for z in fc.get_all_zones() if z >= 0)
        self.centroids = {}
        for zone in self.zone_ids:
            candidates = (fc.zone_centroids or {}).get(zone, [])
            if not candidates:
                raise ValueError(f"No centroid node for zone {zone}")
            self.centroids[zone] = min(candidates)
        scenario = json.loads(_resolve(operator_attributes["op_event_scenario_path"], dir_names).read_text())
        modules = self._import_event_modules(operator_attributes, dir_names)
        self.Zones, self.Event = modules["contracts"].Zones, modules["contracts"].Event

        def stamp(value):
            ts = pd.Timestamp(value) if len(str(value)) > 5 else fc.start_date + pd.Timedelta(str(value) + ":00")
            if ts.tz is not None:
                raise ValueError("Event times must be naive local times")
            return ts

        events = scenario.get("events", [])
        def make(e):
            return self.Event(str(e["event_id"]), str(e.get("event_type", "event")), int(e["location"]),
                              stamp(e["end_time"]), int(e["magnitude"]))
        # "fake": true marks a rumour: it gets messages but nothing real is behind it
        # (no riders, and the trusted source denies it).
        self.true_events = [make(e) for e in events if not e.get("fake")]
        self.fake_events = [make(e) for e in events if e.get("fake")]
        self.fake_thin = max(1, int(scenario.get("fake_thin", 4)))
        # "thin": n on any event keeps every n-th report (sparse corroboration); a fake
        # event's own "thin" overrides fake_thin.
        self.thin = {str(e["event_id"]): max(1, int(e["thin"])) for e in events if e.get("thin")}
        corroboration = scenario.get("corroboration") or {}
        cap = corroboration.get("social_only_cap")
        self.social_only_cap = None if cap is None else float(cap)
        self.policy = (CorroborationPolicy.from_dict(corroboration["policy"])
                       if corroboration.get("policy") is not None else None)
        if len({e.event_id for e in self.true_events + self.fake_events}) != len(events):
            raise ValueError("event_id must be unique per scenario")
        self.error_spec = scenario.get("error_spec")
        # Per-event error override: "error_spec" inside an event entry; absent = the scenario-level one.
        self.event_errors = {str(e["event_id"]): e.get("error_spec", self.error_spec) for e in events}
        # Stream seed: the JSON's "seed" plus op_event_stream_seed (set by a seed/ layer); each seed gives a
        # different report stream for the same events.
        self.seed = int(scenario.get("seed", 0)) + int(operator_attributes.get("op_event_stream_seed") or 0)
        self.stream_hours = float(scenario.get("stream_hours", 3.0))
        # "start" (default): every event's reports cover [first step, first step + stream_hours];
        # "before_end": each event's reports cover the stream_hours before its own end (events of a whole day).
        self.stream_window = str(scenario.get("stream_window", "start"))
        if self.stream_window not in ("start", "before_end"):
            raise ValueError("stream_window must be 'start' or 'before_end'")
        self.duration = pd.Timedelta(hours=float(scenario.get("event_duration_h", 2.0)))
        self.cost_per_mile = float(scenario.get("cost_per_mile", 1.0))
        if not (self.stream_hours > 0 and self.duration > pd.Timedelta(0) and self.cost_per_mile >= 0):
            raise ValueError("stream_hours and event_duration_h must be positive, cost_per_mile nonnegative")
        # Per-event durations: an event's own "event_duration_h", by its zone;
        # a believed event at another zone uses the scenario-wide value.
        self.zone_duration = {int(e["location"]): pd.Timedelta(hours=float(e["event_duration_h"]))
                              for e in events if e.get("event_duration_h") and not e.get("fake")}

        controller = dict(scenario.get("controller", {}))
        for key, option, cast in (("policy", "op_event_policy", str), ("budget_per_step", "op_event_budget_per_step", int),
                                  ("budget_total", "op_event_budget_total", int)):
            if operator_attributes.get(option) not in (None, ""):
                controller[key] = cast(operator_attributes[option])
        for key in ("prior_minutes_to_end", "prior_magnitude"):
            if key in controller:
                controller[key] = tuple(controller[key])
        # With an event table, demand lasts until the table's last hour after the start:
        # keep the event until then unless the scenario says otherwise.
        table = getattr(getattr(fc, "model", None), "uplift", None)
        if table and "over_after_minutes" not in controller:
            last_hour_end = pd.Timedelta(hours=max(table["offsets"]) + 1)
            controller["over_after_minutes"] = max(60.0, (last_hour_end - self.duration).total_seconds() / 60)
        # Optimizer: "single" = OptimizerRT for one period; "lookahead" = H periods at once (rolling horizon).
        opt_cfg = dict(scenario.get("optimizer", {}))
        for key, option, cast in (("kind", "op_event_optimizer", str), ("horizon_slots", "op_event_lookahead_slots", int),
                                  ("max_move_minutes", "op_event_max_move_minutes", float)):
            if operator_attributes.get(option) not in (None, ""):
                opt_cfg[key] = cast(operator_attributes[option])
        self.optimizer_kind = opt_cfg.get("kind", "single")
        if self.optimizer_kind not in ("single", "lookahead"):
            raise ValueError("optimizer kind must be 'single' or 'lookahead'")
        self.lookahead_slots = int(opt_cfg.get("horizon_slots", 8))
        self.max_move_minutes = float(opt_cfg.get("max_move_minutes", 30.0))
        if self.optimizer_kind == "lookahead":
            if self.list_horizons[1] != LookaheadOptimizer.SLOT_SECONDS:
                raise ValueError("The look-ahead optimizer needs op_repo_horizons [0, 900]")
            if self.lookahead_slots < 1 or self.max_move_minutes <= 0:
                raise ValueError("horizon_slots must be >= 1 and max_move_minutes positive")
        else:
            # fleet_controller's $25 / $50 / $25 thresholds are for a 60-minute look-ahead;
            # one 15-minute period sees about a quarter of the stakes.
            for key, value in (("tau_verify", 6.25), ("tau_focus", 12.5), ("tau_drop", 6.25)):
                controller.setdefault(key, value)
        # Dollar cost of one check. Default: the verify threshold ($6.25 for one 15-minute period,
        # about 15 minutes of a dispatcher's time at $25/hour). op_event_check_cost overrides.
        if operator_attributes.get("op_event_risk_tolerance") not in (None, ""):
            controller["risk_tolerance"] = float(operator_attributes["op_event_risk_tolerance"])
        if operator_attributes.get("op_event_check_cost") not in (None, ""):
            controller["check_cost"] = float(operator_attributes["op_event_check_cost"])
        if operator_attributes.get("op_event_commit_rule") not in (None, ""):
            controller["commit_rule"] = str(operator_attributes["op_event_commit_rule"])
        if scenario.get("venue_capacity") and "venue_capacity" not in controller:
            controller["venue_capacity"] = scenario["venue_capacity"]
        slots = self.lookahead_slots if self.optimizer_kind == "lookahead" else 1
        config = ControllerConfig(**controller)
        # Regret commitment needs to see when the event's riders appear and where the fleet will be:
        # with the one-period planner it is priced on a look-ahead LP of pricing_slots periods.
        self.pricing_slots = int(operator_attributes.get("op_event_pricing_slots") or opt_cfg.get("pricing_slots", 6))
        # Pricing optimizer: the team's OptimizerRT (default, src/OptimizerRT.py run as is with
        # backend "file") or the look-ahead LP ("lookahead").
        self.pricer_kind = str(operator_attributes.get("op_event_pricer") or opt_cfg.get("pricer", "optimizer_rt")).lower()
        if self.pricer_kind not in ("optimizer_rt", "lookahead"):
            raise ValueError("op_event_pricer must be 'optimizer_rt' or 'lookahead'")
        from src.fleetctrl.repositioning.optimizer_rt_pricer import _find_optimizer_rt
        # "file" runs the original cvxpy src/OptimizerRT.py when it is present; otherwise the SciPy port
        # in OptimizerRT.py (same LP, same optimum) is used.
        self.pricer_backend = str(opt_cfg.get("pricer_backend", "file" if _find_optimizer_rt() else "port"))
        self.pricer_slots = str(operator_attributes.get("op_event_pricer_slots") or opt_cfg.get("pricer_slots", "peak"))
        self.separate_pricer = config.rule == "regret" and self.optimizer_kind == "single"
        if self.separate_pricer and (self.list_horizons[1] != LookaheadOptimizer.SLOT_SECONDS or self.pricing_slots < 1):
            raise ValueError("Regret commitment with the single-period optimizer needs op_repo_horizons [0, 900] "
                             "and pricing_slots >= 1")
        self.controller = EventAwareController(
            None, self._demand, pd.Timedelta(seconds=slots * self.list_horizons[1]), config,
            pricing_demand_fn=(lambda ev, st: self._demand(ev, st, self.pricing_slots)) if self.separate_pricer else None)
        batch = operator_attributes.get("op_event_ingest_batch_min") or scenario.get("ingest_batch_min")
        self.batch_min = None if batch in (None, "") else float(batch)
        self.next_batch = None
        self.executor = str(operator_attributes.get("op_event_executor") or scenario.get("executor", "lp")).lower()
        if self.executor not in ("lp", "greedy"):
            raise ValueError("executor must be 'lp' or 'greedy'")

        # Fares per TLC zone from data/fare/fare.csv (contracts.load_fares).
        world = self.Zones()
        fare_by_tlc = modules["contracts"].load_fares()
        mean_fare = float(np.mean(list(fare_by_tlc.values())))
        self.fare = np.array([fare_by_tlc.get(t, mean_fare) for t in fc.tlc_ids], dtype=float)

        gen_mod, ing_mod = modules["event_stream_generator"], modules["event_ingestor"]
        self.llm = self._connect_llm(operator_attributes)
        llm_text = str(operator_attributes.get("op_event_llm_generator", "")).strip().lower() in ("1", "true", "yes")
        if llm_text and self.llm is None:
            raise ValueError("op_event_llm_generator needs op_event_llm_url")
        gen_cfg = gen_mod.GeneratorConfig(**{"realtime": False, "db_path": ":memory:", **scenario.get("generator", {}),
                                             **({"text_backend": "remote"} if llm_text else {})})
        self.generator = gen_mod.EventStreamGenerator(world, gen_cfg, seed=self.seed, db_path=":memory:",
                                                      config_path=None, backend=self.llm if llm_text else None)
        ing_path = operator_attributes.get("op_event_ingestor_config")
        ing_cfg = (ing_mod.IngestorConfig.from_file(_resolve(ing_path, dir_names)) if ing_path
                   else ing_mod.IngestorConfig())
        if self.llm is not None:
            usage = float(operator_attributes.get("op_event_llm_usage") or 1.0)
            if not 0 < usage <= 1:
                raise ValueError("op_event_llm_usage must be in (0, 1]")
            # Keep the built-in parser as the base and let the ingestor layer the LLM on top (HybridExtractor).
            # Setting extractor to a backend name would make the ingestor build its own client from that name.
            ing_cfg.extractor = "mock"
            # op_event_llm_fast_path: false = every report that passes the spam and duplicate filters goes to the LLM;
            # true = a report the built-in parser reads completely (place, end time, crowd size) skips it.
            fast_path = operator_attributes.get("op_event_llm_fast_path")
            if fast_path not in (None, "") and not (isinstance(fast_path, float) and math.isnan(fast_path)):
                ing_cfg.llm_fast_path = str(fast_path).strip().lower() in ("1", "1.0", "true", "yes")
        else:
            # No link: never let the ingestor build a default (Claude) client on its own.
            usage = 0.0 if ing_cfg.extractor == "mock" else None
        self.report_truth = {}               # report_id -> true event_id (filled when the stream is generated)
        self.bridge = self._live_bridge(operator_attributes)
        if self.bridge is not None:
            # Live mode: read the bridge's ingestor (its rolling storyline of concurrent events)
            # and answer verify requests from the bridge generator's ground-truth database.
            self.ingestor = self.bridge.ingestor
            truth_file = scenario.get("truth_file")
            if truth_file:
                # A replayed database stream (bridge --input-file): the trusted source answers from the
                # stream's truth file (event_database/streams/<scenario>_truth.json).
                self.truth_events = self._load_truth(_resolve(truth_file, dir_names), stamp)
                self.link = IngestorLink(_ReaderAdapter(self.ingestor, match=self._match_truth,
                                                        trusted=self.generator.trusted_reports,
                                                        canonical=self._canonical_truth,
                                                        social_only_cap=self.social_only_cap, policy=self.policy))
            else:
                self.link = IngestorLink(_ReaderAdapter(self.ingestor, match=self._match_live,
                                                        trusted=self.bridge.generator.trusted_reports,
                                                        social_only_cap=self.social_only_cap, policy=self.policy))
        else:
            self.ingestor = ing_mod.EventIngestor(world, ing_cfg, trusted_channel=lambda a, n: [], config_path=None,
                                                  llm=self.llm, use_llm=usage)
            if self.llm is not None and self.ingestor.llm is not self.llm:
                raise RuntimeError("The event ingestor did not accept the LLM client")
            self.link = IngestorLink(_ReaderAdapter(self.ingestor, match=self._match_scenario,
                                                    trusted=self.generator.trusted_reports,
                                                    canonical=self._canonical_key,
                                                    social_only_cap=self.social_only_cap, policy=self.policy))
        self.reports = None
        self.n_ingested = 0
        self.step_count = 0

        out = Path(self.output_dir)
        self.moves_file = out / f"4-{fleetctrl.op_id}_event_moves.csv"
        self.decisions_file = out / f"4-{fleetctrl.op_id}_event_decisions.csv"
        self.signals_file = out / f"4-{fleetctrl.op_id}_event_signals.csv"
        self.beliefs_file = out / f"4-{fleetctrl.op_id}_event_beliefs.csv"
        self.llm_file = out / f"4-{fleetctrl.op_id}_event_llm.csv"
        self.handoff_file = out / f"4-{fleetctrl.op_id}_event_handoff.csv"
        if self.llm is not None and hasattr(self.llm, "log_path"):
            # every LLM prompt and response of this run, one JSON line each
            self.llm.log_path = out / f"4-{fleetctrl.op_id}_event_llm_log.jsonl"
            self.llm.log_path.write_text("")

    @staticmethod
    def _import_event_modules(operator_attributes, dir_names):
        module_dir = _resolve(operator_attributes.get("op_event_module_dir", "event_processing"), dir_names)
        if not module_dir.is_dir():
            raise ValueError(f"Event module directory not found: {module_dir}")
        # event_processing holds the generator, ingestor, contracts, llm_backend and run_remote; they import
        # each other as top-level modules. scenario_stream_generator writes the reports of the scenario's events
        # (S = G(E, error_spec, seed)); event_stream_generator is the live storyline generator of run.py --llm-provider.
        if str(module_dir) not in sys.path:
            sys.path.insert(0, str(module_dir))
        modules = {name: importlib.import_module(name) for name in ("contracts", "scenario_stream_generator", "event_ingestor")}
        modules["event_stream_generator"] = modules.pop("scenario_stream_generator")
        return modules

    @staticmethod
    def _connect_llm(operator_attributes):
        """LLM client for the ingestor, or None (built-in parser only).

        op_event_llm_backend: colab (default when op_event_llm_url is set: the model-server notebook's
        OpenAI-compatible URL, run_remote.ColabHTTPBackend) | ollama | vllm | claude | gemini (llm_backend.make_backend;
        the Claude / Gemini keys come from the ANTHROPIC_API_KEY / GEMINI_API_KEY environment variables, never from a config).
        One extraction call is made before the run starts, so a dead link fails here instead of silently
        falling back to the built-in parser."""
        def given(key):
            v = operator_attributes.get(key)
            return None if v in (None, "") or (isinstance(v, float) and math.isnan(v)) else str(v)
        url, kind, model = given("op_event_llm_url"), given("op_event_llm_backend"), given("op_event_llm_model")
        if url is None and kind is None:
            return None
        kind = (kind or "colab").lower()
        if kind == "colab":
            if url is None:
                raise ValueError("op_event_llm_backend colab needs op_event_llm_url")
            backend = importlib.import_module("run_remote").ColabHTTPBackend(url, model)
        elif kind in ("ollama", "vllm", "claude", "gemini"):
            backend = importlib.import_module("llm_backend").make_backend(kind, model, url)
        else:
            raise ValueError("op_event_llm_backend must be colab, ollama, vllm, claude or gemini")
        try:
            out = backend.extract("Concert at Madison Square Garden ends around 22:30, crowd of 15,000.",
                                  ["Madison Square Garden"])
        except Exception as error:   # noqa: BLE001  (any failure means the link is not usable)
            raise RuntimeError(f"LLM link check failed ({kind}): {error}") from None
        if not isinstance(out, dict):
            raise RuntimeError(f"LLM link check failed ({kind}): unexpected answer {out!r}")
        return backend

    def _llm_counts(self):
        if self.llm is None:
            return dict(llm_calls=0, llm_errors=0, llm_memo_hits=0, llm_failed=0, llm_retries=0, llm_skipped=0)
        return dict(llm_calls=getattr(self.llm, "call_count", 0), llm_errors=getattr(self.llm, "error_count", 0),
                    llm_retries=getattr(self.llm, "retry_count", 0),
                    llm_memo_hits=getattr(self.llm, "memo_hits", 0),
                    llm_failed=int(self.ingestor.stats.get("llm_failed", 0)),
                    llm_skipped=int(self.ingestor.stats.get("llm_skipped", 0)))   # reports the LLM never read (fast path)

    # --------------------------------------------------------------- demand
    def _event_table(self, values):
        end, zone = pd.Timestamp(values["end_time"]), int(values["location"])
        row = {"start_time": end - getattr(self, "zone_duration", {}).get(zone, self.duration),
               "location_id": zone, "expected_attendance": float(values["magnitude"])}
        if zone in getattr(self, "zone_duration", {}):
            row["end_time"] = end      # the forecaster then keys the event on its end, whatever the duration
        return [row]

    def _demand(self, events, state, slots=None):
        """Baseline forecast plus weight * uplift of each event, per FleetPy zone (the weight is
        the controller's commitment): a vector for one period, or (slots, zones) for a look-ahead."""
        period = self.list_horizons[1]
        start = (state.time - self.zone_system.start_date).total_seconds()
        matrix = slots is not None or self.optimizer_kind == "lookahead"
        if slots is None:
            slots = self.lookahead_slots if self.optimizer_kind == "lookahead" else 1
        forecast = self.zone_system.get_departure_forecasts_for_events
        out = np.zeros((slots, len(self.zone_ids)))
        for k in range(slots):
            t0, t1 = start + k * period, start + (k + 1) * period
            base = np.array([forecast(t0, t1, [])[z] for z in self.zone_ids])
            total = base.copy()
            for values, exists in events:
                with_event = forecast(t0, t1, self._event_table(values))
                total += float(exists) * (np.array([with_event[z] for z in self.zone_ids]) - base)
            out[k] = np.maximum(total, 0.0)
        return out if matrix else out[0]

    # ------------------------------------------------------------ decisions
    # ------------------------------------------------------------ ground truth for verification
    @staticmethod
    def _live_bridge(operator_attributes):
        """The running LiveEventSimulationBridge, when op_event_source is 'live_bridge'."""
        source = str(operator_attributes.get("op_event_source") or "scenario").strip().lower()
        if source in ("", "nan", "scenario"):
            return None
        if source != "live_bridge":
            raise ValueError("op_event_source must be 'scenario' or 'live_bridge'")
        bridge_mod = sys.modules.get("live_event_bridge")
        bridge = bridge_mod.get_active_bridge() if bridge_mod is not None else None
        if bridge is None:
            raise RuntimeError("op_event_source live_bridge needs run_everything.py with an active LiveEventSimulationBridge")
        return bridge

    def _claim_votes(self, key):
        votes = {}
        for c in self.ingestor._event_claims.get(key, []):
            eid = self.report_truth.get(c.report_id)
            if eid is not None:
                votes[eid] = votes.get(eid, 0) + 1
        return votes

    def _match_scenario(self, key, now):
        """The true event most of this key's claims were generated about."""
        votes = self._claim_votes(key)
        if not votes:
            return None
        best = max(sorted(votes), key=lambda eid: votes[eid])
        return next((e for e in self.true_events if e.event_id == best), None)   # None: a rumour

    def _canonical_key(self, truth, now):
        """The ingestor key holding the most claims about this true event."""
        counts = {k: self._claim_votes(k).get(truth.event_id, 0) for k in self.ingestor._event_claims}
        counts = {k: n for k, n in counts.items() if n > 0}
        return max(sorted(counts), key=lambda k: counts[k]) if counts else None

    def _load_truth(self, path, stamp):
        data = json.loads(Path(path).read_text())
        return [self.Event(str(e["event_id"]), str(e.get("event_type", "event")), int(e["location"]),
                           stamp(e["end_time"]), int(e["magnitude"])) for e in data.get("events", [])]

    def _match_truth(self, key, now, window_h=3.0):
        """The real event at this key's most likely zone whose end is within window_h hours of the
        key's most likely end time; None if there is none (nothing real: the check denies it)."""
        b = self.ingestor.get_belief(now, event_key=key)
        loc, end = b.map_value("location"), b.map_value("end_time")
        if loc is None:
            return None
        hits = [e for e in self.truth_events if e.location == int(loc)
                and (end is None or abs(pd.Timestamp(end) - e.end_time) <= pd.Timedelta(hours=window_h))]
        return min(hits, key=lambda e: abs(pd.Timestamp(end) - e.end_time) if end is not None else 0) if hits else None

    def _canonical_truth(self, truth, now):
        keys = [k for k in self.ingestor._event_claims
                if self.ingestor.get_belief(now, event_key=k).map_value("location") == truth.location]
        return max(sorted(keys), key=lambda k: len(self.ingestor._event_claims[k])) if keys else None

    def _match_live(self, key, now):
        """Bridge messages carry the storyline event_id, so the ingestor key is the truth key."""
        rec = self.bridge.generator.db.get_event(str(key)) if key is not None else None
        return rec.to_event() if rec is not None else None

    def _evidence(self, key):
        adapter = getattr(getattr(self, "link", None), "ing", None)
        return adapter.evidence(key) if hasattr(adapter, "evidence") else ("", "")

    def _generate_reports(self, now):
        reports, end = [], now + pd.Timedelta(hours=self.stream_hours)
        for k, ev in enumerate(self.true_events + getattr(self, "fake_events", [])):
            t0, t1 = now, end
            if getattr(self, "stream_window", "start") == "before_end":
                t1 = pd.Timestamp(ev.end_time)
                t0 = max(now, t1 - pd.Timedelta(hours=self.stream_hours))
                if t1 <= t0:
                    continue
            stream = self.generator.generate(ev, t0, t1, self.event_errors.get(ev.event_id), seed=self.seed + 1000 * k)
            if ev in getattr(self, "fake_events", []):
                # a rumour spreads on social media only: no news or official feed backs it
                # and thinly: keep every fake_thin-th post (4 -> P(exists) about 0.7, like a real phantom)
                step = getattr(self, "thin", {}).get(ev.event_id, getattr(self, "fake_thin", 4))
                stream = [r for r in stream if r.source_type == "twitter"][::step]
            elif ev.event_id in getattr(self, "thin", {}):
                stream = stream[::self.thin[ev.event_id]]
            for r in stream:
                r.report_id = len(reports)
                self.report_truth[r.report_id] = ev.event_id
                reports.append(r)
        reports.sort(key=lambda r: (r.timestamp, r.report_id))
        return reports

    def _ingest_until(self, now):
        if self.bridge is not None:
            return 0                           # the bridge feeds its own ingestor on FleetPy's clock
        if self.reports is None:
            self.reports = self._generate_reports(now)
        if getattr(self, "batch_min", None) is not None:
            # Batched reading (the LLM ingestor runs every 30-60 minutes); a "need_more" from the
            # controller since the last batch pulls the next one early.
            adapter = getattr(self.link, "ing", None)
            early = (self.next_batch is not None and hasattr(adapter, "wants_more")
                     and adapter.wants_more(self.next_batch - pd.Timedelta(minutes=self.batch_min)))
            if self.next_batch is not None and now < self.next_batch and not early:
                return 0
            if self.next_batch is None or now >= self.next_batch:
                self.next_batch = now + pd.Timedelta(minutes=self.batch_min)
        new = []
        while self.n_ingested < len(self.reports) and self.reports[self.n_ingested].timestamp <= now:
            new.append(self.reports[self.n_ingested])
            self.n_ingested += 1
        if new:
            self.ingestor.ingest(new)
        return len(new)

    def controller_step(self, sim_time):
        """One verification-controller step, without moving any vehicle.

        Feeds the ingestor the reports up to now, runs the controller (beliefs, verify / accept / drop,
        commitment, OptimizerRT plan) and logs handoff, signals and beliefs. Returns a dict with the
        controller's outputs and the fleet state it planned on; EventInformedSurgeRepositioning uses
        handoff["events"] (commit weights) to inform the surge repositioner."""
        self.zone_system.time_trigger(sim_time)
        horizon = self.list_horizons[1]
        end = sim_time + horizon
        now = self.zone_system.start_date + pd.Timedelta(seconds=float(sim_time))
        n_new = self._ingest_until(now)

        idle = {z: [] for z in self.zone_ids}
        arrivals = {z: 0 for z in self.zone_ids}
        slots = (self.lookahead_slots if self.optimizer_kind == "lookahead"
                 else self.pricing_slots if self.separate_pricer else 1)
        index = {z: i for i, z in enumerate(self.zone_ids)}
        arrivals_by_slot = np.zeros((slots, len(self.zone_ids)))
        for vehicle in self.fleetctrl.sim_vehicles:
            plan = self.fleetctrl.veh_plans[vehicle.vid]
            if not plan.list_plan_stops:
                zone = self.zone_system.get_zone_from_pos(vehicle.pos)
                if zone in idle and not vehicle.pax:
                    idle[zone].append(vehicle)
            else:
                stop = plan.list_plan_stops[-1]
                zone = self.zone_system.get_zone_from_pos(stop.get_pos())
                arrival, departure = stop.get_planned_arrival_and_departure_time()
                available_at = departure if departure is not None else arrival
                if zone in arrivals and available_at is not None and sim_time <= available_at < end:
                    arrivals[zone] += 1
                if zone in index and available_at is not None and available_at >= sim_time:
                    slot = int((available_at - sim_time) // horizon)
                    if slot < slots:
                        arrivals_by_slot[slot, index[zone]] += 1

        positions = {z: (self.centroids[z], None, None) for z in self.zone_ids}
        costs = [[self.routing_engine.return_travel_costs_1to1(positions[o], positions[d])
                  for d in self.zone_ids] for o in self.zone_ids]
        travel = np.array([[c[1] for c in row] for row in costs], dtype=float)
        miles = np.array([[c[2] for c in row] for row in costs], dtype=float) / METERS_PER_MILE
        if self.optimizer_kind == "lookahead":
            self.controller.opt = LookaheadOptimizer(miles, self.fare, travel, self.lookahead_slots,
                                                     self.max_move_minutes, self.cost_per_mile, self.weight)
            shares = self.zone_system._destination_shares()
        else:
            self.controller.opt = TransportOptimizer(miles, self.fare, travel, horizon, self.cost_per_mile, self.weight)
            shares = None
            if self.separate_pricer and self.pricer_kind == "lookahead":
                self.controller.pricer = LookaheadOptimizer(miles, self.fare, travel, self.pricing_slots,
                                                            self.max_move_minutes, self.cost_per_mile, self.weight)
                shares = self.zone_system._destination_shares()
        if self.controller.cfg.rule == "regret" and self.pricer_kind == "optimizer_rt":
            n = self.pricing_slots if self.separate_pricer else self.lookahead_slots
            self.controller.pricer = OptimizerRTPricer(miles, self.fare, travel, n, backend=self.pricer_backend,
                                                       slots=self.pricer_slots)
        state = PeriodState(self.step_count, now, np.array([len(idle[z]) for z in self.zone_ids], dtype=float),
                            np.array([arrivals[z] for z in self.zone_ids], dtype=float),
                            arrivals_by_slot=arrivals_by_slot if slots > 1 else None,
                            trip_shares=shares)
        spent_before = self.controller.spent
        plan, signals, log = self.controller.run_step(state, self.link)
        step_spend = self.controller.spent - spent_before   # dollars paid for checks this period
        self.step_count += 1

        hand = self.controller.handoff(log)
        desired = hand.first_period()
        base = np.atleast_2d(hand.baseline)[0]
        self._append(self.handoff_file, [dict(sim_time=sim_time, zone_id=z, desired_demand=round(float(desired[i]), 3),
                                             baseline_demand=round(float(base[i]), 3))
                                        for i, z in enumerate(self.zone_ids) if desired[i] > 0 or base[i] > 0],
                     ["sim_time", "zone_id", "desired_demand", "baseline_demand"])
        self._append(self.signals_file, [dict(sim_time=sim_time, kind=s.kind, event_id=s.event_id, attr=s.attr or "",
                                             value=s.value, stake=s.stake, cost=s.cost, reason=s.reason) for s in signals],
                     ["sim_time", "kind", "event_id", "attr", "value", "stake", "cost", "reason"])
        self._append(self.beliefs_file, [dict(sim_time=sim_time, event_id=eid, status=e["status"], exists=e["exists"],
                                             location=e["values"]["location"], end_time=e["values"]["end_time"],
                                             magnitude=e["values"]["magnitude"], missing="|".join(e["missing"]),
                                             stake_location=e["stake"].get("facts", {}).get("location", ""),
                                             stake_end_time=e["stake"].get("facts", {}).get("end_time", ""),
                                             stake_magnitude=e["stake"].get("facts", {}).get("magnitude", ""),
                                             stake_exists=e["stake"].get("exists", ""),
                                             commit=e.get("commit", ("", ""))[0], commit_weight=e.get("commit", ("", ""))[1],
                                             expected_regret=e.get("expected_regret", ""), screen=e.get("screen", ""),
                                             n_reports=self._evidence(eid)[0], sources=self._evidence(eid)[1])
                                        for eid, e in log.events.items()],
                     ["sim_time", "event_id", "status", "exists", "location", "end_time", "magnitude", "missing",
                      "stake_location", "stake_end_time", "stake_magnitude", "stake_exists", "commit", "commit_weight",
                      "expected_regret", "screen", "n_reports", "sources"])
        if self.llm is not None:
            # cumulative LLM use: calls, failures and retries so far
            self._append(self.llm_file, [dict(sim_time=sim_time, backend=self.llm.describe() if hasattr(self.llm, "describe")
                                              else type(self.llm).__name__, **self._llm_counts())],
                         ["sim_time", "backend", "llm_calls", "llm_errors", "llm_memo_hits", "llm_failed", "llm_retries",
                          "llm_skipped"])
        return dict(plan=plan, signals=signals, log=log, hand=hand, desired=desired, idle=idle, arrivals=arrivals,
                    travel=travel, positions=positions, state=state, step_spend=step_spend, n_new=n_new,
                    horizon=horizon, end=end)

    @staticmethod
    def _append(path, rows, fields):
        exists = path.exists()
        with path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if not exists:
                writer.writeheader()
            writer.writerows(rows)
