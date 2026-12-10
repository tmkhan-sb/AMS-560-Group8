"""FleetPy adapter for the decision-aware event controller (Controller/fleet_controller).

Each repositioning step:
  1. Feed the event ingestor the generated reports timestamped up to now.
  2. Read one belief per event key (location as TLC zone, end time, attendance).
  3. Run the controller: demand from the XGBoost forecaster for the belief and
     its alternatives, OptimizerRT plan, regret-based signals; a verify signal
     queries the generator's trusted channel and the step is re-planned.
  4. Dispatch the plan's off-diagonal moves to the nearest idle vehicles,
     exactly as GreedyZoneRepositioning does.

Requires op_fc_type: XGBoostDemandForecast (for counterfactual event demand) and
op_repo_horizons: [0, period].

Optimizer (op_event_optimizer or the JSON's "optimizer": {"kind": ...}):
  single    - OptimizerRT for the next period (default). Controller thresholds
              default to fleet_controller's divided by 4 ($6.25 / $12.50 / $6.25).
  lookahead - LookaheadOptimizer over horizon_slots 15-minute slots (default 8 =
              2 hours; max_move_minutes default 30); slot 0's moves are carried
              out and the plan is redone every step. Uses fleet_controller's
              thresholds ($25 verify / $50 focus / $25 drop), busy taxis by the
              slot they free up, and the forecaster's observed drop-off shares. The reports come from event_processing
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
to FleetPy's request file here: use evaluation/scripts/add_event_riders.py
(every event in the JSON) and pass its file as rq_file.

Verification with several events: the ingestor's event keys are its own guesses.
A verify request is matched to the true event most of that key's claims were
generated about; the trusted source answers for that event, and the reports are
added under the key holding most of that event's claims. A key that turns out
to be a wrong-location copy of an event held elsewhere is merged into it.

op_event_source: "scenario" (default) as above, or "live_bridge": plan on the
ingestor of the running LiveEventSimulationBridge (run_everything.py), whose
rolling storyline keeps many events at once, and answer verify requests from
its generator's truth database (bridge messages carry the storyline event_id).

LLM reading (op_event_llm_url): the public link printed by the model-server
notebook (an OpenAI-compatible /v1/chat/completions server). The ingestor then
uses that model to screen each report and extract event type, location, start
and end time and crowd size; its claims feed the beliefs and confidences the
controller plans on. The client is run_remote.ColabHTTPBackend via
src/run_system.py (install_llm_link, check_link), the same path run_system.py
uses. op_event_llm_usage sets IngestorConfig.LLM_usage (1.0 = every report
goes to the LLM); op_event_llm_generator also writes the report text with the
LLM. Without a link the regex extractor is used and no LLM is ever called.
LLM calls, errors and the ingestor's llm_failed count are logged per step.
"""
import csv
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.fleetctrl.repositioning.GreedyZoneRepositioning import GreedyZoneRepositioning
from src.fleetctrl.repositioning.greedy_policy import ZoneMove
from src.fleetctrl.repositioning.event_aware_policy import (ATTRS, ControllerConfig, EventAwareController,
                                                            IngestorLink, LookaheadOptimizer, PeriodState,
                                                            TransportOptimizer)
from src.fleetctrl.planning.VehiclePlan import VehiclePlan, RoutingTargetPlanStop
from src.misc.globals import G_PLANSTOP_STATES


INPUT_PARAMETERS_EventAwareRepositioning = {
    "doc": "Decision-aware event controller: LLM event beliefs, XGBoost what-if demand, OptimizerRT transport LP.",
    "inherit": "RepositioningBase",
    "input_parameters_mandatory": ["op_event_scenario_path"],
    "input_parameters_optional": ["op_weight_on_fc", "op_event_policy", "op_event_budget_per_step", "op_event_check_cost", "op_event_risk_tolerance",
                                  "op_event_budget_total", "op_event_module_dir",
                                  "op_event_ingestor_config", "op_event_llm_url", "op_event_llm_model",
                                  "op_event_llm_usage", "op_event_llm_generator", "op_event_optimizer",
                                  "op_event_lookahead_slots", "op_event_max_move_minutes",
                                  "op_event_source"],
    "mandatory_modules": ["op_fc_type"], "optional_modules": [],
}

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

    def __init__(self, ingestor, match=None, trusted=None, canonical=None, social_only_cap=None):
        self.ing = ingestor
        self.match, self.trusted, self.canonical = match, trusted, canonical
        # Corroboration: an event that only social media reports (no news, feed or official
        # source) is believed at most this much until a check confirms it. None: off.
        self.social_only_cap = social_only_cap
        self.merged = {}                      # phantom key -> canonical key of the same true event
        self.existence = {}                   # key -> 1.0 (trusted source confirmed) or 0.0 (nothing real)

    def get_beliefs(self, now):
        out = {}
        for key in list(self.ing._event_claims.keys()):
            if key in self.merged:
                continue
            b = self._belief(now, key)
            if b.exists > 0 or any(b.dist(a) for a in ATTRS) or key in self.existence:
                out[key] = b
        return out

    def _belief(self, now, key):
        b = self.ing.get_belief(now, event_key=key)
        if self.social_only_cap is not None and key not in self.existence:
            types = {str(c.source_type).lower() for c in self.ing._event_claims.get(key, [])}
            if types and types <= self.SOCIAL:
                b.exists = min(b.exists, float(self.social_only_cap))
        if key in self.existence:
            b.exists = self.existence[key]    # a trusted answer overrides the vote-based P(exists)
        return b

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


class EventAwareRepositioning(GreedyZoneRepositioning):
    def __init__(self, fleetctrl, operator_attributes, dir_names, solver=None):
        super().__init__(fleetctrl, operator_attributes, dir_names, solver=solver)
        fc = self.zone_system
        if not hasattr(fc, "get_departure_forecasts_for_events"):
            raise ValueError("EventAwareRepositioning requires op_fc_type: XGBoostDemandForecast")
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
        cap = (scenario.get("corroboration") or {}).get("social_only_cap")
        self.social_only_cap = None if cap is None else float(cap)
        if len({e.event_id for e in self.true_events + self.fake_events}) != len(events):
            raise ValueError("event_id must be unique per scenario")
        self.error_spec = scenario.get("error_spec")
        # Per-event error override: "error_spec" inside an event entry; absent = the scenario-level one.
        self.event_errors = {str(e["event_id"]): e.get("error_spec", self.error_spec) for e in events}
        self.seed = int(scenario.get("seed", 0))
        self.stream_hours = float(scenario.get("stream_hours", 3.0))
        self.duration = pd.Timedelta(hours=float(scenario.get("event_duration_h", 2.0)))
        self.cost_per_mile = float(scenario.get("cost_per_mile", 1.0))
        if not (self.stream_hours > 0 and self.duration > pd.Timedelta(0) and self.cost_per_mile >= 0):
            raise ValueError("stream_hours and event_duration_h must be positive, cost_per_mile nonnegative")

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
        slots = self.lookahead_slots if self.optimizer_kind == "lookahead" else 1
        self.controller = EventAwareController(None, self._demand, pd.Timedelta(seconds=slots * self.list_horizons[1]),
                                               ControllerConfig(**controller))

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
            ing_cfg.extractor = "remote"
        else:
            # No link: never let the ingestor build a default (Claude) client on its own.
            usage = 0.0 if ing_cfg.extractor == "mock" else None
        self.report_truth = {}               # report_id -> true event_id (filled when the stream is generated)
        self.bridge = self._live_bridge(operator_attributes)
        if self.bridge is not None:
            # Live mode: read the bridge's ingestor (its rolling storyline of concurrent events)
            # and answer verify requests from the bridge generator's ground-truth database.
            self.ingestor = self.bridge.ingestor
            self.link = IngestorLink(_ReaderAdapter(self.ingestor, match=self._match_live,
                                                    trusted=self.bridge.generator.trusted_reports,
                                                    social_only_cap=self.social_only_cap))
        else:
            self.ingestor = ing_mod.EventIngestor(world, ing_cfg, trusted_channel=lambda a, n: [], config_path=None,
                                                  llm=self.llm, use_llm=usage)
            if self.llm is not None and self.ingestor.llm is not self.llm:
                raise RuntimeError("The event ingestor did not accept the LLM client")
            self.link = IngestorLink(_ReaderAdapter(self.ingestor, match=self._match_scenario,
                                                    trusted=self.generator.trusted_reports,
                                                    canonical=self._canonical_key,
                                                    social_only_cap=self.social_only_cap))
        self.reports = None
        self.n_ingested = 0
        self.step_count = 0

        out = Path(self.output_dir)
        self.moves_file = out / f"4-{fleetctrl.op_id}_event_moves.csv"
        self.decisions_file = out / f"4-{fleetctrl.op_id}_event_decisions.csv"
        self.signals_file = out / f"4-{fleetctrl.op_id}_event_signals.csv"
        self.beliefs_file = out / f"4-{fleetctrl.op_id}_event_beliefs.csv"

    @staticmethod
    def _import_event_modules(operator_attributes, dir_names):
        module_dir = _resolve(operator_attributes.get("op_event_module_dir", "event_processing"), dir_names)
        if not module_dir.is_dir():
            raise ValueError(f"Event module directory not found: {module_dir}")
        # event_processing holds the generator, ingestor, contracts and llm_backend; they import each other
        # as top-level modules.
        if str(module_dir) not in sys.path:
            sys.path.insert(0, str(module_dir))
        return {name: importlib.import_module(name)
                for name in ("contracts", "event_stream_generator", "event_ingestor")}

    @staticmethod
    def _connect_llm(operator_attributes):
        url = operator_attributes.get("op_event_llm_url")
        if url in (None, "") or (isinstance(url, float) and math.isnan(url)):
            return None
        run_system = importlib.import_module("run_system")  # src/run_system.py
        model = operator_attributes.get("op_event_llm_model") or None
        backend = run_system.install_llm_link(str(url), "remote", model)
        try:
            run_system.check_link(backend)
        except SystemExit as error:
            raise RuntimeError(str(error)) from None
        return backend

    def _llm_counts(self):
        if self.llm is None:
            return dict(llm_calls=0, llm_errors=0, llm_memo_hits=0, llm_failed=0)
        return dict(llm_calls=getattr(self.llm, "call_count", 0), llm_errors=getattr(self.llm, "error_count", 0),
                    llm_memo_hits=getattr(self.llm, "memo_hits", 0),
                    llm_failed=int(self.ingestor.stats.get("llm_failed", 0)))

    # --------------------------------------------------------------- demand
    def _event_table(self, values):
        return [{"start_time": pd.Timestamp(values["end_time"]) - self.duration,
                 "location_id": int(values["location"]), "expected_attendance": float(values["magnitude"])}]

    def _demand(self, events, state):
        """Baseline forecast plus P(exists) * uplift of each event, per FleetPy zone:
        a vector for one period, or (slots, zones) for the look-ahead optimizer."""
        period = self.list_horizons[1]
        start = (state.time - self.zone_system.start_date).total_seconds()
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
        return out if self.optimizer_kind == "lookahead" else out[0]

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
            stream = self.generator.generate(ev, now, end, self.event_errors.get(ev.event_id), seed=self.seed + 1000 * k)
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
        new = []
        while self.n_ingested < len(self.reports) and self.reports[self.n_ingested].timestamp <= now:
            new.append(self.reports[self.n_ingested])
            self.n_ingested += 1
        if new:
            self.ingestor.ingest(new)
        return len(new)

    def determine_and_create_repositioning_plans(self, sim_time, lock=None):
        # RepositioningBase only: advance the forecaster, then plan here.
        super(GreedyZoneRepositioning, self).determine_and_create_repositioning_plans(sim_time, lock)
        lock = self.lock_repo_assignments if lock is None else lock
        horizon = self.list_horizons[1]
        end = sim_time + horizon
        now = self.zone_system.start_date + pd.Timedelta(seconds=float(sim_time))
        n_new = self._ingest_until(now)

        idle = {z: [] for z in self.zone_ids}
        arrivals = {z: 0 for z in self.zone_ids}
        slots = self.lookahead_slots if self.optimizer_kind == "lookahead" else 1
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
        state = PeriodState(self.step_count, now, np.array([len(idle[z]) for z in self.zone_ids], dtype=float),
                            np.array([arrivals[z] for z in self.zone_ids], dtype=float),
                            arrivals_by_slot=arrivals_by_slot if self.optimizer_kind == "lookahead" else None,
                            trip_shares=shares)
        spent_before = self.controller.spent
        plan, signals, log = self.controller.run_step(state, self.link)
        step_spend = self.controller.spent - spent_before   # dollars paid for checks this period
        self.step_count += 1

        moves = [ZoneMove(self.zone_ids[i], self.zone_ids[j], int(plan[i, j]))
                 for i, j in zip(*np.nonzero(plan)) if i != j]
        changed, records = [], []
        for move in sorted(moves, key=lambda m: (travel[self.zone_ids.index(m.origin_zone),
                                                         self.zone_ids.index(m.destination_zone)],
                                                  m.origin_zone, m.destination_zone)):
            candidates = []
            for vehicle in idle[move.origin_zone]:
                _, tt, distance = self.routing_engine.return_travel_costs_1to1(
                    vehicle.pos, positions[move.destination_zone])
                if math.isfinite(tt) and 0 <= tt <= horizon:
                    candidates.append((tt, vehicle.vid, distance, vehicle))
            assigned = 0
            for tt, vid, distance, vehicle in sorted(candidates):
                if assigned >= move.count:
                    break
                if self.fleetctrl.veh_plans[vid].list_plan_stops or vehicle.pax:
                    continue
                stop = RoutingTargetPlanStop(positions[move.destination_zone], locked=lock,
                                             planstop_state=G_PLANSTOP_STATES.REPO_TARGET)
                vplan = VehiclePlan(vehicle, sim_time, self.routing_engine, [stop])
                if not vplan.is_feasible():
                    continue
                self.fleetctrl.assign_vehicle_plan(vehicle, vplan, sim_time)
                if lock:
                    self.fleetctrl.lock_current_vehicle_plan(vid)
                idle[move.origin_zone].remove(vehicle)
                changed.append(vid)
                assigned += 1
                records.append(dict(sim_time=sim_time, vehicle_id=vid, origin_zone=move.origin_zone,
                                    destination_zone=move.destination_zone,
                                    destination_node=self.centroids[move.destination_zone],
                                    travel_time=tt, distance=distance, locked=lock))

        self._append(self.moves_file, records, ["sim_time", "vehicle_id", "origin_zone", "destination_zone",
                                              "destination_node", "travel_time", "distance", "locked"])
        self._append(self.decisions_file, [dict(
            sim_time=sim_time, horizon_end=end, policy=self.controller.cfg.policy, reports_ingested=n_new,
            events=len(log.events), optimizer=self.optimizer_kind,
            forecast_requests=float(np.atleast_2d(log.predicted_demand)[0].sum()),
            idle=int(state.idle.sum()), arrivals=int(state.arrivals.sum()), predicted_cost=log.predicted_cost,
            planned_moves=int(sum(m.count for m in moves)), assigned_moves=len(changed),
            verifications_used=self.controller.used, check_cost=step_spend,
            check_spend_total=self.controller.spent, objective=log.predicted_cost + step_spend, extractor="llm" if self.llm is not None else "regex",
            **self._llm_counts())],
            ["sim_time", "horizon_end", "policy", "reports_ingested", "events", "optimizer", "forecast_requests", "idle",
             "arrivals", "predicted_cost", "planned_moves", "assigned_moves", "verifications_used", "check_cost",
             "check_spend_total", "objective", "extractor",
             "llm_calls", "llm_errors", "llm_memo_hits", "llm_failed"])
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
                                             n_reports=self._evidence(eid)[0], sources=self._evidence(eid)[1])
                                        for eid, e in log.events.items()],
                     ["sim_time", "event_id", "status", "exists", "location", "end_time", "magnitude", "missing",
                      "stake_location", "stake_end_time", "stake_magnitude", "stake_exists", "commit", "commit_weight",
                      "n_reports", "sources"])
        return changed
