"""Surge repositioning informed by the event verification controller (the integrated architecture).

    event_processing (ingestor) --beliefs--> verification controller --believed events--> forecaster
                                <--verify--                                                   |
                                                                 surge repositioner <--forecast--+
                                                                        |
                                                                  vehicle moves

The controller (src/fleetctrl/event_control/EventVerificationController.py, controller_step) runs every op_event_timestep seconds (default 900).
It reads the ingestor's beliefs, asks the trusted source to verify an event when the check is worth its cost,
drops or accepts events, and chooses a commitment weight w for each (regret rule; OptimizerRT prices the
regret). It does not move any vehicle. The believed events are handed to the forecaster:

    forecaster.set_events([{start_time: end_time - event_duration,
                            location_id: TLC zone,
                            expected_attendance: magnitude * w}, ...])

and ReservedSurgeRepositioning, unchanged, plans on get_trip_departure_forecasts(), which now includes the
believed events. Events with w = 0 (dropped, insignificant, implausible, over, or not yet committed) are
left out. The flow is one way: the surge repositioner never sends anything back to the controller.

EventInformedGreedyRepositioning is the same with GreedyZoneRepositioning as the repositioner.

Parameters: every op_event_* key of EventVerificationController (op_event_scenario_path is mandatory), the
surge keys of ReservedSurgeRepositioning, and
  op_event_timestep   seconds between controller steps (default 900; a multiple of op_repo_timestep).
                      The controller prices one period of this length, so it is independent of
                      op_repo_horizons, which the surge repositioner uses.
Requires op_fc_type: XGBoostDemandForecast (what-if event demand and set_events).

Output, besides the controller's 4-<op>_event_*.csv files: 4-<op>_event_forecast_table.csv, the event
table handed to the forecaster at every controller step.
"""
import math
from pathlib import Path

import pandas as pd

from src.fleetctrl.repositioning.ReservedSurgeRepositioning import ReservedSurgeRepositioning
from src.fleetctrl.event_control.EventVerificationController import EVENT_CONTROLLER_PARAMETERS, EventVerificationController
from src.fleetctrl.repositioning.GreedyZoneRepositioning import GreedyZoneRepositioning

INPUT_PARAMETERS_EventInformedSurgeRepositioning = {
    "doc": __doc__,
    "inherit": "ReservedSurgeRepositioning",
    "input_parameters_mandatory": ["op_event_scenario_path"],
    "input_parameters_optional": ["op_event_timestep"] + list(EVENT_CONTROLLER_PARAMETERS),
    "mandatory_modules": ["op_fc_type"], "optional_modules": [],
}


class EventInformedMixin:
    """Runs the controller and hands its believed events to the forecaster before the base repositioner plans.
    Combine with any forecast-reading repositioner: class X(EventInformedMixin, SomeRepositioning)."""

    def __init__(self, fleetctrl, operator_attributes, dir_names, solver=None):
        super().__init__(fleetctrl, operator_attributes, dir_names, solver)
        if not hasattr(self.zone_system, "set_events"):
            raise ValueError(f"{type(self).__name__} requires op_fc_type: XGBoostDemandForecast")
        self.event_timestep = float(operator_attributes.get("op_event_timestep") or 900)
        repo_step = operator_attributes.get("op_repo_timestep")
        if not math.isfinite(self.event_timestep) or self.event_timestep <= 0:
            raise ValueError("op_event_timestep must be positive")
        if repo_step and (self.event_timestep % float(repo_step)) != 0:
            raise ValueError("op_event_timestep must be a multiple of op_repo_timestep")
        # The controller shares this repositioner's forecaster, so set_events() reaches the repositioner.
        self.controller_module = EventVerificationController(fleetctrl, self.zone_system, operator_attributes,
                                                             dir_names, period=self.event_timestep)
        self.next_controller_time = None
        self.event_table = []
        self.table_file = Path(self.output_dir) / f"4-{fleetctrl.op_id}_event_forecast_table.csv"

    def _believed_events(self, hand):
        """The forecaster's event table from the controller's handoff: committed events, attendance scaled by w."""
        table = []
        for event_id, e in sorted(hand.events.items()):
            weight = float(e.get("weight") or 0.0)
            if weight <= 0 or e.get("status") == "dropped":
                continue
            row = self.controller_module._event_table(e)[0]
            row["expected_attendance"] = float(row["expected_attendance"]) * weight
            row["event_id"], row["weight"] = event_id, weight
            table.append(row)
        return table

    def determine_and_create_repositioning_plans(self, sim_time, lock=None):
        if self.next_controller_time is None or sim_time >= self.next_controller_time:
            step = self.controller_module.controller_step(sim_time)
            table = self._believed_events(step["hand"])
            forecaster_rows = [{k: r[k] for k in ("start_time", "location_id", "expected_attendance")} for r in table]
            if forecaster_rows != [{k: r[k] for k in ("start_time", "location_id", "expected_attendance")}
                                   for r in self.event_table]:
                self.zone_system.set_events(forecaster_rows)
            self.event_table = table
            self.controller_module._append(
                self.table_file,
                [dict(sim_time=sim_time, event_id=r["event_id"], location_id=r["location_id"],
                      start_time=pd.Timestamp(r["start_time"]).isoformat(), weight=r["weight"],
                      expected_attendance=round(r["expected_attendance"], 1)) for r in table]
                or [dict(sim_time=sim_time, event_id="", location_id="", start_time="", weight=0.0,
                         expected_attendance=0.0)],
                ["sim_time", "event_id", "location_id", "start_time", "weight", "expected_attendance"])
            base = self.next_controller_time if self.next_controller_time is not None else sim_time
            self.next_controller_time = base + self.event_timestep
            while self.next_controller_time <= sim_time:
                self.next_controller_time += self.event_timestep
        return super().determine_and_create_repositioning_plans(sim_time, lock)


class EventInformedSurgeRepositioning(EventInformedMixin, ReservedSurgeRepositioning):
    """The integrated architecture (default): Surge Reservation planning on the controller-informed forecast."""


class EventInformedGreedyRepositioning(EventInformedMixin, GreedyZoneRepositioning):
    """Comparison: the greedy zone repositioner planning on the controller-informed forecast."""


INPUT_PARAMETERS_EventInformedGreedyRepositioning = dict(INPUT_PARAMETERS_EventInformedSurgeRepositioning,
                                                         inherit="GreedyZoneRepositioning")
