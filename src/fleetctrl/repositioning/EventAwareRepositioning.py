"""FleetPy repositioning method in which the event verification controller moves the taxis itself.

Comparison variant. Each step the controller (src/fleetctrl/event_control/EventVerificationController.py)
runs, and the off-diagonal moves of its OptimizerRT plan (or, with op_event_executor "greedy",
greedy_policy.decide on the desired demand) are dispatched to the nearest idle vehicles, exactly as
GreedyZoneRepositioning does. The integrated architecture is EventInformedSurgeRepositioning, in which
the controller informs the surge repositioner instead.

Requires op_fc_type: XGBoostDemandForecast and op_repo_horizons: [0, period]. The op_event_* keys are
documented in EventVerificationController.py.
"""
import math

import numpy as np

from src.fleetctrl.event_control.EventVerificationController import EVENT_CONTROLLER_PARAMETERS, EventVerificationController
from src.fleetctrl.repositioning.GreedyZoneRepositioning import GreedyZoneRepositioning
from src.fleetctrl.repositioning.greedy_policy import ZoneMove, decide
from src.fleetctrl.planning.VehiclePlan import VehiclePlan, RoutingTargetPlanStop
from src.misc.globals import G_PLANSTOP_STATES

INPUT_PARAMETERS_EventAwareRepositioning = {
    "doc": __doc__,
    "inherit": "GreedyZoneRepositioning",
    "input_parameters_mandatory": ["op_event_scenario_path"],
    "input_parameters_optional": list(EVENT_CONTROLLER_PARAMETERS),
    "mandatory_modules": ["op_fc_type"], "optional_modules": [],
}


class EventAwareRepositioning(GreedyZoneRepositioning):
    def __init__(self, fleetctrl, operator_attributes, dir_names, solver=None):
        super().__init__(fleetctrl, operator_attributes, dir_names, solver=solver)
        self.ctrl = EventVerificationController(fleetctrl, self.zone_system, operator_attributes, dir_names,
                                                period=self.list_horizons[1])

    def determine_and_create_repositioning_plans(self, sim_time, lock=None):
        lock = self.lock_repo_assignments if lock is None else lock
        super(GreedyZoneRepositioning, self).determine_and_create_repositioning_plans(sim_time, lock)
        c = self.ctrl.controller_step(sim_time)
        plan, log, desired, idle, arrivals = c["plan"], c["log"], c["desired"], c["idle"], c["arrivals"]
        travel, positions, state, step_spend = c["travel"], c["positions"], c["state"], c["step_spend"]
        n_new, horizon, end = c["n_new"], c["horizon"], c["end"]
        if self.ctrl.executor == "greedy":
            # A repositioner that sees only the desired demand and the fleet (no beliefs, no optimizer).
            supply = {z: len(idle[z]) + arrivals[z] for z in self.zone_ids}
            moves = decide(self.zone_ids, travel.tolist(), {z: len(v) for z, v in idle.items()}, supply,
                           {z: float(desired[i]) for i, z in enumerate(self.zone_ids)}, self.weight, horizon)
        else:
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

        self._append(self.ctrl.moves_file, records, ["sim_time", "vehicle_id", "origin_zone", "destination_zone",
                                              "destination_node", "travel_time", "distance", "locked"])
        self._append(self.ctrl.decisions_file, [dict(
            sim_time=sim_time, horizon_end=end, policy=self.ctrl.controller.cfg.policy, reports_ingested=n_new,
            events=len(log.events), optimizer=self.ctrl.optimizer_kind,
            forecast_requests=float(np.atleast_2d(log.predicted_demand)[0].sum()),
            idle=int(state.idle.sum()), arrivals=int(state.arrivals.sum()), predicted_cost=log.predicted_cost,
            planned_moves=int(sum(m.count for m in moves)), assigned_moves=len(changed),
            verifications_used=self.ctrl.controller.used, check_cost=step_spend,
            check_spend_total=self.ctrl.controller.spent, objective=log.predicted_cost + step_spend, executor=self.ctrl.executor,
            extractor="llm" if self.ctrl.llm is not None else "parser",
            **self.ctrl._llm_counts())],
            ["sim_time", "horizon_end", "policy", "reports_ingested", "events", "optimizer", "forecast_requests", "idle",
             "arrivals", "predicted_cost", "planned_moves", "assigned_moves", "verifications_used", "check_cost",
             "check_spend_total", "objective", "executor", "extractor",
             "llm_calls", "llm_errors", "llm_memo_hits", "llm_failed", "llm_retries", "llm_skipped"])
        return changed
