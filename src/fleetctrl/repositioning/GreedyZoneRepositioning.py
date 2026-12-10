"""FleetPy adapter for the replaceable solver-free greedy zone policy."""
import csv
import math
from pathlib import Path

from src.fleetctrl.repositioning.RepositioningBase import RepositioningBase
from src.fleetctrl.repositioning.greedy_policy import decide
from src.fleetctrl.planning.VehiclePlan import VehiclePlan, RoutingTargetPlanStop
from src.misc.globals import G_PLANSTOP_STATES


INPUT_PARAMETERS_GreedyZoneRepositioning = {
    "doc": "Greedy movement of surplus idle vehicles toward forecast zonal shortages; no solver.",
    "inherit": "RepositioningBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": ["op_weight_on_fc"],
    "mandatory_modules": ["op_fc_type"], "optional_modules": [],
}


class GreedyZoneRepositioning(RepositioningBase):
    def __init__(self, fleetctrl, operator_attributes, dir_names, solver=None):
        super().__init__(fleetctrl, operator_attributes, dir_names, solver=solver)
        self.weight = float(operator_attributes.get("op_weight_on_fc", 1.0))
        if len(self.list_horizons) != 2 or self.list_horizons[0] != 0 or self.list_horizons[1] <= 0:
            raise ValueError("GreedyZoneRepositioning requires op_repo_horizons: [0, positive_seconds]")
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("op_weight_on_fc must be finite and nonnegative")
        self.zone_ids = sorted(z for z in self.zone_system.get_all_zones() if z >= 0)
        # Fixed, deterministic representatives; never redraw centroids per query.
        self.centroids = {}
        for zone in self.zone_ids:
            candidates = (self.zone_system.zone_centroids or {}).get(zone, [])
            if not candidates:
                raise ValueError(f"No centroid node for zone {zone}")
            self.centroids[zone] = min(candidates)
        self.moves_file = Path(self.output_dir) / f"4-{fleetctrl.op_id}_greedy_moves.csv"
        self.decisions_file = Path(self.output_dir) / f"4-{fleetctrl.op_id}_greedy_decisions.csv"

    @staticmethod
    def _append(path, rows, fields):
        exists = path.exists()
        with path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if not exists:
                writer.writeheader()
            writer.writerows(rows)

    def prepare_booking_plan(self, vehicle, plan, sim_time):
        """Cancel optional repositioning stops when a passenger books this vehicle.

        Work on a copy and retain the original feasible booking plan if removing
        waypoints unexpectedly breaks a constraint. Locked commitments survive.
        """
        stops = [stop for stop in plan.list_plan_stops
                 if not (stop.get_state() == G_PLANSTOP_STATES.REPO_TARGET
                         and not stop.is_locked() and not stop.is_locked_end()
                         and not stop.get_list_boarding_rids()
                         and not stop.get_list_alighting_rids())]
        if len(stops) == len(plan.list_plan_stops):
            return plan
        candidate = plan.copy()
        candidate.list_plan_stops = [stop.copy() for stop in stops]
        if candidate.update_tt_and_check_plan(vehicle, sim_time, self.routing_engine):
            return candidate
        return plan

    def determine_and_create_repositioning_plans(self, sim_time, lock=None):
        super().determine_and_create_repositioning_plans(sim_time, lock)
        lock = self.lock_repo_assignments if lock is None else lock
        horizon = self.list_horizons[1]
        end = sim_time + horizon
        demand = self._get_demand_forecasts(sim_time, end)
        idle = {z: [] for z in self.zone_ids}
        supply = {z: 0 for z in self.zone_ids}
        # Count only actual vehicles. Historical trip-destination forecasts are
        # not extra fleet supply and would double-count known scheduled arrivals.
        for vehicle in self.fleetctrl.sim_vehicles:
            plan = self.fleetctrl.veh_plans[vehicle.vid]
            if not plan.list_plan_stops:
                zone = self.zone_system.get_zone_from_pos(vehicle.pos)
                if zone in idle and not vehicle.pax:
                    idle[zone].append(vehicle)
                    supply[zone] += 1
            else:
                stop = plan.list_plan_stops[-1]
                zone = self.zone_system.get_zone_from_pos(stop.get_pos())
                arrival, departure = stop.get_planned_arrival_and_departure_time()
                available_at = departure if departure is not None else arrival
                if zone in supply and available_at is not None and sim_time <= available_at < end:
                    supply[zone] += 1
        positions = {z: (self.centroids[z], None, None) for z in self.zone_ids}
        # Refresh each decision so traffic updates are reflected.
        matrix = [[self.routing_engine.return_travel_costs_1to1(positions[o], positions[d])[1]
                   for d in self.zone_ids] for o in self.zone_ids]
        moves = decide(self.zone_ids, matrix, {z: len(v) for z, v in idle.items()},
                       supply, demand, self.weight, horizon)
        changed, records = [], []
        for move in moves:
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
                # A fresh plan is safe only for vehicles still having no tasks.
                if self.fleetctrl.veh_plans[vid].list_plan_stops or vehicle.pax:
                    continue
                stop = RoutingTargetPlanStop(positions[move.destination_zone], locked=lock,
                                             planstop_state=G_PLANSTOP_STATES.REPO_TARGET)
                plan = VehiclePlan(vehicle, sim_time, self.routing_engine, [stop])
                if not plan.is_feasible():
                    continue
                self.fleetctrl.assign_vehicle_plan(vehicle, plan, sim_time)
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
        self._append(self.decisions_file, [dict(sim_time=sim_time, horizon_end=end,
                     forecast_requests=sum(demand.values()), available_supply=sum(supply.values()),
                     planned_moves=sum(m.count for m in moves), assigned_moves=len(changed))],
                     ["sim_time", "horizon_end", "forecast_requests", "available_supply", "planned_moves", "assigned_moves"])
        return changed
