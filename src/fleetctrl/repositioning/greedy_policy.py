"""Solver-free zone policy, independent of FleetPy vehicle objects.

All zone identifiers are FleetPy zone IDs. Matrix row/column order is zone_ids.
Available supply includes idle vehicles and known arrivals within the horizon.
Only idle supply may be dispatched. One forecast request consumes weight units
of target supply; this is a baseline approximation, not a pooling prediction.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ZoneMove:
    origin_zone: int
    destination_zone: int
    count: int


def decide(zone_ids, travel_times, idle_counts, available_supply, demand,
           weight=1.0, max_travel_time=900):
    """Return deterministic greedy flows; no inputs are mutated.

    Keep ceil(weight * demand) vehicles locally. Fill integer shortages along
    the shortest reachable interzone arcs, breaking ties by zone identifiers.
    This does not solve a global optimum or repeatedly relay incoming vehicles.
    """
    if not math.isfinite(weight) or weight < 0 or max_travel_time <= 0:
        raise ValueError("Nonnegative finite weight and positive travel horizon required")
    if len(set(zone_ids)) != len(zone_ids) or len(travel_times) != len(zone_ids):
        raise ValueError("Unique zone IDs and matching square matrix required")
    surplus, shortage = {}, {}
    for zone in zone_ids:
        idle, available, forecast = idle_counts.get(zone, 0), available_supply.get(zone, 0), demand.get(zone, 0)
        if any(not math.isfinite(x) or x < 0 for x in (idle, available, forecast)):
            raise ValueError("Supply and demand must be finite and nonnegative")
        if idle != int(idle) or available < idle:
            raise ValueError("Idle counts must be integer and included in available supply")
        target = math.ceil(weight * forecast)
        surplus[zone] = min(int(idle), max(0, math.floor(available - target)))
        shortage[zone] = max(0, math.ceil(target - available))
    arcs = []
    for i, origin in enumerate(zone_ids):
        if len(travel_times[i]) != len(zone_ids):
            raise ValueError("Matching square matrix required")
        for j, destination in enumerate(zone_ids):
            tt = travel_times[i][j]
            if origin != destination and math.isfinite(tt) and 0 <= tt <= max_travel_time:
                arcs.append((tt, origin, destination))
    moves = []
    for _, origin, destination in sorted(arcs):
        count = min(surplus[origin], shortage[destination])
        if count:
            moves.append(ZoneMove(origin, destination, count))
            surplus[origin] -= count
            shortage[destination] -= count
    return moves
