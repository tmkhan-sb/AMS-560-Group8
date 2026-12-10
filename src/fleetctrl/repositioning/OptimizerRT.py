"""OptimizerRT: the single-period taxi repositioning LP (originally src/OptimizerRT.py).

One 15-minute repositioning period:
    min  sum_ij cost_per_mile * miles_ij * X_ij + sum_j fare_j * U_j
    s.t. sum_j X_ij <= idle_i                       (only idle taxis move)
         sum_i X_ij + U_j == required_j             (served + unmet = needed)
where required_j = max(0, ceil(weight * demand_j) - arrivals_j), and arcs longer
than `max_travel_time` are excluded. The constraint matrix is totally
unimodular, so a vertex solution (dual simplex) is integral. Solved with SciPy
HiGHS.

Used by event_aware_policy.py (EventAwareController and the decision-aware
what-if regret) and EventAwareRepositioning.py. `state` is any object with
`idle` and `arrivals` arrays in zone order, such as event_aware_policy.PeriodState.
"""
import hashlib
import math
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


class TransportOptimizer:
    """OptimizerRT.py as a reusable class: solve() and evaluate() a fixed plan."""

    def __init__(self, miles, fare, travel_time, max_travel_time, cost_per_mile=1.0, weight=1.0):
        self.miles = np.asarray(miles, dtype=float)
        self.fare = np.asarray(fare, dtype=float)
        tt = np.asarray(travel_time, dtype=float)
        Z = len(self.fare)
        if self.miles.shape != (Z, Z) or tt.shape != (Z, Z):
            raise ValueError("Distance and travel-time matrices must be Z x Z")
        if not (np.isfinite(self.miles).all() and np.isfinite(self.fare).all()) or (self.fare < 0).any():
            raise ValueError("Distances and fares must be finite; fares nonnegative")
        if not math.isfinite(weight) or weight < 0 or cost_per_mile < 0:
            raise ValueError("Nonnegative finite weight and cost per mile required")
        self.Z, self.weight = Z, float(weight)
        ok = (np.isfinite(tt) & (tt >= 0) & (tt <= max_travel_time)) | np.eye(Z, dtype=bool)
        self.ai, self.aj = np.nonzero(ok)
        self.arc_cost = cost_per_mile * self.miles[self.ai, self.aj]
        self.arc_cost[self.ai == self.aj] = 0.0
        self.move_cost = cost_per_mile * self.miles.copy()
        np.fill_diagonal(self.move_cost, 0.0)
        self._cache: Dict[str, Tuple[np.ndarray, float]] = {}

    def required(self, demand, state) -> np.ndarray:
        need = np.ceil(self.weight * np.maximum(np.asarray(demand, dtype=float), 0.0) - 1e-9)
        return np.maximum(need - state.arrivals, 0.0)

    def solve(self, state, demand) -> Tuple[np.ndarray, float]:
        req, idle = self.required(demand, state), np.asarray(state.idle, dtype=float)
        key = hashlib.md5(np.concatenate([req, idle]).tobytes()).hexdigest()
        if key not in self._cache:
            Z, nA = self.Z, len(self.ai)
            arcs = np.arange(nA)
            # Supply: sum_j X_ij <= idle_i
            A_ub = coo_matrix((np.ones(nA), (self.ai, arcs)), shape=(Z, nA + Z)).tocsr()
            # Demand: sum_i X_ij + U_j == required_j
            A_eq = coo_matrix((np.ones(nA + Z), (np.concatenate([self.aj, np.arange(Z)]),
                                                 np.concatenate([arcs, nA + np.arange(Z)]))),
                              shape=(Z, nA + Z)).tocsr()
            c = np.concatenate([self.arc_cost, self.fare])
            res = linprog(c, A_ub=A_ub, b_ub=idle, A_eq=A_eq, b_eq=req, bounds=(0, None), method="highs-ds")
            if res.status != 0:
                raise RuntimeError(f"OptimizerRT LP failed: {res.message}")
            plan = np.zeros((Z, Z))
            plan[self.ai, self.aj] = np.rint(res.x[:nA])
            self._cache[key] = (plan, self.evaluate(plan, demand, state))
        plan, cost = self._cache[key]
        return plan.copy(), cost

    def evaluate(self, plan, demand, state) -> float:
        """Cost of a fixed plan if demand turns out to be `demand`: moving cost
        plus fares lost where taxis after the moves fall short."""
        moves = np.array(plan, dtype=float)
        np.fill_diagonal(moves, 0.0)
        supply = np.asarray(state.idle, dtype=float) - moves.sum(axis=1) + moves.sum(axis=0)
        unmet = np.maximum(self.required(demand, state) - supply, 0.0)
        return float((self.move_cost * moves).sum() + (self.fare * unmet).sum())


# The name used in the report and the original project code.
OptimizerRT = TransportOptimizer
