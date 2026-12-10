"""Regret pricing with the team's optimizer, src/OptimizerRT.py.

OptimizerRT is a one-period transportation LP over the taxi zones:

    min  sum_ij miles_ij X_ij + sum_j fare_j U_j
    s.t. sum_j X_ij <= start_i,   sum_i X_ij + U_j = end_j

The pricer does not change that model. It only chooses its inputs, so that one solve answers
"how should the fleet stand when this event's riders appear?":

  * the period priced is the slot in the look-ahead window where the event adds the most
    riders (set by focus() before each event is priced); with slots="all", every slot where the
    event adds riders is priced by its own OptimizerRT solve and the costs are added up, so an
    event whose riders are spread over an hour is not priced on its busiest 15 minutes alone;
  * start_i = idle taxis now + taxis expected to free up in zone i before that slot;
  * end_j   = forecast riders in zone j in that slot (rounded up, as OptimizerRT's counts are);
  * lead time: a move longer than the minutes left before that slot (at least one 15-minute
    period) cannot arrive in time, so its distance is set to a prohibitive value. The later the
    decision, the fewer moves are possible and the higher the cost of having guessed wrong.

Two backends solve the same model:

  backend="file"  executes src/OptimizerRT.py itself (cvxpy) with these inputs in place of its
                  CSV files and variables. Slow (one cvxpy build per solve).
  backend="port"  TransportOptimizer (event_aware_policy.py), the SciPy HiGHS port of the same LP.
                  test_verification_rework.py checks that both return the same optimal cost.

evaluate() prices a fixed plan under another demand: moving cost of the plan plus the fare of
every rider the resulting taxi positions cannot serve. That is the objective of OptimizerRT
for a given X, with U = unmet riders.
"""
from __future__ import annotations

import contextlib
import io
import math
from pathlib import Path
from typing import Optional

import numpy as np

SLOT_SECONDS = 900.0
FORBIDDEN_MILES = 1.0e4          # a move that cannot arrive in time costs more than any fare


def _find_optimizer_rt() -> Optional[Path]:
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "src" / "OptimizerRT.py"
        if cand.exists():
            return cand
    return None


class OptimizerRTFile:
    """Runs src/OptimizerRT.py unchanged on given arrays and returns its X and U."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else _find_optimizer_rt()
        if self.path is None or not self.path.exists():
            raise FileNotFoundError("src/OptimizerRT.py not found")
        self.code = compile(self.path.read_text(), str(self.path), "exec")

    def solve(self, start, end, miles, fare):
        import pandas as pd
        start = np.asarray(start, int)
        end = np.asarray(end, int)
        frames = {"SampleStart.csv": pd.DataFrame({"zone": np.arange(len(start)), "count": start}),
                  "sampleEnd.csv": pd.DataFrame({"zone": np.arange(len(end)), "count": end})}
        real_read_csv = pd.read_csv

        def read_csv(path, *a, **k):
            name = Path(str(path)).name
            return frames[name].copy() if name in frames else real_read_csv(path, *a, **k)

        g = {"__name__": "OptimizerRT", "distance_matrix": np.asarray(miles, float) * 5280.0,
             "fare_data": np.asarray(fare, float)}
        pd.read_csv = read_csv
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(self.code, g)
        finally:
            pd.read_csv = real_read_csv
        if g["prob"].status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"OptimizerRT.py: {g['prob'].status}")
        return np.round(g["X"].value), np.round(g["U"].value), float(g["prob"].value)


class OptimizerRTPricer:
    """Pricing optimizer for EventAwareController.commit_regret, built on OptimizerRT."""

    def __init__(self, miles, fare, travel_time_sec, horizon_slots=6, backend="port", path=None, slots="peak"):
        self.miles = np.asarray(miles, float)
        self.fare = np.asarray(fare, float)
        self.tt = np.asarray(travel_time_sec, float)
        self.Z, self.H = len(self.fare), int(horizon_slots)
        if backend not in ("port", "file"):
            raise ValueError("backend must be 'port' or 'file'")
        self.backend = backend
        if slots not in ("peak", "all"):
            raise ValueError("slots must be 'peak' or 'all'")
        self.slots_mode = slots
        self.slots = [0]
        self.file = OptimizerRTFile(path) if backend == "file" else None
        self.slot = 0
        self._cache = {}

    # The controller calls focus(extra) with the event's extra riders per (slot, zone) before pricing.
    def focus(self, extra) -> None:
        e = np.asarray(extra, float)
        e = e[None, :] if e.ndim == 1 else e
        tot = e.sum(axis=1)
        self.slot = int(np.argmax(tot)) if tot.max() > 0 else 0
        if self.slots_mode == "all" and tot.max() > 0:
            self.slots = [int(k) for k in np.flatnonzero(tot > 1e-9)]
        else:
            self.slots = [self.slot]

    def _each_slot(self, fn):
        keep = self.slot
        try:
            out = []
            for k in self.slots:
                self.slot = k
                out.append(fn())
            return out
        finally:
            self.slot = keep

    def _slot_demand(self, demand) -> np.ndarray:
        D = np.asarray(demand, float)
        D = D[None, :] if D.ndim == 1 else D
        return D[min(self.slot, len(D) - 1)]

    def required(self, demand, state) -> np.ndarray:
        return np.concatenate(self._each_slot(lambda: self._required_one(demand)))

    def _required_one(self, demand) -> np.ndarray:
        return np.ceil(np.maximum(self._slot_demand(demand), 0.0) - 1e-9)

    def _start(self, state) -> np.ndarray:
        start = np.asarray(state.idle, float).copy()
        arr = getattr(state, "arrivals_by_slot", None)
        if arr is not None:
            start += np.asarray(arr, float)[: self.slot + 1].sum(axis=0)
        else:
            start += np.asarray(state.arrivals, float)
        return np.floor(start + 1e-9)

    def _miles(self) -> np.ndarray:
        lead = max(1, self.slot) * SLOT_SECONDS          # at least one period to move
        m = self.miles.copy()
        m[self.tt > lead] = FORBIDDEN_MILES
        np.fill_diagonal(m, 0.0)
        return m

    def solve(self, state, demand):
        """One OptimizerRT plan per priced slot (a dict slot -> X) and its cost."""
        plan = dict(zip(self.slots, self._each_slot(lambda: self._solve_one(state, demand))))
        return plan, self.evaluate(plan, demand, state)

    def _solve_one(self, state, demand):
        start, end, miles = self._start(state), self._required_one(demand), self._miles()
        key = (self.slot, start.tobytes(), end.tobytes())
        if key not in self._cache:
            if self.backend == "file":
                X, U, _ = self.file.solve(start, end, miles, self.fare)
            else:
                X = self._port_solve(start, end, miles)
            self._cache[key] = X
        return self._cache[key].copy()

    def _port_solve(self, start, end, miles):
        from src.fleetctrl.repositioning.event_aware_policy import PeriodState, TransportOptimizer
        opt = TransportOptimizer(miles, self.fare, np.zeros_like(miles), 0.0, cost_per_mile=1.0)
        plan, _ = opt.solve(PeriodState(0, None, start, np.zeros(self.Z)), end)
        return plan

    def evaluate(self, plan, demand, state) -> float:
        """OptimizerRT's objective for a fixed X: miles driven + fares of riders left unserved,
        added up over the priced slots."""
        if not isinstance(plan, dict):
            plan = {self.slot: plan}
        return float(sum(self._each_slot(lambda: self._evaluate_one(plan[self.slot], demand, state))))

    def _evaluate_one(self, plan, demand, state) -> float:
        plan = np.asarray(plan, float)
        start = self._start(state)
        miles = self._miles()
        moved = plan.copy()
        np.fill_diagonal(moved, 0.0)
        at = start - moved.sum(axis=1) + moved.sum(axis=0)      # taxis in each zone after the moves
        unmet = np.maximum(self._required_one(demand) - at, 0.0)
        return float((miles * moved).sum() + (self.fare * unmet).sum())
