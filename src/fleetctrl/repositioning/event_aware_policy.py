"""Decision-aware event controller, independent of FleetPy vehicle objects.

Ported from Controller/fleet_controller (FleetController, IngestorLink,
FixedBeliefs) and src/OptimizerRT.py. Arrays follow `zone_ids` order; event
locations in beliefs are TLC zone IDs and are handled only by `demand_fn`.

Optimizer (OptimizerRT.py, one repositioning period):
    min  sum_ij cost_per_mile * miles_ij * X_ij + sum_j fare_j * U_j
    s.t. sum_j X_ij <= idle_i                       (only idle taxis move)
         sum_i X_ij + U_j == required_j             (served + unmet = needed)
where required_j = max(0, ceil(weight * demand_j) - arrivals_j), and arcs longer
than `max_travel_time` are excluded. The constraint matrix is totally
unimodular, so a vertex solution (dual simplex) is integral. Solved with SciPy
HiGHS instead of cvxpy; the model is unchanged.

Controller (fleet_controller): one belief per event, missing end time or size
hedged with prior values, and every event's value of information measured as
expected regret by re-solving the optimizer. Signals: focus, verify, accept,
drop, request_missing. decision_aware can also verify existence ("exists"), with
the existence stake (expected regret over event / no event) as its value. Policies: none, generic, confidence, decision_aware.
Changes from fleet_controller: one 15-minute period instead of the 60-minute
LP look-ahead (OptimizerRT is single-period); demand comes from FleetPy's
forecaster via `demand_fn`, so the residual blend and the dropoff shares from
the original processed inputs are not used; regret is evaluated in closed form.
"""
import copy
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

ATTRS = ("location", "end_time", "magnitude")
POLICIES = ("none", "generic", "confidence", "decision_aware")
SIGNALS = ("focus", "verify", "accept", "drop", "request_missing")
SLOT = pd.Timedelta(minutes=15)


@dataclass
class ControllerConfig:
    policy: str = "decision_aware"
    K: int = 3
    budget_per_step: int = 1
    budget_total: Optional[int] = None
    verify_cost: Dict[str, float] = field(default_factory=lambda: {a: 1.0 for a in ATTRS})  # relative cost per fact
    tau_verify: float = 25.0
    # Dollars paid for one check (a query to the trusted source), times verify_cost[fact].
    # None: tau_verify. decision_aware checks a fact only when stake - cost > 0 (net value of
    # information, Howard 1966), best net value first. Every policy pays it for every check.
    check_cost: Optional[float] = None
    # Risk tolerance r in [0, 1] (0 = cautious, 1 = bold). None: plan on expected demand,
    # P(exists) x the event's extra riders.
    # With r set, each event gets a commit level from its P(exists) after any checks:
    #   accept      P >= 0.9 - 0.2r   commit the full extra demand        (weight 1.0)
    #   half        P >= 0.7 - 0.2r   commit half of it                   (weight 0.5)
    #   hedge       P >= 0.5 - 0.2r   stage a quarter nearby              (weight 0.25)
    #   reject      otherwise         plan as if the event were not there (weight 0.0)
    risk_tolerance: Optional[float] = None
    tau_focus: float = 50.0
    tau_drop: float = 25.0
    drop_exists: float = 0.3
    accept_exists: float = 0.7
    verify_exists: bool = True         # decision_aware may also ask the trusted source "is this event real?"
    over_after_minutes: float = 60.0   # an event is "over" this long after its end (fleet_controller: 60)
    resend_every: int = 4
    prior_minutes_to_end: Tuple[int, ...] = (60, 120, 180)
    prior_magnitude: Tuple[int, ...] = (1000, 5000, 15000)

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if self.risk_tolerance is not None and not 0.0 <= float(self.risk_tolerance) <= 1.0:
            raise ValueError("risk_tolerance must be between 0 and 1")

    def commit(self, p_exists: float) -> Tuple[str, float]:
        """(commit level, demand weight) for an event believed to exist with probability p_exists."""
        if self.risk_tolerance is None:
            return "expected", float(p_exists)
        r = float(self.risk_tolerance)
        for level, cut, weight in (("accept", 0.9, 1.0), ("half", 0.7, 0.5), ("hedge", 0.5, 0.25)):
            if p_exists >= cut - 0.2 * r:
                return level, weight
        return "reject", 0.0


@dataclass
class Signal:
    kind: str
    event_id: str
    attr: Optional[str] = None
    value: Any = None
    stake: float = 0.0
    priority: int = 0
    reason: str = ""
    time: Optional[pd.Timestamp] = None
    cost: float = 0.0          # dollars paid for this check

    def __str__(self):
        what = f" {self.attr}" if self.attr else ""
        return f"{self.kind}({self.event_id}{what}, ${self.stake:,.0f}{', ' + self.reason if self.reason else ''})"


@dataclass
class ControllerLog:
    step: int
    time: pd.Timestamp
    events: Dict[str, dict]
    signals: List[Signal]
    predicted_cost: float
    predicted_demand: np.ndarray


@dataclass
class PeriodState:
    """What the controller sees at a decision time (FleetPy fills it in)."""
    step: int
    time: pd.Timestamp
    idle: np.ndarray        # dispatchable idle taxis per zone
    arrivals: np.ndarray    # taxis finishing tasks in the zone within the period
    arrivals_by_slot: Optional[np.ndarray] = None  # (H, Z) taxis freeing up per look-ahead slot
    trip_shares: Optional[np.ndarray] = None       # (Z, Z) P(dropoff zone | pickup zone)


EventsArg = List[Tuple[Dict[str, Any], float]]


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

    def required(self, demand, state: PeriodState) -> np.ndarray:
        need = np.ceil(self.weight * np.maximum(np.asarray(demand, dtype=float), 0.0) - 1e-9)
        return np.maximum(need - state.arrivals, 0.0)

    def solve(self, state: PeriodState, demand) -> Tuple[np.ndarray, float]:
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

    def evaluate(self, plan, demand, state: PeriodState) -> float:
        """Cost of a fixed plan if demand turns out to be `demand`: moving cost
        plus fares lost where taxis after the moves fall short."""
        moves = np.array(plan, dtype=float)
        np.fill_diagonal(moves, 0.0)
        supply = np.asarray(state.idle, dtype=float) - moves.sum(axis=1) + moves.sum(axis=0)
        unmet = np.maximum(self.required(demand, state) - supply, 0.0)
        return float((self.move_cost * moves).sum() + (self.fare * unmet).sum())


class LookaheadOptimizer:
    """Multi-slot version of OptimizerRT, after fleet_controller.LookaheadOptimizer.

    Plans H 15-minute slots at once; only slot 0's moves are carried out, and the
    plan is redone at the next step (rolling horizon). Variables per slot t:
    X[t, arc] taxis moved (staying is the arc i -> i) and S[t, j] riders served.
        min  sum_t sum_arcs cost_per_mile * miles * X  +  sum_t sum_j fare_j * (D[t, j] - S[t, j])
    Flow, zone z, slot t:  taxis leaving or staying at z in t =
        idle (t = 0) | taxis staying or arriving at z in t-1 - riders served at z in t-1
                       + riders served in t-1 who were dropped at z (trip_shares, one slot)
                       + moves started earlier that arrive now + taxis freeing up at z in t.
    Riders served at j in t <= taxis at j in t (staying or arriving the same slot)
    and <= demand D[t, j]. round_up="first" (default) rounds slot 0 up per zone, as
    OptimizerRT and greedy do, and keeps expected demand for later slots; "all"
    rounds every slot, "none" none. A move takes floor(travel / 15 min) slots; arcs longer
    than max_move_minutes are excluded. Differences from fleet_controller:
    distance cost in miles (OptimizerRT), drop-offs from observed trips per
    origin rather than one city-wide share, busy taxis join when they free up.
    """

    SLOT_SECONDS = 900.0

    def __init__(self, miles, fare, travel_time, horizon_slots=8, max_move_minutes=30.0, cost_per_mile=1.0,
                 weight=1.0, round_up="first"):
        self.miles = np.asarray(miles, dtype=float)
        self.fare = np.asarray(fare, dtype=float)
        tt = np.asarray(travel_time, dtype=float)
        Z = len(self.fare)
        if self.miles.shape != (Z, Z) or tt.shape != (Z, Z):
            raise ValueError("Distance and travel-time matrices must be Z x Z")
        if not (np.isfinite(self.miles).all() and np.isfinite(self.fare).all()) or (self.fare < 0).any():
            raise ValueError("Distances and fares must be finite; fares nonnegative")
        if int(horizon_slots) < 1 or not math.isfinite(weight) or weight < 0 or cost_per_mile < 0:
            raise ValueError("horizon_slots >= 1, nonnegative finite weight and cost per mile required")
        if round_up not in ("first", "all", "none"):
            raise ValueError("round_up must be 'first', 'all' or 'none'")
        self.Z, self.H, self.weight, self.round_up = Z, int(horizon_slots), float(weight), round_up
        ok = (np.isfinite(tt) & (tt >= 0) & (tt <= 60.0 * max_move_minutes)) | np.eye(Z, dtype=bool)
        self.ai, self.aj = np.nonzero(ok)
        self.nA = len(self.ai)
        self.ac = cost_per_mile * self.miles[self.ai, self.aj]
        self.ac[self.ai == self.aj] = 0.0
        self.ad = np.floor(tt[self.ai, self.aj] / self.SLOT_SECONDS).astype(int)
        self.ad[self.ai == self.aj] = 0
        self._cache: Dict[str, Tuple[np.ndarray, float]] = {}

    def demand_matrix(self, demand) -> np.ndarray:
        D = np.asarray(demand, dtype=float)
        D = D[None, :] if D.ndim == 1 else D
        if D.shape != (self.H, self.Z):
            raise ValueError(f"Look-ahead demand must be ({self.H}, {self.Z}), got {D.shape}")
        D = self.weight * np.maximum(D, 0.0)
        # Slot 0 (moves made now) is rounded up like OptimizerRT and greedy: a zone expecting any
        # riders wants a whole taxi, which keeps taxis spread out for riders who wait a few minutes.
        # Later slots keep expected demand, so the plan stages taxis for crowds that build up.
        if self.round_up == "all":
            return np.ceil(D - 1e-9)
        if self.round_up == "first":
            D = D.copy()
            D[0] = np.ceil(D[0] - 1e-9)
        return D

    def required(self, demand, state) -> np.ndarray:
        """Used to tell whether two demand scenarios differ."""
        return np.round(self.demand_matrix(demand), 1)

    def _inputs(self, state):
        Z, H = self.Z, self.H
        arrivals = np.zeros((H, Z)) if state.arrivals_by_slot is None else np.asarray(state.arrivals_by_slot, float)
        shares = np.eye(Z) if state.trip_shares is None else np.asarray(state.trip_shares, float)
        if arrivals.shape != (H, Z) or shares.shape != (Z, Z):
            raise ValueError("arrivals_by_slot must be (H, Z) and trip_shares (Z, Z)")
        return np.asarray(state.idle, float), arrivals, shares

    def _lp(self, D, state, fixed0=None):
        Z, H, nA = self.Z, self.H, self.nA
        idle, arrivals, shares = self._inputs(state)
        nx = H * nA
        ar = np.arange(nA)
        X = lambda t, a: t * nA + a
        S = lambda t, j: nx + t * Z + j
        rows, cols, vals = [], [], []
        b_eq = arrivals.ravel().copy()
        for t in range(H):
            rows += list(t * Z + self.ai); cols += list(X(t, ar)); vals += [1.0] * nA
            if t == 0:
                b_eq[:Z] += idle
                continue
            same = self.ad == 0
            rows += list(t * Z + self.aj[same]); cols += list(X(t - 1, ar[same])); vals += [-1.0] * int(same.sum())
            rows += list(t * Z + np.arange(Z)); cols += list(S(t - 1, np.arange(Z))); vals += [1.0] * Z
            # served at origin c in t-1 reappear at z with probability shares[c, z]
            cc, zz = np.nonzero(shares > 0)
            rows += list(t * Z + zz); cols += list(S(t - 1, cc)); vals += list(-shares[cc, zz])
            for delay in range(1, t + 1):
                late = self.ad == delay
                if late.any():
                    rows += list(t * Z + self.aj[late]); cols += list(X(t - delay, ar[late]))
                    vals += [-1.0] * int(late.sum())
        A_eq = coo_matrix((vals, (rows, cols)), shape=(H * Z, nx + H * Z)).tocsr()
        rows, cols, vals = [], [], []
        same = self.ad == 0
        for t in range(H):
            rows += list(t * Z + np.arange(Z)); cols += list(S(t, np.arange(Z))); vals += [1.0] * Z
            rows += list(t * Z + self.aj[same]); cols += list(X(t, ar[same])); vals += [-1.0] * int(same.sum())
        A_ub = coo_matrix((vals, (rows, cols)), shape=(H * Z, nx + H * Z)).tocsr()
        c = np.concatenate([np.tile(self.ac, H), -np.tile(self.fare, H)])
        lo = np.zeros(nx + H * Z)
        hi = np.concatenate([np.full(nx, np.inf), D.ravel()])
        stay = self.ai == self.aj
        lo[:nA][stay] = arrivals[0][self.ai[stay]]  # taxis freeing up during slot 0 cannot be moved yet
        if fixed0 is not None:
            v = np.asarray(fixed0, float)[self.ai, self.aj]
            lo[:nA] = v
            hi[:nA] = v
        res = linprog(c, A_ub=A_ub, b_ub=np.zeros(H * Z), A_eq=A_eq, b_eq=b_eq,
                      bounds=np.stack([lo, hi], 1), method="highs")
        if res.status != 0:
            raise RuntimeError(f"Look-ahead LP failed: {res.message}")
        return res.x, float(res.fun + (self.fare * D).sum())

    def _key(self, *arrays) -> str:
        h = hashlib.md5()
        for a in arrays:
            h.update(b"|" if a is None else np.ascontiguousarray(a, dtype=float).tobytes())
        return h.hexdigest()

    def solve(self, state, demand) -> Tuple[np.ndarray, float]:
        D = self.demand_matrix(demand)
        idle, arrivals, shares = self._inputs(state)
        key = self._key(D, idle, arrivals, shares)
        if key not in self._cache:
            x, cost = self._lp(D, state)
            plan = np.zeros((self.Z, self.Z))
            plan[self.ai, self.aj] = x[:self.nA]
            self._cache[key] = (self._round(plan, idle, arrivals[0]), cost)
        plan, cost = self._cache[key]
        return plan.copy(), cost

    def evaluate(self, plan, demand, state) -> float:
        """Best total cost if slot 0's moves are fixed to `plan` and demand is `demand`."""
        D = self.demand_matrix(demand)
        idle, arrivals, shares = self._inputs(state)
        key = self._key(D, idle, arrivals, shares, plan)
        if key not in self._cache:
            self._cache[key] = (plan, self._lp(D, state, self._round(plan, idle, arrivals[0]))[1])
        return self._cache[key][1]

    @staticmethod
    def _round(plan, idle, staying) -> np.ndarray:
        """Integer slot-0 plan: moves of idle taxis rounded and capped at the idle
        count; the diagonal holds the idle taxis that stay plus `staying` (taxis
        freeing up during slot 0). Off-diagonal entries are what FleetPy dispatches."""
        x = np.rint(np.asarray(plan, float))
        np.fill_diagonal(x, 0.0)
        x = np.maximum(x, 0.0)
        for i in range(len(idle)):
            while x[i].sum() > idle[i]:
                x[i, int(np.argmax(x[i]))] -= 1
            x[i, i] = idle[i] - x[i].sum() + staying[i]
        return x


class IngestorLink:
    """Unchanged from fleet_controller: beliefs from, and signals to, the event reader."""

    def __init__(self, ingestor):
        self.ing = ingestor
        self.outbox: List[Signal] = []

    def beliefs(self, now):
        if hasattr(self.ing, "get_beliefs"):
            return dict(self.ing.get_beliefs(now))
        b = self.ing.get_belief(now)
        empty = b.exists <= 0 and not any(b.dist(a) for a in ATTRS)
        return {} if empty else {b.event_key: b}

    def send(self, signals: List[Signal], now):
        if not signals:
            return self.beliefs(now)
        if hasattr(self.ing, "handle_signals"):
            out = self.ing.handle_signals(signals, now)
            return dict(out) if out is not None else self.beliefs(now)
        for s in signals:
            if s.kind == "verify":
                try:
                    self.ing.verify(s.attr, now, event_key=s.event_id)
                except TypeError:
                    self.ing.verify(s.attr, now)
            else:
                self.outbox.append(s)
        return self.beliefs(now)


class FixedBeliefs:
    """Unchanged from fleet_controller: a stand-in reader for tests."""

    def __init__(self, beliefs, truth=None):
        self.b, self.truth, self.received = {k: copy.deepcopy(v) for k, v in beliefs.items()}, truth or {}, []

    def get_beliefs(self, now):
        return self.b

    def handle_signals(self, signals, now):
        self.received += signals
        for s in signals:
            ev = self.truth.get(s.event_id)
            if s.kind == "verify" and s.attr == "exists" and s.event_id in self.b:
                self.b[s.event_id].exists = 1.0 if ev is not None else 0.0
            elif s.kind == "verify" and ev is not None and s.event_id in self.b:
                setattr(self.b[s.event_id], s.attr, {ev.values()[s.attr]: 1.0})
        return self.b


class EventAwareController:
    """FleetController with the OptimizerRT model and an injected demand function.

    demand_fn(events, state) -> expected pickups per zone over the period, where
    events is a list of ({location, end_time, magnitude}, P(exists)).
    """

    def __init__(self, optimizer: TransportOptimizer, demand_fn: Callable[[EventsArg, PeriodState], np.ndarray],
                 horizon: pd.Timedelta, config: Optional[ControllerConfig] = None):
        self.opt, self.demand_fn, self.horizon = optimizer, demand_fn, pd.Timedelta(horizon)
        self.cfg = config or ControllerConfig()
        self.used = 0
        self.spent = 0.0                     # dollars paid for checks so far
        self.status: Dict[str, str] = {}
        self.drop_reason: Dict[str, str] = {}
        self._sent: Dict[Tuple, int] = {}
        self._rr = 0

    def fill_missing(self, b, now):
        missing = [a for a in ATTRS if not b.dist(a)]
        if not missing:
            return b, []
        b = copy.deepcopy(b)
        base = pd.Timestamp(now).floor("15min")
        if "end_time" in missing:
            vals = [base + pd.Timedelta(minutes=m) for m in self.cfg.prior_minutes_to_end]
            b.end_time = {v: 1.0 / len(vals) for v in vals}
        if "magnitude" in missing:
            b.magnitude = {v: 1.0 / len(self.cfg.prior_magnitude) for v in self.cfg.prior_magnitude}
        return b, missing

    def demand(self, events: EventsArg, state) -> np.ndarray:
        return np.asarray(self.demand_fn(events, state), dtype=float)

    def plan(self, events: EventsArg, state):
        D = self.demand(events, state)
        x, cost = self.opt.solve(state, D)
        return x, cost, D

    def regret(self, base_plan, D_alt, state) -> float:
        best = self.opt.solve(state, D_alt)[1]
        return max(0.0, self.opt.evaluate(base_plan, D_alt, state) - best)

    def _same(self, D_a, D_b, state) -> bool:
        return np.array_equal(self.opt.required(D_a, state), self.opt.required(D_b, state))

    def what_if(self, eid, b, planned, base_plan, D_base, state):
        others = [v for k, v in planned.items() if k != eid]
        vals, ex = planned[eid]
        out = {"facts": {}, "exists": 0.0, "ignore": 0.0, "relevant": False}
        D_with = self.demand(others + [(vals, 1.0)], state)
        D_without = self.demand(others, state)
        if self._same(D_with, D_without, state):
            return out
        out["relevant"] = True
        out["exists"] = ex * self.regret(base_plan, D_with, state) + (1 - ex) * self.regret(base_plan, D_without, state)
        plan_without = self.opt.solve(state, D_without)[0]
        out["ignore"] = ex * self.regret(plan_without, D_with, state)
        for a in ATTRS:
            cands = b.topk(a, self.cfg.K)
            if len(cands) < 2:
                out["facts"][a] = 0.0
                continue
            probs = np.array([p for _, p in cands], dtype=float)
            probs /= probs.sum()
            R = 0.0
            for (v, _), p in zip(cands, probs):
                D_v = self.demand(others + [({**vals, a: v}, ex)], state)
                if not self._same(D_v, D_base, state):
                    R += p * self.regret(base_plan, D_v, state)
            out["facts"][a] = float(R)
        return out

    def _once(self, kind, eid, attr, step, every=None) -> bool:
        last = self._sent.get((kind, eid, attr))
        if last is not None and (every is None or step - last < every):
            return False
        self._sent[(kind, eid, attr)] = step
        return True

    def step(self, state, beliefs):
        cfg, now = self.cfg, state.time
        bel = dict(beliefs or {})
        filled, missing, planned, pending_over = {}, {}, {}, []
        for eid, b in bel.items():
            fb, miss = self.fill_missing(b, now)
            filled[eid], missing[eid] = fb, miss
            st = self.status.get(eid, "active")
            if "location" in miss:
                self.status[eid] = "unplaceable"
                continue
            if st == "unplaceable":
                self.status[eid] = st = "active"
            if st == "dropped" and self.drop_reason.get(eid) == "unlikely" and fb.exists >= cfg.accept_exists:
                self.status[eid] = st = "active"
            end = fb.map_value("end_time")
            if (st != "dropped" and end is not None
                    and now > pd.Timestamp(end) + pd.Timedelta(minutes=cfg.over_after_minutes)):
                self.status[eid] = st = "dropped"
                self.drop_reason[eid] = "over"
                if cfg.policy == "decision_aware":
                    pending_over.append(eid)
            if st != "dropped":
                planned[eid] = (fb.map_values(), cfg.commit(fb.exists)[1])
        events = list(planned.values())
        base_plan, cost, D = self.plan(events, state)

        signals: List[Signal] = []
        info = {eid: {"values": filled[eid].map_values(), "exists": filled[eid].exists, "missing": missing[eid],
                      "commit": (cfg.commit(filled[eid].exists) if eid in planned else ("dropped", 0.0)),
                      "status": self.status.get(eid, "active"), "stake": {}} for eid in bel}
        if cfg.policy == "decision_aware":
            signals += [Signal("drop", eid, time=now, reason="event is over") for eid in pending_over]
            stakes = {eid: self.what_if(eid, filled[eid], planned, base_plan, D, state) for eid in planned}
            for eid, s in stakes.items():
                info[eid]["stake"] = dict(s)
            signals += self._status_signals(filled, planned, stakes, state, missing)
            live = {eid: v for eid, v in planned.items() if self.status.get(eid) != "dropped"}
            signals += self._verify_signals(filled, live, stakes, state)
            for eid, miss in missing.items():
                if self.status.get(eid) == "dropped":
                    continue
                for a in miss:
                    if self._once("request_missing", eid, a, state.step, cfg.resend_every):
                        signals.append(Signal("request_missing", eid, a, time=now,
                                              reason="cannot place the event" if a == "location" else "hedged with likely values"))
        elif cfg.policy != "none":
            signals += self._verify_signals(filled, planned, {}, state)
        for eid in info:
            info[eid]["status"] = self.status.get(eid, "active")
        return base_plan, signals, ControllerLog(state.step, now, info, signals, cost, D)

    def cost_of(self, attr) -> float:
        """Dollar cost of checking one fact."""
        unit = self.cfg.check_cost if self.cfg.check_cost is not None else self.cfg.tau_verify
        return float(unit) * float(self.cfg.verify_cost.get(attr, 1.0))

    def _verify_signals(self, filled, planned, stakes, state):
        cfg = self.cfg
        budget = cfg.budget_per_step
        if cfg.budget_total is not None:
            budget = min(budget, cfg.budget_total - self.used)
        cands = [(eid, a) for eid in planned for a in ATTRS if len(filled[eid].dist(a)) > 1]
        if cfg.policy == "decision_aware" and cfg.verify_exists:
            # Existence is a fact like the others: worth checking while it is still uncertain.
            cands += [(eid, "exists") for eid in planned if 0.0 < filled[eid].exists < 1.0]
        if budget <= 0 or not cands:
            return []
        if cfg.policy == "generic":
            cands.sort(key=lambda ea: (ea[0], ATTRS.index(ea[1])))
            picks = [cands[(self._rr + k) % len(cands)] for k in range(min(budget, len(cands)))]
            self._rr += len(picks)
        elif cfg.policy == "confidence":
            picks = sorted(cands, key=lambda ea: -filled[ea[0]].entropy(ea[1]))[:budget]
        else:
            def stake(eid, a):
                return stakes[eid]["exists"] if a == "exists" else stakes[eid]["facts"].get(a, 0.0)
            net = [(stake(eid, a) - self.cost_of(a), eid, a) for eid, a in cands]   # gain minus cost
            picks = [(eid, a) for r, eid, a in sorted(net, reverse=True) if r > 0][:budget]
        self.used += len(picks)
        self.spent += sum(self.cost_of(a) for _, a in picks)
        out = []
        for eid, a in picks:
            st = stakes.get(eid, {})
            if a == "exists":
                out.append(Signal("verify", eid, a, filled[eid].exists, st.get("exists", 0.0), time=state.time,
                                  cost=self.cost_of(a)))
            else:
                out.append(Signal("verify", eid, a, filled[eid].map_value(a),
                                  st.get("facts", {}).get(a, 0.0), time=state.time, cost=self.cost_of(a)))
        return out

    def _status_signals(self, filled, planned, stakes, state, missing=None):
        cfg, out, now = self.cfg, [], state.time
        missing = missing or {}
        ranked = sorted(((max([s["exists"]] + list(s["facts"].values())), eid) for eid, s in stakes.items()
                         if s["relevant"]), reverse=True)
        prio = 0
        for stake, eid in ranked:
            s, b = stakes[eid], filled[eid]
            if b.exists < cfg.drop_exists and s["ignore"] < cfg.tau_drop:
                self.status[eid], self.drop_reason[eid] = "dropped", "unlikely"
                out.append(Signal("drop", eid, stake=s["ignore"], time=now,
                                  reason=f"P(exists) {b.exists:.2f}, ignoring it costs ${s['ignore']:,.0f}"))
                continue
            focused = self.status.get(eid) == "focus"
            if stake >= cfg.tau_focus or (focused and stake >= cfg.tau_focus / 2):
                prio += 1
                if not focused:
                    out.append(Signal("focus", eid, stake=stake, priority=prio, time=now))
                self.status[eid] = "focus"
            elif (b.exists >= cfg.accept_exists and not missing.get(eid)
                  and all(v <= self.cost_of(a) for a, v in s["facts"].items())
                  and pd.Timestamp(b.map_value("end_time")) <= now + self.horizon):
                if self.status.get(eid) != "accepted":
                    out.append(Signal("accept", eid, stake=stake, time=now, reason="confidence good enough for the plan"))
                self.status[eid] = "accepted"
            elif focused:
                self.status[eid] = "active"
        return out

    def run_step(self, state, link: IngestorLink):
        """Plan, send signals; after a verification, re-plan with the checked belief."""
        beliefs = link.beliefs(state.time)
        plan, signals, log = self.step(state, beliefs)
        if signals:
            new = link.send(signals, state.time)
            if any(s.kind == "verify" for s in signals):
                used, spent, policy = self.used, self.spent, self.cfg.policy
                self.cfg.policy = "none"
                try:
                    plan, _, log2 = self.step(state, new)
                finally:
                    self.cfg.policy, self.used, self.spent = policy, used, spent
                log.predicted_cost, log.predicted_demand = log2.predicted_cost, log2.predicted_demand
        return plan, signals, log
