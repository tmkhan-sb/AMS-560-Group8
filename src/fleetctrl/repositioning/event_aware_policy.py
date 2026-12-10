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
data/processed are not used; regret is evaluated in closed form.

Commitment (how much of an event's extra demand the controller asks for), set by
ControllerConfig.commit_rule:
  regret     for each option w in commit_options (1, 0.5, 0.25, 0) the controller
             plans as if w x the event's extra riders were coming, then prices that
             plan in both worlds with the pricing optimizer (the look-ahead LP, which
             knows where every taxi is now and when busy taxis free up):
                 R(w) = P x [C(plan_w | event real) - C*(real)]
                      + (1 + lambda) x (1 - P) x [C(plan_w | event fake) - C*(fake)]
             lambda (false_alarm_weight, default 0) makes false alarms count more.
             C(plan | D) fixes this period's moves to the plan and lets later periods
             re-plan once the truth is known, so R(w) is the cost of committing now.
             The option with the lowest expected regret wins; options within
             regret_tie dollars of it are ties, settled by the option nearest P(exists). Taxis already close to the event make every option cheap,
             so the controller can commit on thin evidence; taxis far away make a
             wrong commitment expensive, so it hedges or checks first. Several
             events share the fleet: each event is priced with the others held at
             their current commitment, twice over (coordinate descent).
             An event whose demand falls outside the pricing horizon is "defer".
  threshold  fixed thresholds on P(exists) with risk tolerance r (accept / half /
             hedge / reject at 0.9 / 0.7 / 0.5 minus 0.2r).
  expected   plan on P(exists) x the event's extra riders.
None picks threshold when risk_tolerance is set and regret otherwise.

Screening before any commitment: an event whose claimed attendance is below
min_attendance is "insignificant" and is neither planned for nor checked. A claimed
attendance above the venue's capacity x capacity_tolerance is treated as an
exaggeration when the event itself is well supported (P(exists) >= capacity_keep_exists):
the size is capped at the venue's capacity and the event is kept ("capped"). With weak
support it is "implausible" and ignored. With venue_capacity set, an event with no size
claim is ignored until some report gives a size, unless unsized_capacity_share is set:
then it is planned at that share of the venue's capacity, so its regret (and the value
of checking it) is priced instead of assumed zero.

Output: `handoff()` gives the desired demand per zone (baseline forecast plus each
event's extra riders times its commitment) for whichever repositioner moves the
taxis. The controller's own plan is only used to price decisions.

Feedback to the ingestor (decision_aware only, minimal): "stop_tracking" once an
event is over or the trusted source has denied it, and "need_more" when a
middling P(exists) still leaves an expensive commitment and no check was made.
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

from src.fleetctrl.repositioning.OptimizerRT import TransportOptimizer  # noqa: F401  (OptimizerRT LP, re-exported)

ATTRS = ("location", "end_time", "magnitude")
POLICIES = ("none", "generic", "confidence", "decision_aware")
SIGNALS = ("focus", "verify", "accept", "drop", "request_missing", "ignore", "stop_tracking", "need_more")
COMMIT_RULES = ("regret", "threshold", "expected")
COMMIT_NAMES = {1.0: "accept", 0.5: "half", 0.25: "hedge", 0.0: "reject"}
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
    # How the commitment is chosen: "regret", "threshold" or "expected" (see the module docstring).
    commit_rule: Optional[str] = None
    commit_options: Tuple[float, ...] = (1.0, 0.5, 0.25, 0.0)
    false_alarm_weight: float = 0.0    # lambda: regret if the event is fake counts (1 + lambda) times
    regret_tie: float = 5.0            # dollars: options this close to the best are ties (nearest P(exists) wins)
    commit_passes: int = 2             # coordinate-descent passes over events that share the fleet
    # Screening. min_attendance: claimed crowds below this are not events we plan for.
    min_attendance: int = 200
    significance_mass: float = 0.5     # P(attendance >= min_attendance) needed to count as significant
    # Width of the ingestor's attendance bins (contracts.MAG_BIN = 250; 0 = exact counts). A binned
    # value v stands for [v - bin/2, v + bin/2), so it is significant only if v - bin/2 >= min_attendance.
    magnitude_bin: int = 0
    # zone -> largest venue capacity there. Claims above capacity x capacity_tolerance are implausible.
    venue_capacity: Dict[int, int] = field(default_factory=dict)
    capacity_tolerance: float = 1.10
    # An oversized claim only rejects the event when P(exists) is below this; otherwise the size is capped.
    capacity_keep_exists: float = 0.5
    # None: ignore events with no size claim. A share in (0, 1]: plan them at share x venue capacity.
    unsized_capacity_share: Optional[float] = None
    # Minimal feedback to the ingestor (decision_aware): stop_tracking and need_more.
    feedback: bool = True
    need_more_band: Tuple[float, float] = (0.3, 0.85)
    tau_focus: float = 50.0
    tau_drop: float = 25.0
    drop_exists: float = 0.3
    accept_exists: float = 0.7
    verify_exists: bool = True         # decision_aware may also ask the trusted source "is this event real?"
    over_mass: float = 0.9             # share of the end-time belief that must be past for "over"
    over_after_minutes: float = 60.0   # an event is "over" this long after its end (fleet_controller: 60)
    resend_every: int = 4
    prior_minutes_to_end: Tuple[int, ...] = (60, 120, 180)
    prior_magnitude: Tuple[int, ...] = (1000, 5000, 15000)

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if self.risk_tolerance is not None and not 0.0 <= float(self.risk_tolerance) <= 1.0:
            raise ValueError("risk_tolerance must be between 0 and 1")
        if self.commit_rule is not None and self.commit_rule not in COMMIT_RULES:
            raise ValueError(f"commit_rule must be one of {COMMIT_RULES}")
        if self.commit_rule == "threshold" and self.risk_tolerance is None:
            raise ValueError("commit_rule 'threshold' needs risk_tolerance")
        opts = tuple(float(w) for w in self.commit_options)
        if not opts or any(not 0.0 <= w <= 1.0 for w in opts) or 0.0 not in opts:
            raise ValueError("commit_options must lie in [0, 1] and include 0")
        self.commit_options = tuple(sorted(set(opts), reverse=True))
        self.venue_capacity = {int(k): int(v) for k, v in dict(self.venue_capacity or {}).items()}
        if self.unsized_capacity_share is not None and not 0.0 < self.unsized_capacity_share <= 1.0:
            raise ValueError("unsized_capacity_share must be in (0, 1]")
        if self.capacity_tolerance < 1.0 or self.min_attendance < 0:
            raise ValueError("capacity_tolerance must be >= 1 and min_attendance >= 0")

    @property
    def rule(self) -> str:
        if self.commit_rule is not None:
            return self.commit_rule
        return "threshold" if self.risk_tolerance is not None else "regret"

    def commit(self, p_exists: float) -> Tuple[str, float]:
        """(commit level, demand weight) for the probability-only rules (threshold, expected).
        The regret rule needs the fleet and is computed by EventAwareController."""
        if self.rule == "expected" or self.risk_tolerance is None:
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
    baseline_demand: Optional[np.ndarray] = None


@dataclass
class DemandHandoff:
    """What the controller sends to the repositioner every decision step.

    desired: demand per zone the repositioner should serve, in the controller's zone
    order: one vector for the coming period, or (slots, zones) for a look-ahead
    repositioner. It is the baseline forecast plus, for each event, its extra riders
    times its commitment. No vehicle counts and no moves: those are the repositioner's.
    """
    time: pd.Timestamp
    desired: np.ndarray
    baseline: np.ndarray
    events: Dict[str, dict]          # event -> commit level, weight, P(exists), values, expected regret

    @property
    def event_extra(self) -> np.ndarray:
        return np.asarray(self.desired, float) - np.asarray(self.baseline, float)

    def first_period(self) -> np.ndarray:
        return np.atleast_2d(np.asarray(self.desired, float))[0]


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


# TransportOptimizer (the OptimizerRT LP) lives in OptimizerRT.py; imported at the top of this file.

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
            elif s.kind in ("stop_tracking", "need_more") and hasattr(self.ing, "feedback"):
                self.ing.feedback(s, now)
                self.outbox.append(s)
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
                 horizon: pd.Timedelta, config: Optional[ControllerConfig] = None, pricer=None,
                 pricing_demand_fn: Optional[Callable[[EventsArg, PeriodState], np.ndarray]] = None):
        """pricer / pricing_demand_fn: the optimizer and demand function used to price
        commitments (regret rule). Default: the planning optimizer and demand_fn. Give a
        LookaheadOptimizer here when the planning optimizer only sees one period."""
        self.opt, self.demand_fn, self.horizon = optimizer, demand_fn, pd.Timedelta(horizon)
        self.pricer, self.pricing_demand_fn = pricer, pricing_demand_fn
        self.cfg = config or ControllerConfig()
        self.used = 0
        self.spent = 0.0                     # dollars paid for checks so far
        self.status: Dict[str, str] = {}
        self.drop_reason: Dict[str, str] = {}
        self.commits: Dict[str, Tuple[str, float, dict]] = {}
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

    def _is_over(self, b, now) -> bool:
        """The event is over when nearly all of its end-time belief (over_mass) lies more than
        over_after_minutes in the past. A single stale or wrong end time that becomes the most likely
        value does not end an event that other reports still place later."""
        dist = b.dist("end_time")
        if not dist:
            return False
        total = sum(dist.values()) or 1.0
        cut = pd.Timestamp(now) - pd.Timedelta(minutes=self.cfg.over_after_minutes)
        return sum(p for v, p in dist.items() if pd.Timestamp(v) < cut) / total >= self.cfg.over_mass

    def _capacity(self, b) -> Optional[int]:
        loc = b.map_value("location")
        return self.cfg.venue_capacity.get(int(loc)) if loc is not None else None

    def screen(self, b, missing) -> Optional[Tuple[str, str]]:
        """(kind, reason) or None. "insignificant" and "implausible" events are not planned for;
        "capped" (size cut to the venue's capacity) and "sized_from_venue" (no size claimed, planned
        at unsized_capacity_share x capacity) are planned with the adjusted size (see adjust_size).
        b is the belief as the ingestor gave it (before missing values are hedged)."""
        cfg = self.cfg
        dist = b.dist("magnitude") if "magnitude" not in missing else {}
        cap = self._capacity(b)
        if not dist:
            if cfg.venue_capacity:
                if cap and cfg.unsized_capacity_share:
                    return "sized_from_venue", (f"no size claimed: planned at {cfg.unsized_capacity_share:.0%} "
                                                f"of the venue's {cap:,}")
                # With venue data configured, an event needs a claimed crowd size before it is planned for.
                return "insignificant", "no crowd size claimed yet"
            return None
        total = sum(dist.values()) or 1.0
        if cfg.min_attendance:
            half = cfg.magnitude_bin / 2.0
            big = sum(p for v, p in dist.items() if v - half >= cfg.min_attendance) / total
            if big < cfg.significance_mass:
                return "insignificant", f"P(attendance >= {cfg.min_attendance}) = {big:.2f}"
        if cap:
            fits = sum(p for v, p in dist.items() if v <= cap * cfg.capacity_tolerance) / total
            if fits < 0.5:
                claim = (f"claimed {b.map_value('magnitude'):,} at a venue for {cap:,} "
                         f"(P(fits) = {fits:.2f}, P(exists) = {b.exists:.2f})")
                if b.exists >= cfg.capacity_keep_exists:
                    return "capped", claim + ": size capped at capacity"
                return "implausible", claim
        return None

    def adjust_size(self, fb, kind):
        """Copy of the filled belief fb with its size set as the screen result `kind` says."""
        cap = self._capacity(fb)
        if not cap or kind not in ("capped", "sized_from_venue"):
            return fb
        fb = copy.deepcopy(fb)
        if kind == "sized_from_venue":
            fb.magnitude = {int(round(cap * self.cfg.unsized_capacity_share)): 1.0}
        else:
            out = {}
            for v, p in fb.magnitude.items():
                out[min(v, cap)] = out.get(min(v, cap), 0.0) + p
            fb.magnitude = out
        return fb

    # ------------------------------------------------------------ commitment
    def _pricing(self):
        return self.pricer or self.opt, self.pricing_demand_fn or self.demand_fn

    def _nearest(self, p) -> float:
        return min(self.cfg.commit_options, key=lambda w: (abs(w - p), w))

    @staticmethod
    def _level(w) -> str:
        return COMMIT_NAMES.get(float(w), f"commit_{float(w):g}")

    def commit_regret(self, values, p_exists, others: EventsArg, state) -> Tuple[str, float, dict]:
        """(level, weight, detail) minimising expected regret over the commit options."""
        pr, dem = self._pricing()
        D_real = np.asarray(dem(others + [(values, 1.0)], state), float)
        D_fake = np.asarray(dem(others, state), float)
        if hasattr(pr, "focus"):           # one-period pricers (OptimizerRT) price the event's busiest slot
            pr.focus(D_real - D_fake)
        if np.array_equal(pr.required(D_real, state), pr.required(D_fake, state)):
            return "defer", 0.0, {"reason": "no extra demand inside the pricing horizon", "regret": {},
                                  "expected_regret": 0.0}
        best_real = pr.evaluate(pr.solve(state, D_real)[0], D_real, state)
        best_fake = pr.evaluate(pr.solve(state, D_fake)[0], D_fake, state)
        table = {}
        for w in self.cfg.commit_options:
            D_w = D_real if w == 1.0 else D_fake if w == 0.0 else np.asarray(dem(others + [(values, w)], state), float)
            plan_w = pr.solve(state, D_w)[0]
            r_real = max(0.0, pr.evaluate(plan_w, D_real, state) - best_real)
            r_fake = max(0.0, pr.evaluate(plan_w, D_fake, state) - best_fake)
            table[w] = (p_exists * r_real + (1.0 + self.cfg.false_alarm_weight) * (1.0 - p_exists) * r_fake,
                        r_real, r_fake)
        best = min(v[0] for v in table.values())
        # Options within regret_tie of the best cost the same now: plan on the evidence (the option
        # nearest P(exists)), so the repositioner still hears about a likely event; then the smaller one.
        w_star = min((w for w, v in table.items() if v[0] <= best + self.cfg.regret_tie),
                     key=lambda w: (abs(w - p_exists), w))
        return self._level(w_star), float(w_star), {
            "regret": {w: v[0] for w, v in table.items()},
            "if_real": {w: v[1] for w, v in table.items()},
            "if_fake": {w: v[2] for w, v in table.items()},
            "expected_regret": float(table[w_star][0]),
            "stake_real": float(table[0.0][1]),          # cost of ignoring a real event
            "stake_fake": float(table[max(table)][2]),   # cost of fully committing to a fake one
        }

    def commit_all(self, values: Dict[str, dict], probs: Dict[str, float], state) -> Dict[str, Tuple[str, float, dict]]:
        """Commitment for every planned event; the regret rule prices events jointly on the shared fleet."""
        cfg = self.cfg
        if cfg.rule != "regret":
            return {eid: (*cfg.commit(probs[eid]), {}) for eid in values}
        order = sorted(values, key=lambda e: (-probs[e], str(e)))
        w = {e: self._nearest(probs[e]) for e in order}
        out: Dict[str, Tuple[str, float, dict]] = {}
        for _ in range(max(1, cfg.commit_passes)):
            changed = False
            for e in order:
                others = [(values[k], w[k]) for k in order if k != e]
                out[e] = self.commit_regret(values[e], probs[e], others, state)
                if out[e][1] != w[e]:
                    w[e], changed = out[e][1], True
            if not changed or len(order) < 2:
                break
        return out

    def handoff(self, log: "ControllerLog") -> DemandHandoff:
        """The desired demand per zone for the repositioner, from a step's log."""
        base = log.baseline_demand if log.baseline_demand is not None else np.zeros_like(log.predicted_demand)
        events = {eid: {"level": e["commit"][0], "weight": e["commit"][1], "p_exists": e["exists"],
                        "status": e["status"], "expected_regret": e.get("expected_regret", 0.0), **e["values"]}
                  for eid, e in log.events.items()}
        return DemandHandoff(log.time, np.asarray(log.predicted_demand, float).copy(), np.asarray(base, float), events)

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
        filled, missing, values, probs, pending_over, screened = {}, {}, {}, {}, [], {}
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
            if st != "dropped" and self._is_over(fb, now):
                self.status[eid] = st = "dropped"
                self.drop_reason[eid] = "over"
                if cfg.policy == "decision_aware":
                    pending_over.append(eid)
            if st == "dropped":
                continue
            gate = self.screen(b, miss)
            if gate is not None and gate[0] in ("capped", "sized_from_venue"):
                screened[eid] = gate
                fb = filled[eid] = self.adjust_size(fb, gate[0])
                gate = None
            if gate is not None:
                screened[eid] = gate
                self.status[eid] = gate[0]
                continue
            if st in ("insignificant", "implausible"):
                self.status[eid] = "active"
            values[eid], probs[eid] = fb.map_values(), float(fb.exists)
        commits = self.commit_all(values, probs, state)
        self.commits.update(commits)
        planned = {eid: (values[eid], commits[eid][1]) for eid in values}
        events = list(planned.values())
        base_plan, cost, D = self.plan(events, state)
        baseline = self.demand([], state)

        signals: List[Signal] = []
        info = {}
        for eid in bel:
            c = commits.get(eid)
            st = self.status.get(eid, "active")
            info[eid] = {"values": filled[eid].map_values(), "exists": filled[eid].exists, "missing": missing[eid],
                         "commit": (c[0], c[1]) if c else ((st, 0.0) if st in ("insignificant", "implausible")
                                                           else ("dropped", 0.0)),
                         "expected_regret": c[2].get("expected_regret", 0.0) if c else 0.0,
                         "regret": c[2].get("regret", {}) if c else {},
                         "screen": screened.get(eid, ("", ""))[1], "status": st, "stake": {}}
        if cfg.policy == "decision_aware":
            signals += [Signal("drop", eid, time=now, reason="event is over") for eid in pending_over]
            for eid, (kind, why) in screened.items():
                if kind in ("insignificant", "implausible") and self._once("ignore", eid, kind, state.step, cfg.resend_every * 4):
                    signals.append(Signal("ignore", eid, time=now, reason=f"{kind}: {why}"))
            stakes = {eid: self.what_if(eid, filled[eid], planned, base_plan, D, state) for eid in planned}
            if cfg.rule == "regret":
                # A perfect existence check removes all the regret of the commitment: that is its value.
                for eid, st_ in stakes.items():
                    st_["exists"] = commits[eid][2].get("expected_regret", 0.0)
                    st_["relevant"] = st_["relevant"] or commits[eid][0] != "defer"
            for eid, s in stakes.items():
                info[eid]["stake"] = dict(s)
            signals += self._status_signals(filled, planned, stakes, state, missing)
            live = {eid: v for eid, v in planned.items() if self.status.get(eid) != "dropped"}
            verify = self._verify_signals(filled, live, stakes, state)
            signals += verify
            for eid, miss in missing.items():
                if self.status.get(eid) in ("dropped", "insignificant", "implausible"):
                    continue
                for a in miss:
                    if self._once("request_missing", eid, a, state.step, cfg.resend_every):
                        signals.append(Signal("request_missing", eid, a, time=now,
                                              reason="cannot place the event" if a == "location" else "hedged with likely values"))
            if cfg.feedback:
                signals += self._feedback_signals(filled, live, commits, verify, signals, state)
        elif cfg.policy != "none":
            signals += self._verify_signals(filled, planned, {}, state)
        for eid in info:
            info[eid]["status"] = self.status.get(eid, "active")
        return base_plan, signals, ControllerLog(state.step, now, info, signals, cost, D, baseline)

    def _feedback_signals(self, filled, live, commits, verify, signals, state):
        """stop_tracking: the event is decided for good (over, or the trusted source denied it).
        need_more: P(exists) is middling, committing is still expensive, and no check was made."""
        cfg, now, out = self.cfg, state.time, []
        for s in signals:
            if s.kind == "drop" and (s.reason == "event is over" or filled[s.event_id].exists <= 0.0):
                if self._once("stop_tracking", s.event_id, None, state.step):
                    out.append(Signal("stop_tracking", s.event_id, time=now,
                                      reason="over" if s.reason == "event is over" else "denied by the trusted source"))
        checked = {s.event_id for s in verify}
        lo, hi = cfg.need_more_band
        for eid in live:
            c = commits.get(eid)
            if c is None or eid in checked or not lo <= filled[eid].exists <= hi:
                continue
            er = c[2].get("expected_regret", 0.0)
            if er > self.cost_of("exists") and self._once("need_more", eid, None, state.step, cfg.resend_every):
                out.append(Signal("need_more", eid, stake=er, time=now,
                                  reason=f"P(exists) {filled[eid].exists:.2f}, expected regret ${er:,.0f}, no check this step"))
        return out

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
                for eid, e2 in log2.events.items():          # what was committed after the answers
                    e = log.events.setdefault(eid, e2)
                    for k in ("exists", "commit", "expected_regret", "regret", "status", "values"):
                        e[k] = e2[k]
        return plan, signals, log
