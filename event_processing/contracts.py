"""
contracts.py - shared data types, constants and the zone table.

Every component imports from here. Nothing here imports a component, so
this file is the single place where the group agrees on data formats.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FLEETPY_DATA = ROOT / "data"
ZONE_SYSTEM = FLEETPY_DATA / "zones"
NETWORK = FLEETPY_DATA / "networks"
FARE_FILE = FLEETPY_DATA / "fare" / "fare.csv"
FEET_PER_METRE = 3.280839895

SLOT_MIN = 15                                    # simulator / controller time step
ATTRS = ("location", "end_time", "magnitude")    # attributes in the main experiment
MAG_BIN = 250                                    # attendance is discretised to this bin
SOURCE_TYPES = ("twitter", "news", "feed", "trusted")

# venue -> TLC zone name; resolved to zone ids by Zones at load time
VENUES = {
    "Madison Square Garden": "Penn Station/Madison Sq West",
    "Radio City Music Hall": "Midtown Center",
    "Carnegie Hall": "Midtown North",
    "Lincoln Center": "Lincoln Square East",
    "Beacon Theatre": "Upper West Side South",
    "Javits Center": "West Chelsea/Hudson Yards",
    "Apollo Theater": "Central Harlem",
    "Webster Hall": "East Village",
}


def round_slot(ts: pd.Timestamp) -> pd.Timestamp:
    """Floor a timestamp to the 15-minute grid."""
    return pd.Timestamp(ts).floor(f"{SLOT_MIN}min")


def mag_bin(x: float) -> int:
    """Snap an attendance figure to the nearest MAG_BIN (minimum one bin)."""
    return max(MAG_BIN, int(round(float(x) / MAG_BIN)) * MAG_BIN)


def fmt_time(ts: pd.Timestamp) -> str:
    h, m = ts.hour, ts.minute
    return f"{(h % 12) or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"


def zone_table(zone_dir: Path = ZONE_SYSTEM, network_dir: Path = NETWORK) -> pd.DataFrame:
    """The FleetPy zone system as a TLC zone table: zone_id (TLC), zone_name, index, cx_ft, cy_ft.

    IDs and names come from general_information.csv; the centroid of each zone is its
    is_centroid node in node_zone_info.csv, located with the network's nodes.csv (UTM metres,
    converted to feet). Rows follow FleetPy zone order, so index = FleetPy zone ID.
    """
    info = pd.read_csv(zone_dir / "general_information.csv").sort_values("zone_id")
    node_zone = pd.read_csv(zone_dir / "node_zone_info.csv")
    nodes = pd.read_csv(network_dir / "nodes.csv").set_index("node_index")
    centroid = node_zone[node_zone.is_centroid == 1].set_index("zone_id").node_index
    if centroid.index.duplicated().any() or set(centroid.index) != set(info.zone_id):
        raise ValueError("node_zone_info.csv needs exactly one centroid node per zone")
    xy = nodes.loc[centroid.reindex(info.zone_id).values, ["pos_x", "pos_y"]].to_numpy() * FEET_PER_METRE
    return pd.DataFrame({"zone_id": info.taxi_zone.astype(int).values, "zone_name": info.zone_name.values,
                         "index": info.zone_id.astype(int).values, "cx_ft": xy[:, 0], "cy_ft": xy[:, 1]})


def load_fares(path: Path = FARE_FILE) -> Dict[int, float]:
    """Mean fare per TLC zone (taxi_zone -> $), from fare/fare.csv."""
    df = pd.read_csv(path)
    return dict(zip(df.taxi_zone.astype(int), df.fare.astype(float)))


class Zones:
    """Manhattan zone table built from the FleetPy zone system (see zone_table)."""

    def __init__(self, zone_dir: Path = ZONE_SYSTEM, network_dir: Path = NETWORK):
        df = zone_table(zone_dir, network_dir)
        self.df = df
        self.ids: List[int] = df.zone_id.astype(int).tolist()
        self.Z = len(df)
        self.names: Dict[int, str] = dict(zip(df.zone_id.astype(int), df.zone_name))
        self._index: Dict[int, int] = dict(zip(df.zone_id.astype(int), df["index"].astype(int)))
        xy = df[["cx_ft", "cy_ft"]].to_numpy()
        self.dist_mi = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]) / 5280.0
        name_to_id = {v: k for k, v in self.names.items()}
        self.venue_zone: Dict[str, int] = {v: name_to_id[z] for v, z in VENUES.items() if z in name_to_id}
        self.zone_venue: Dict[int, str] = {z: v for v, z in self.venue_zone.items()}

    def idx(self, zone_id: int) -> int:
        return self._index[int(zone_id)]

    def id(self, index: int) -> int:
        return self.ids[int(index)]

    def label(self, zone_id: int) -> str:
        """Venue name if the zone hosts a known venue, else the TLC zone name."""
        return self.zone_venue.get(int(zone_id), self.names[int(zone_id)])

    def neighbors(self, zone_id: int, k: int) -> List[int]:
        i = self.idx(zone_id)
        order = np.argsort(self.dist_mi[i])
        return [self.id(j) for j in order if j != i][:k]

    def zone_at_distance(self, zone_id: int, miles: float) -> int:
        """The zone whose centroid is closest to `miles` away (used to inject location errors)."""
        i = self.idx(zone_id)
        d = self.dist_mi[i].copy(); d[i] = np.inf
        return self.id(int(np.argmin(np.abs(d - miles))))

    def distance(self, a: int, b: int) -> float:
        return float(self.dist_mi[self.idx(a), self.idx(b)])


@dataclass
class Event:
    """Ground-truth event state (lives in the simulator / experiment)."""
    event_id: str
    event_type: str            # "concert", "basketball game", ...
    location: int              # TLC zone id
    end_time: pd.Timestamp     # on the 15-min grid
    magnitude: int             # attendance, multiple of MAG_BIN
    status: str = "scheduled"  # fixed in the main experiment

    def values(self) -> Dict[str, Any]:
        return {"location": self.location, "end_time": self.end_time, "magnitude": self.magnitude}

    def with_values(self, **kw) -> "Event":
        return replace(self, **kw)

    def describe(self, zones: Zones) -> str:
        return (f"{self.event_type} at {zones.label(self.location)} (zone {self.location}), "
                f"ends {fmt_time(self.end_time)}, attendance {self.magnitude:,}")


@dataclass
class Report:
    """One item of the event stream (a tweet, a news snippet, a feed line)."""
    report_id: int
    text: str
    source_type: str           # twitter | news | feed | trusted
    source_id: str             # e.g. "twitter_u17"
    timestamp: pd.Timestamp
    is_corrupt: bool = False
    corruption_type: str = ""  # single | duplicated | stale | contradictory | misinfo | malicious
    corrupted_attr: str = ""   # which attribute is wrong (if any)
    truth: Dict[str, Any] = field(default_factory=dict)   # the values the text actually encodes (for scoring extraction)


@dataclass
class Claim:
    """Structured claim extracted from one report. None = attribute not mentioned."""
    report_id: int
    event_key: str
    location: Optional[int]
    end_time: Optional[pd.Timestamp]
    magnitude: Optional[int]
    source_type: str
    source_id: str
    timestamp: pd.Timestamp
    text: str = ""
    independence: float = 1.0  # set by the ingestor (duplicate / same-source discount)

    def get(self, attr: str):
        return getattr(self, attr)


@dataclass
class Belief:
    """Per-attribute probability distributions plus an existence probability."""
    event_key: str
    location: Dict[int, float] = field(default_factory=dict)
    end_time: Dict[pd.Timestamp, float] = field(default_factory=dict)
    magnitude: Dict[int, float] = field(default_factory=dict)
    exists: float = 0.0

    def dist(self, attr: str) -> Dict[Any, float]:
        return getattr(self, attr)

    def map_value(self, attr: str):
        d = self.dist(attr)
        return max(d.items(), key=lambda kv: kv[1])[0] if d else None

    def map_values(self) -> Dict[str, Any]:
        return {a: self.map_value(a) for a in ATTRS}

    def is_complete(self) -> bool:
        return all(self.map_value(a) is not None for a in ATTRS)

    def topk(self, attr: str, k: int) -> List[Tuple[Any, float]]:
        return sorted(self.dist(attr).items(), key=lambda kv: -kv[1])[:k]

    def entropy(self, attr: str) -> float:
        p = np.array(list(self.dist(attr).values()), dtype=float)
        p = p[p > 0]
        return float(-(p * np.log(p)).sum()) if p.size else 0.0

    @classmethod
    def point(cls, event: Event) -> "Belief":
        """Oracle belief: all mass on the true values."""
        return cls("evt", {event.location: 1.0}, {event.end_time: 1.0}, {event.magnitude: 1.0}, exists=1.0)


@dataclass
class CostModel:
    """Shared by the optimizer (predicted cost) and the simulator (realized cost)."""
    travel_min: np.ndarray          # (Z,Z) minutes zone i -> j
    unmet_penalty: np.ndarray       # (Z,)  $ per unmet pickup in zone j (mean fare)
    cost_per_minute: float = 0.5    # $ per taxi-minute of repositioning
    idle_penalty: float = 0.0       # $ per surplus taxi
    max_move_minutes: float = 20.0  # longer moves are not allowed inside one step

    @property
    def Z(self) -> int:
        return self.travel_min.shape[0]

    def move_cost(self) -> np.ndarray:
        """$ cost matrix for repositioning; staying put is free."""
        C = self.travel_min * self.cost_per_minute
        np.fill_diagonal(C, 0.0)
        return C

    def reachable(self) -> np.ndarray:
        return (self.travel_min <= self.max_move_minutes) | np.eye(self.Z, dtype=bool)

    def delay_steps(self) -> np.ndarray:
        """Whole steps a move takes before the taxi is available at the destination."""
        d = np.floor(self.travel_min / SLOT_MIN).astype(int)
        np.fill_diagonal(d, 0)
        return d


@dataclass
class SimState:
    """What the simulator hands to the controller at the start of each step."""
    step: int
    time: pd.Timestamp
    fleet: np.ndarray               # available taxis per zone index
    travel_min: np.ndarray
    in_transit: int = 0


@dataclass
class VerifyRequest:
    attr: str
    map_value: Any
    regret: float
    step: int


@dataclass
class StepLog:
    step: int
    time: pd.Timestamp
    belief_map: Dict[str, Any]
    exists: float
    sensitivities: Dict[str, Dict[str, float]]
    verify_requests: List[str]
    predicted_cost: float
    predicted_demand: np.ndarray
    realized_cost: float = math.nan
    true_demand: Optional[np.ndarray] = None
    unmet: int = 0
    moved: int = 0
