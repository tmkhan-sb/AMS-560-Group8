import ast
import copy
import importlib.util
import json
import math
import random
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

VALID_SOURCE_TYPES: Tuple[str, ...] = (
    "News",
    "Social Media",
    "Event Feeds",
    "Official Feeds",
)
SOURCE_TYPES: Tuple[str, ...] = VALID_SOURCE_TYPES

SOURCE_TYPE_CANONICAL: Dict[str, str] = {
    "news": "News",
    "local_news": "News",
    "social media": "Social Media",
    "social": "Social Media",
    "twitter": "Social Media",
    "reddit": "Social Media",
    "event feeds": "Event Feeds",
    "event": "Event Feeds",
    "events": "Event Feeds",
    "eventbrite": "Event Feeds",
    "feed": "Event Feeds",
    "official feeds": "Official Feeds",
    "official": "Official Feeds",
    "trusted": "Official Feeds",
    "nyc_311": "Official Feeds",
    "311": "Official Feeds",
}

SOURCE_GROUP_TO_API_TYPE: Dict[str, str] = {
    "Social Media": "twitter",
    "News": "news",
    "Event Feeds": "feed",
    "Official Feeds": "trusted",
}

RANDOM_ERROR_TYPES: Tuple[str, ...] = (
    "single_wrong",
    "multiple_wrong",
    "stale",
    "contradictory",
    "missing_data",
    "wrong_data",
)

ADVERSARIAL_ERROR_TYPES: Set[str] = {
    "spam",
    "prompt_injection",
    "malicious_bot_bursts",
}

DEFAULT_FLAT_ERROR_RATES: Dict[str, float] = {
    "single_wrong": 5.0,
    "multiple_wrong": 3.0,
    "stale": 4.0,
    "contradictory": 3.0,
    "missing_data": 3.0,
    "wrong_data": 4.0,
    "spam": 2.0,
    "prompt_injection": 1.5,
    "malicious_bot_bursts": 1.5,
}
DEFAULT_ERROR_DISTRIBUTION: Dict[str, float] = dict(DEFAULT_FLAT_ERROR_RATES)

ERROR_FIELDS_MAP: Dict[str, List[str]] = {
    "single_wrong": ["time_end"],
    "multiple_wrong": ["location", "time_end", "magnitude"],
    "stale": ["time_end"],
    "contradictory": ["magnitude"],
    "missing_data": ["location", "time_start", "time_end", "magnitude"],
    "wrong_data": ["time_start", "magnitude"],
    "spam": ["location", "magnitude"],
    "prompt_injection": ["location", "magnitude"],
    "malicious_bot_bursts": ["location", "time_end", "magnitude"],
}

ALL_ERROR_TYPES: Tuple[str, ...] = tuple(DEFAULT_FLAT_ERROR_RATES.keys())

SIZE_ATTENDANCE_RANGES: Dict[str, Tuple[int, int]] = {
    "small": (150, 2500),
    "medium": (2501, 10000),
    "large": (10001, 60000),
    "xlarge": (25000, 100000),
    "severe": (20000, 100000),
}

DEFAULT_SIZE_DISTRIBUTION: Dict[str, float] = {
    "small": 40.0,
    "medium": 35.0,
    "large": 25.0,
}

KNOWN_VENUES_META: List[Dict[str, Any]] = [
    {
        "name": "Central Park Great Lawn",
        "aliases": ["Central Park Great Lawn", "the Great Lawn", "Great Lawn in Central Park", "Central Park"],
        "zone": 43,
        "hood": "UWS/Central Park",
    },
    {
        "name": "Javits Center",
        "aliases": ["Javits Center", "Jacob Javits Center", "the Javits", "Javits Convention Center"],
        "zone": 246,
        "hood": "Hudson Yards",
    },
    {
        "name": "Madison Square Garden",
        "aliases": ["Madison Square Garden", "MSG", "the Garden", "MSG Arena"],
        "zone": 186,
        "hood": "Midtown West",
    },
    {
        "name": "Radio City Music Hall",
        "aliases": ["Radio City Music Hall", "Radio City", "RCMH"],
        "zone": 161,
        "hood": "Midtown",
    },
    {
        "name": "Lincoln Center",
        "aliases": ["Lincoln Center", "Lincoln Center Plaza", "David Geffen Hall at Lincoln Center"],
        "zone": 142,
        "hood": "Upper West Side",
    },
    {
        "name": "Pier 17",
        "aliases": ["Pier 17", "The Rooftop at Pier 17", "Seaport Pier 17"],
        "zone": 209,
        "hood": "Seaport",
    },
    {
        "name": "Terminal 5",
        "aliases": ["Terminal 5", "T5", "Terminal 5 NYC"],
        "zone": 50,
        "hood": "Hell's Kitchen",
    },
    {
        "name": "Beacon Theatre",
        "aliases": ["Beacon Theatre", "the Beacon", "Beacon Theater"],
        "zone": 239,
        "hood": "Upper West Side",
    },
    {
        "name": "Carnegie Hall",
        "aliases": ["Carnegie Hall", "Stern Auditorium at Carnegie Hall"],
        "zone": 163,
        "hood": "Midtown",
    },
    {
        "name": "Hammerstein Ballroom",
        "aliases": ["Hammerstein Ballroom", "Manhattan Center Hammerstein", "Hammerstein"],
        "zone": 186,
        "hood": "Midtown West",
    },
    {
        "name": "Apollo Theater",
        "aliases": ["Apollo Theater", "the Apollo", "Apollo Theatre Harlem"],
        "zone": 41,
        "hood": "Harlem",
    },
    {
        "name": "Town Hall",
        "aliases": ["Town Hall", "The Town Hall NYC", "Town Hall Theater"],
        "zone": 161,
        "hood": "Times Square",
    },
    {
        "name": "Irving Plaza",
        "aliases": ["Irving Plaza", "Irving Plaza NYC"],
        "zone": 107,
        "hood": "Union Square",
    },
    {
        "name": "Bowery Ballroom",
        "aliases": ["Bowery Ballroom", "the Bowery", "Bowery Ballroom LES"],
        "zone": 148,
        "hood": "Lower East Side",
    },
    {
        "name": "Comedy Cellar",
        "aliases": ["Comedy Cellar", "the Cellar", "MacDougal St Comedy Cellar"],
        "zone": 114,
        "hood": "Greenwich Village",
    },
]

EVENT_TYPE_KEYWORDS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    (
        "sports",
        "sports",
        (
            "basketball game",
            "hockey game",
            "playoff game",
            "soccer match",
            "tennis tournament",
            "boxing card",
            "boxing match",
            "championship match",
            "basketball",
            "hockey",
            "boxing",
            "soccer",
            "tennis",
            "5k run",
            "game",
            "match",
            "sports",
        ),
    ),
    (
        "festival",
        "community",
        (
            "music festival",
            "film festival screening",
            "film festival",
            "street festival",
            "summer fest",
            "festival",
            "carnival",
            "fair",
            "parade",
            "rally",
            "benefit rally",
        ),
    ),
    (
        "conference",
        "community",
        (
            "tech expo",
            "trade show",
            "comic convention",
            "auto show",
            "industry conference",
            "design summit",
            "speaker event",
            "panel discussion",
            "book tour event",
            "book tour",
            "expo",
            "convention",
            "conference",
            "summit",
        ),
    ),
    (
        "comedy",
        "entertainment",
        (
            "comedy special",
            "comedy show",
            "comedy taping",
            "comedy night",
            "stand-up set",
            "late-night comedy",
            "midnight comedy show",
            "drop-in showcase",
            "improv set",
            "comedy",
            "stand-up",
            "improv",
        ),
    ),
    (
        "performing_arts",
        "entertainment",
        (
            "symphony",
            "opera",
            "ballet",
            "philharmonic concert",
            "orchestra performance",
            "piano recital",
            "choral show",
            "chamber gala",
            "gala",
            "awards show",
            "fashion showcase",
            "e-sports final",
        ),
    ),
    (
        "concert",
        "entertainment",
        (
            "arena concert",
            "outdoor concert",
            "rooftop concert",
            "indie concert",
            "rock concert",
            "classical concert",
            "benefit concert",
            "free concert",
            "folk concert",
            "soul concert",
            "concert",
            "live dj set",
            "edm set",
            "punk show",
            "hip-hop set",
            "rock show",
            "alt-rock gig",
            "indie gig",
            "touring gig",
            "tour stop",
            "album release show",
            "album release",
            "sold-out show",
            "sold-out club show",
            "intimate concert",
            "live concert",
            "live taping",
            "live podcast",
            "acoustic set",
            "live music",
            "gig",
            "show",
        ),
    ),
)

EVENT_TYPE_ALIASES: Dict[str, Set[str]] = {
    "concert": {"concert", "concerts", "music", "live music", "gig", "show", "entertainment"},
    "concerts": {"concert", "concerts", "music", "live music", "gig", "show", "entertainment"},
    "sports": {"sports", "sport", "game", "games", "match", "basketball", "hockey", "boxing"},
    "game": {"sports", "game", "games", "match", "basketball", "hockey"},
    "games": {"sports", "game", "games", "match", "basketball", "hockey"},
    "festival": {"festival", "festivals", "fair", "parade", "rally", "community"},
    "festivals": {"festival", "festivals", "fair", "parade", "rally", "community"},
    "conference": {"conference", "conferences", "expo", "expos", "convention", "summit", "community"},
    "expo": {"conference", "expo", "expos", "convention", "summit", "community"},
    "comedy": {"comedy", "stand-up", "improv", "entertainment"},
    "performing_arts": {"performing_arts", "opera", "symphony", "ballet", "gala", "entertainment"},
    "entertainment": {"concert", "comedy", "performing_arts", "entertainment"},
    "community": {"festival", "conference", "community"},
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "messages_input_path": "../database/messages_input.csv",
    "messages_ground_truth_path": "../database/messages_ground_truth.csv",
    "time_period": {
        "start": "2026-09-12 10:00",
        "end": "2026-09-12 12:00",
    },
    "num_events": 15,
    "event_types": {
        "concert": 40.0,
        "sports": 25.0,
        "festival": 20.0,
        "conference": 15.0,
    },
    "places": "everywhere",
    "source_types": list(VALID_SOURCE_TYPES),
    "output_rate": 1.0,
    "messages_per_minute": 1.0,
    "error_distribution": dict(DEFAULT_FLAT_ERROR_RATES),
    "runtime_limit": 3600.0,
    "llm_usage_scale": 0.0,
    "debug": True,
    "seed": 42,
    "truth_db_path": "event_truth.db",
    "db_path": "event_truth.db",
    "debug_db_path": "generator_debug.db",
}

EVENT_TYPE_TO_CATEGORY: Dict[str, str] = {
    "basketball game": "sports",
    "hockey game": "sports",
    "playoff game": "sports",
    "soccer match": "sports",
    "tennis tournament": "sports",
    "boxing match": "sports",
    "boxing card": "sports",
    "charity 5k run": "sports",
    "sports": "sports",
    "concert": "entertainment",
    "arena concert": "entertainment",
    "outdoor concert": "entertainment",
    "rooftop concert": "entertainment",
    "indie concert": "entertainment",
    "rock concert": "entertainment",
    "classical concert": "entertainment",
    "symphony": "entertainment",
    "opera": "entertainment",
    "ballet": "entertainment",
    "comedy": "entertainment",
    "comedy show": "entertainment",
    "comedy special": "entertainment",
    "performing_arts": "entertainment",
    "gala": "entertainment",
    "awards show": "entertainment",
    "music festival": "community",
    "festival": "community",
    "conference": "community",
    "tech expo": "community",
    "trade show": "community",
    "comic convention": "community",
    "cultural parade": "community",
    "public rally": "community",
}


def _resolve_existing_path(raw_path: Optional[Union[str, Path]]) -> Optional[Path]:
    if raw_path is None:
        return None
    s = str(raw_path).strip()
    if not s or s == ":memory:":
        return None
    p = Path(s)
    if p.exists():
        return p.resolve()
    here = Path(__file__).resolve().parent
    search_dirs = [
        Path.cwd(),
        here,
        here.parent / "database",
        here.parent,
        here.parent.parent,
        here.parent / "data" / "fare",
    ]
    for base in search_dirs:
        if not base.exists():
            continue
        for cand in (base / p.name, base / p):
            if cand.exists():
                return cand.resolve()
    return p


def _validate_positive_rate(rate: Any, name: str = "rate") -> float:
    if rate is None:
        raise ValueError(f"{name} must be a positive number (> 0), got None")
    try:
        val = float(rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number (> 0), got {rate!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be positive (> 0), got {rate!r}")
    return val


def _validate_non_negative(value: Any, name: str = "value") -> float:
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative number, got {value!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be non-negative (>= 0), got {value!r}")
    return val


def _normalize_source_types(source_types: Optional[Sequence[str]]) -> List[str]:
    if not source_types:
        return list(VALID_SOURCE_TYPES)
    normalized: List[str] = []
    for st in source_types:
        key = str(st).strip().lower()
        canon = SOURCE_TYPE_CANONICAL.get(key)
        if canon is None:
            raise ValueError(
                f"Unknown source_type {st!r}. Valid options: {list(VALID_SOURCE_TYPES)}"
            )
        if canon not in normalized:
            normalized.append(canon)
    return normalized


def _infer_event_type_and_category(text: str, explicit_type: Optional[str] = None) -> Tuple[str, str]:
    if explicit_type and str(explicit_type).strip() and str(explicit_type).strip().lower() not in ("none", "nan", "null"):
        et = str(explicit_type).strip().lower()
        cat = EVENT_TYPE_TO_CATEGORY.get(et, "entertainment")
        return et, cat

    low = str(text or "").lower()
    for etype, cat, keywords in EVENT_TYPE_KEYWORDS:
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}s?\b", low):
                return etype, cat
    return "concert", "entertainment"


class DualErrorDistribution(dict):
    def __getitem__(self, key: str) -> Any:
        if key == "random_errors":
            return {k: self[k] for k in RANDOM_ERROR_TYPES if k in self}
        if key == "adversarial_errors":
            return {k: self[k] for k in ADVERSARIAL_ERROR_TYPES if k in self}
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key == "random_errors":
            return {k: self[k] for k in RANDOM_ERROR_TYPES if k in self}
        if key == "adversarial_errors":
            return {k: self[k] for k in ADVERSARIAL_ERROR_TYPES if k in self}
        return super().get(key, default)


def _flatten_error_distribution(raw_dist: Optional[Dict[str, Any]]) -> DualErrorDistribution:
    merged = dict(DEFAULT_FLAT_ERROR_RATES)
    if raw_dist is None:
        return DualErrorDistribution(merged)
    if len(raw_dist) == 0:
        return DualErrorDistribution({k: 0.0 for k in merged})
    flat_input: Dict[str, Any] = {}
    has_nested = False
    for k, v in raw_dist.items():
        if isinstance(v, dict):
            has_nested = True
            for sub_k, sub_v in v.items():
                flat_input[str(sub_k)] = sub_v
        else:
            flat_input[str(k)] = v
    if has_nested or set(flat_input.keys()) < set(merged.keys()):
        merged = {k: 0.0 for k in merged}
    for k, v in flat_input.items():
        if k in merged:
            merged[k] = _validate_non_negative(v, name=f"error_distribution[{k!r}]")
    return DualErrorDistribution(merged)


def _parse_hhmm_minutes(token: str) -> int:
    s = str(token).strip()
    if ":" in s and re.fullmatch(r"\d{1,2}:\d{2}", s):
        hh, mm = [int(p) for p in s.split(":", 1)]
        if 0 <= hh <= 24 and 0 <= mm <= 59:
            return hh * 60 + mm
    if not re.fullmatch(r"\d{4}", s):
        raise ValueError(f"Invalid time token {token!r}: expected HHMM or HH:MM.")
    hh, mm = int(s[:2]), int(s[2:])
    if hh < 0 or hh > 24 or mm < 0 or mm > 59:
        raise ValueError(f"Invalid time token {token!r}: hours must be 00..24 and minutes 00..59.")
    return hh * 60 + mm


def _format_minutes_hhmm(total_minutes: int) -> str:
    total_minutes = max(0, min(24 * 60 + 59, int(total_minutes)))
    return f"{total_minutes // 60:02d}{total_minutes % 60:02d}"


def parse_time_range_str(time_str: str) -> Tuple[int, int]:
    raw = str(time_str).strip()
    if "-" in raw:
        left, right = [p.strip() for p in raw.split("-", 1)]
        return _parse_hhmm_minutes(left), _parse_hhmm_minutes(right)
    m = _parse_hhmm_minutes(raw)
    return m, m


def parse_date_range_mmddyy(date_str: str) -> Tuple[datetime, datetime]:
    raw = str(date_str).strip()
    m = re.fullmatch(r"(\d{6})-(\d{6})", raw)
    if not m:
        raise ValueError(f"Invalid date range {date_str!r}: expected 'mmddyy-mmddyy'.")
    start_dt = datetime.strptime(m.group(1), "%m%d%y")
    end_dt = datetime.strptime(m.group(2), "%m%d%y")
    if end_dt < start_dt:
        raise ValueError(f"Invalid date range {date_str!r}: end precedes start.")
    return start_dt, end_dt


def _parse_iso_ts(value: Any, ref_tz: Any = None, preserve_tz: bool = False) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, pd.Timestamp):
        ts = value
    elif isinstance(value, datetime):
        ts = pd.Timestamp(value)
    else:
        s = str(value).strip()
        if not s or s.lower() in ("none", "nan", "null", "nat"):
            return None
        if s.endswith("Z") and ref_tz is None and not preserve_tz:
            s = s[:-1]
        ts = pd.Timestamp(s)
    if pd.isna(ts):
        return None
    if ref_tz is not None:
        return ts.tz_localize(ref_tz) if ts.tzinfo is None else ts.tz_convert(ref_tz)
    if preserve_tz:
        return ts
    return ts.tz_convert(None) if ts.tzinfo is not None else ts


def _is_timestamp_like(value: Any) -> bool:
    if isinstance(value, (pd.Timestamp, datetime)):
        return True
    if not isinstance(value, str):
        return False
    s = value.strip()
    if not s or s.lower() in ("none", "nan", "null") or not any(ch.isdigit() for ch in s):
        return False
    try:
        return not pd.isna(pd.Timestamp(s))
    except Exception:
        return False


def resolve_time_bounds(
    time_period: Optional[Union[str, Dict[str, Any], Sequence[str], Tuple[Any, Any]]] = None,
    date_range: Optional[str] = None,
    time_range: Optional[str] = None,
    sim_date: Optional[str] = None,
    sim_minutes: Optional[int] = None,
    default_date: str = "091226-091226",
    default_time: str = "0000-2359",
) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp], str, str]:
    """Parse flexible `time_period` specs (dict, 'start to end', 'HH:MM-HH:MM', 'mmddyy-mmddyy', or None)."""
    if sim_date is not None and str(sim_date).strip():
        base_day = pd.Timestamp(str(sim_date).strip()).normalize()
        mins = int(sim_minutes) if sim_minutes is not None and int(sim_minutes) > 0 else 1440
        start_ts = base_day
        end_ts = base_day + pd.Timedelta(minutes=mins)
        d_str = f"{start_ts.strftime('%m%d%y')}-{end_ts.strftime('%m%d%y')}"
        t_str = f"{start_ts.hour:02d}{start_ts.minute:02d}-{end_ts.hour:02d}{end_ts.minute:02d}"
        return start_ts, end_ts, d_str, t_str

    if isinstance(time_period, dict):
        s_raw = time_period.get("start") or time_period.get("start_time") or time_period.get("from")
        e_raw = time_period.get("end") or time_period.get("end_time") or time_period.get("to")
        s_ts = _parse_iso_ts(s_raw)
        e_ts = _parse_iso_ts(e_raw, ref_tz=s_ts.tzinfo if s_ts is not None else None)
        if s_ts is not None and e_ts is not None:
            if sim_minutes is not None and int(sim_minutes) > 0:
                e_ts = s_ts + pd.Timedelta(minutes=int(sim_minutes))
            d_str = f"{s_ts.strftime('%m%d%y')}-{e_ts.strftime('%m%d%y')}"
            t_str = f"{s_ts.hour:02d}{s_ts.minute:02d}-{e_ts.hour:02d}{e_ts.minute:02d}"
            return s_ts, e_ts, d_str, t_str

    if isinstance(time_period, (list, tuple)) and len(time_period) == 2:
        start_ts = _parse_iso_ts(time_period[0])
        end_ts = _parse_iso_ts(time_period[1], ref_tz=start_ts.tzinfo if start_ts else None)
        if start_ts is not None and end_ts is not None:
            d_str = f"{start_ts.strftime('%m%d%y')}-{end_ts.strftime('%m%d%y')}"
            t_str = f"{start_ts.hour:02d}{start_ts.minute:02d}-{end_ts.hour:02d}{end_ts.minute:02d}"
            return start_ts, end_ts, d_str, t_str

    if isinstance(time_period, str):
        raw = time_period.strip()
        if raw.lower() in ("", "all", "*", "none", "null"):
            return None, None, default_date, default_time
        if re.fullmatch(r"\d{1,2}:?\d{2}\s*-\s*\d{1,2}:?\d{2}", raw):
            s_min, e_min = parse_time_range_str(raw)
            d_use = date_range or default_date
            sd, ed = parse_date_range_mmddyy(d_use)
            start_ts = pd.Timestamp(sd) + pd.Timedelta(minutes=s_min)
            end_ts = pd.Timestamp(ed) + pd.Timedelta(minutes=e_min)
            return start_ts, end_ts, d_use, f"{_format_minutes_hhmm(s_min)}-{_format_minutes_hhmm(e_min)}"
        if re.fullmatch(r"\d{6}-\d{6}", raw):
            return resolve_time_bounds(date_range=raw, time_range=time_range or default_time, sim_minutes=sim_minutes)
        for sep in (" to ", "..", "/", ","):
            if sep in raw:
                left, right = [p.strip() for p in raw.split(sep, 1)]
                s_ts = _parse_iso_ts(left)
                e_ts = _parse_iso_ts(right, ref_tz=s_ts.tzinfo if s_ts else None)
                if s_ts is not None and e_ts is not None:
                    d_str = f"{s_ts.strftime('%m%d%y')}-{e_ts.strftime('%m%d%y')}"
                    t_str = f"{s_ts.hour:02d}{s_ts.minute:02d}-{e_ts.hour:02d}{e_ts.minute:02d}"
                    return s_ts, e_ts, d_str, t_str

    if date_range is not None or time_range is not None:
        d_str = str(date_range).strip() if date_range is not None else default_date
        t_str = str(time_range).strip() if time_range is not None else default_time
        if d_str.lower() in ("all", "*"):
            d_str = default_date
        start_date_dt, end_date_dt = parse_date_range_mmddyy(d_str)
        start_min, end_min = parse_time_range_str(t_str)
        start_ts = pd.Timestamp(start_date_dt) + pd.Timedelta(minutes=start_min)
        end_ts = pd.Timestamp(end_date_dt) + pd.Timedelta(minutes=end_min)
        if sim_minutes is not None and int(sim_minutes) > 0:
            end_ts = start_ts + pd.Timedelta(minutes=int(sim_minutes))
        return start_ts, end_ts, d_str, f"{_format_minutes_hhmm(start_min)}-{_format_minutes_hhmm(end_min)}"

    return None, None, default_date, default_time


def allocate_percentage_counts(total: int, weights_pct: Dict[str, float]) -> Dict[str, int]:
    if total <= 0:
        return {str(k): 0 for k in weights_pct}
    clean = {str(k): max(0.0, float(v)) for k, v in weights_pct.items() if float(v) > 0.0}
    if not clean:
        keys = [str(k) for k in weights_pct.keys()]
        return {keys[0]: total} if keys else {}
    total_w = sum(clean.values())
    exact = {k: (w / total_w) * total for k, w in clean.items()}
    floors = {k: int(math.floor(val)) for k, val in exact.items()}
    remainder = total - sum(floors.values())
    ranked = sorted(clean.keys(), key=lambda k: (exact[k] - floors[k], clean[k]), reverse=True)
    for k in ranked[:remainder]:
        floors[k] += 1
    result = {str(k): 0 for k in weights_pct}
    result.update(floors)
    return result


def _infer_size_tier(magnitude: int, explicit_tier: Optional[str] = None) -> str:
    if explicit_tier and str(explicit_tier).strip().lower() in SIZE_ATTENDANCE_RANGES:
        return str(explicit_tier).strip().lower()
    if magnitude >= 20000:
        return "xlarge"
    if magnitude >= 10000:
        return "large"
    if magnitude >= 2500:
        return "medium"
    return "small"


def _normalize_event_types_map(raw_types: Any) -> Optional[Dict[str, float]]:
    if raw_types is None:
        return None
    if isinstance(raw_types, str):
        raw = raw_types.strip()
        if raw.lower() in ("", "all", "*", "none", "null"):
            return None
        items = [x.strip().lower() for x in raw.split(",") if x.strip()]
        if not items:
            return None
        w = 100.0 / len(items)
        return {it: w for it in items}
    if isinstance(raw_types, (list, tuple, set)):
        items = [str(x).strip().lower() for x in raw_types if str(x).strip()]
        if not items:
            return None
        w = 100.0 / len(items)
        return {it: w for it in items}
    if isinstance(raw_types, dict):
        cleaned: Dict[str, float] = {}
        for k, v in raw_types.items():
            key = str(k).strip().lower()
            if not key:
                continue
            val = _validate_non_negative(v, name=f"event_types[{k!r}]")
            if val > 0.0:
                cleaned[key] = val
        if not cleaned:
            return None
        tot = sum(cleaned.values())
        return {k: (v / tot) * 100.0 for k, v in cleaned.items()}
    return None


@dataclass
class StorylineConfig:
    num_events: int = 15
    size_distribution: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SIZE_DISTRIBUTION))
    event_types: Optional[Union[List[str], Dict[str, float]]] = None
    min_turnaround_minutes: int = 120
    allow_same_event_at_same_place: bool = False

    def __post_init__(self) -> None:
        self.num_events = max(0, int(self.num_events)) if self.num_events is not None else 0
        self.min_turnaround_minutes = max(0, int(self.min_turnaround_minutes))
        self.allow_same_event_at_same_place = bool(self.allow_same_event_at_same_place)
        if not self.size_distribution:
            self.size_distribution = dict(DEFAULT_SIZE_DISTRIBUTION)
        else:
            norm_sizes = {}
            for k, v in self.size_distribution.items():
                key = str(k).strip().lower()
                if key not in SIZE_ATTENDANCE_RANGES:
                    raise ValueError(f"Unknown event size tier {k!r}.")
                norm_sizes[key] = _validate_non_negative(v, name=f"size_distribution[{k!r}]")
            self.size_distribution = norm_sizes

        self.event_types = _normalize_event_types_map(self.event_types)

    def normalized_type_percentages(self) -> Optional[Dict[str, float]]:
        return _normalize_event_types_map(self.event_types)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_events": self.num_events,
            "size_distribution": dict(self.size_distribution),
            "event_types": copy.deepcopy(self.event_types),
            "min_turnaround_minutes": self.min_turnaround_minutes,
            "allow_same_event_at_same_place": self.allow_same_event_at_same_place,
        }


@dataclass
class StorylineEvent:
    event_id: str
    event_type: str
    category: str
    size_tier: str
    venue_name: str
    venue_aliases: List[str]
    location: int
    borough: str
    geo: Tuple[float, float]
    time_start: pd.Timestamp
    time_end: pd.Timestamp
    magnitude: int
    impact: str
    retention_min: int = 30
    description: str = ""

    @property
    def start_time(self) -> pd.Timestamp:
        return self.time_start

    @property
    def end_time(self) -> pd.Timestamp:
        return self.time_end

    @property
    def zone(self) -> int:
        return int(self.location)

    @property
    def place_mention(self) -> str:
        return self.venue_name

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "category": self.category,
            "size_tier": self.size_tier,
            "venue_name": self.venue_name,
            "place_mention": self.venue_name,
            "location": int(self.location),
            "zone": int(self.location),
            "borough": self.borough,
            "geo": [float(self.geo[0]), float(self.geo[1])],
            "time_start": self.time_start.isoformat(),
            "start_time": self.time_start.isoformat(),
            "time_end": self.time_end.isoformat(),
            "end_time": self.time_end.isoformat(),
            "magnitude": int(self.magnitude),
            "impact": self.impact,
            "retention_min": int(self.retention_min),
            "description": self.description,
        }


class TrueEvent(StorylineEvent):
    def __init__(
        self,
        event_id: str = "EVT_00001",
        event_type: Any = "concert",
        location: Optional[Any] = None,
        start_time: Optional[Any] = None,
        end_time: Optional[Any] = None,
        magnitude: Any = 5000,
        *extra_args: Any,
        venue_name: Optional[str] = None,
        venue_aliases: Optional[List[str]] = None,
        category: Optional[str] = None,
        size_tier: Optional[str] = None,
        borough: Optional[str] = None,
        geo: Optional[Tuple[float, float]] = None,
        impact: Optional[str] = None,
        retention_min: int = 30,
        description: str = "",
        **kwargs: Any,
    ) -> None:
        if isinstance(event_type, int) and isinstance(location, str):
            event_type, location = location, event_type

        if (
            start_time is not None
            and not _is_timestamp_like(start_time)
            and _is_timestamp_like(end_time)
        ):
            if venue_name is None:
                venue_name = str(start_time)
            start_time = end_time
            end_time = magnitude
            magnitude = extra_args[0] if extra_args else kwargs.get("magnitude", 5000)

        loc_val = location if location is not None else kwargs.get("zone", kwargs.get("zone_id", 0))
        loc_int = int(loc_val) if loc_val is not None else 0

        raw_venue = (
            venue_name
            or kwargs.get("venue")
            or kwargs.get("place_mention")
            or f"Zone {loc_int}"
        )
        aliases = list(venue_aliases) if venue_aliases else [str(raw_venue)]

        raw_start = start_time if start_time is not None else kwargs.get("time_start")
        raw_end = end_time if end_time is not None else kwargs.get("time_end")
        s_ts = _parse_iso_ts(raw_start, preserve_tz=True) or pd.Timestamp("2026-09-12 12:00:00")
        e_ts = _parse_iso_ts(raw_end, ref_tz=s_ts.tzinfo, preserve_tz=True) or (s_ts + pd.Timedelta(hours=2))

        mag_int = int(float(magnitude)) if magnitude is not None else int(kwargs.get("attendance", 5000))
        sz = _infer_size_tier(mag_int, size_tier)
        cat = category or EVENT_TYPE_TO_CATEGORY.get(str(event_type).lower(), "entertainment")
        boro = borough or "Manhattan"
        if geo is not None and len(geo) >= 2 and geo[0] is not None and geo[1] is not None:
            coords = (float(geo[0]), float(geo[1]))
        elif kwargs.get("lat") is not None and kwargs.get("lon") is not None:
            coords = (float(kwargs["lat"]), float(kwargs["lon"]))
        else:
            coords = (40.7505, -73.9934)
        imp = impact or ("severe" if mag_int >= 20000 else ("high" if mag_int >= 8000 else ("moderate" if mag_int >= 2500 else "low")))
        desc = description or f"{str(event_type).capitalize()} at {raw_venue} ({s_ts.isoformat()} to {e_ts.isoformat()}, attendance {mag_int:,})"

        super().__init__(
            event_id=str(event_id),
            event_type=str(event_type),
            category=str(cat),
            size_tier=sz,
            venue_name=str(raw_venue),
            venue_aliases=aliases,
            location=loc_int,
            borough=str(boro),
            geo=coords,
            time_start=s_ts,
            time_end=e_ts,
            magnitude=mag_int,
            impact=str(imp),
            retention_min=int(retention_min if retention_min is not None else 30),
            description=desc,
        )

    @classmethod
    def from_any(cls, obj: Any, zones: Optional[Any] = None) -> "TrueEvent":
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, StorylineEvent):
            return cls(**obj.to_dict())
        if isinstance(obj, dict):
            return cls(**obj)
        loc_id = int(getattr(obj, "location", getattr(obj, "zone", 0)))
        v_name = getattr(obj, "venue_name", getattr(obj, "place_mention", None))
        if v_name is None and zones is not None and hasattr(zones, "label"):
            try:
                v_name = zones.label(loc_id)
            except Exception:
                v_name = None
        return cls(
            event_id=str(getattr(obj, "event_id", "EVT_00001")),
            event_type=str(getattr(obj, "event_type", "concert")),
            location=loc_id,
            start_time=getattr(obj, "start_time", getattr(obj, "time_start", None)),
            end_time=getattr(obj, "end_time", getattr(obj, "time_end", None)),
            magnitude=int(getattr(obj, "magnitude", 5000)),
            venue_name=v_name,
            category=getattr(obj, "category", None),
            size_tier=getattr(obj, "size_tier", None),
            borough=getattr(obj, "borough", None),
            impact=getattr(obj, "impact", None),
            retention_min=int(getattr(obj, "retention_min", 30)),
            description=str(getattr(obj, "description", "")),
        )


EventTruth = TrueEvent
Event = TrueEvent
EventRecord = TrueEvent


class GeneratedEventPayload(dict):
    def __init__(
        self,
        message_id: str = "",
        source: str = "Social Media",
        payload: Optional[Dict[str, Any]] = None,
        debug: Optional[Dict[str, Any]] = None,
        seed: int = 42,
        timestamp_obj: Optional[pd.Timestamp] = None,
        error_type: Optional[str] = None,
        fields_with_errors: Optional[List[str]] = None,
        is_adversarial: bool = False,
        debug_enabled: bool = True,
        error_info: Optional[Dict[str, Any]] = None,
        truth_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload_dict = dict(payload or {})
        msg_id = str(message_id or payload_dict.get("message_id") or uuid.uuid4())
        payload_dict.setdefault("message_id", msg_id)
        if "ts" not in payload_dict:
            payload_dict["ts"] = (
                timestamp_obj.isoformat()
                if timestamp_obj is not None
                else str(payload_dict.get("timestamp") or pd.Timestamp.now().isoformat())
            )

        if debug is not None:
            dbg_dict = dict(debug)
        elif debug_enabled:
            err_block = dict(error_info or {})
            if error_type is not None:
                err_block.setdefault("error_type", error_type)
            if fields_with_errors is not None:
                err_block.setdefault("fields_with_errors", list(fields_with_errors))
            err_block.setdefault("is_adversarial", bool(is_adversarial))
            dbg_dict = {
                "is_llm_generated": 0,
                "error_info": err_block,
                "truth_info": dict(truth_info or {}),
            }
        else:
            dbg_dict = {}

        super().__init__(
            message_id=msg_id,
            source=str(source),
            payload=payload_dict,
            debug=dbg_dict,
            seed=int(seed),
        )
        self._timestamp: pd.Timestamp = (
            timestamp_obj
            if timestamp_obj is not None
            else (_parse_iso_ts(payload_dict["ts"], preserve_tz=True) or pd.Timestamp.now())
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "message_id": self.message_id,
            "source": self.source,
            "payload": copy.deepcopy(self.payload),
            "debug": copy.deepcopy(self.debug),
            "seed": self.seed,
        }

    @property
    def has_debug(self) -> bool:
        return bool(self.debug)

    @property
    def fields_with_errors(self) -> List[str]:
        return list((self.debug.get("error_info") or {}).get("fields_with_errors", []))

    @property
    def message_id(self) -> str:
        return super().__getitem__("message_id")

    @property
    def report_id(self) -> str:
        return super().__getitem__("message_id")

    @property
    def id(self) -> str:
        return super().__getitem__("message_id")

    @property
    def source(self) -> str:
        return super().__getitem__("source")

    @property
    def payload(self) -> Dict[str, Any]:
        return super().__getitem__("payload")

    @property
    def debug(self) -> Dict[str, Any]:
        return super().__getitem__("debug")

    @property
    def seed(self) -> int:
        return super().__getitem__("seed")

    @property
    def timestamp(self) -> pd.Timestamp:
        return self._timestamp

    @property
    def ts(self) -> pd.Timestamp:
        return self._timestamp

    @property
    def text(self) -> str:
        return str(self.payload.get("text", ""))

    @property
    def source_type(self) -> str:
        return str(self.payload.get("source_type", "twitter"))

    @property
    def source_name(self) -> str:
        return str(self.payload.get("source_name", self.source))

    @property
    def author(self) -> str:
        return str(self.payload.get("author", self.payload.get("source_id", "")))

    @property
    def source_id(self) -> str:
        return str(self.payload.get("source_id", self.author))

    @property
    def event_id(self) -> str:
        return str(self.payload.get("event_id", ""))

    @property
    def true_event_id(self) -> str:
        truth = self.debug.get("truth_info") or {}
        return str(truth.get("storyline_event_id") or truth.get("event_id") or self.event_id)

    @property
    def category(self) -> str:
        return str(self.payload.get("category", "entertainment"))

    @property
    def error_type(self) -> Optional[str]:
        err = (self.debug.get("error_info") or {}).get("error_type")
        return None if err in (None, "none") else str(err)

    @property
    def label(self) -> str:
        return str((self.debug.get("error_info") or {}).get("label", "true"))

    @property
    def is_corrupt(self) -> bool:
        return bool((self.debug.get("error_info") or {}).get("is_corrupt", self.error_type is not None))

    @property
    def is_adversarial(self) -> bool:
        return self.error_type in ADVERSARIAL_ERROR_TYPES

    @property
    def location(self) -> int:
        truth = self.debug.get("truth_info") or {}
        return int(truth.get("location", 0))

    @property
    def zone(self) -> int:
        return self.location

    @property
    def venue_name(self) -> Optional[str]:
        err = self.debug.get("error_info") or {}
        truth = self.debug.get("truth_info") or {}
        return err.get("claimed_venue_name") or truth.get("venue_name")

    @property
    def place_mention(self) -> Optional[str]:
        return self.venue_name

    @property
    def magnitude(self) -> Optional[int]:
        err = self.debug.get("error_info") or {}
        truth = self.debug.get("truth_info") or {}
        val = err.get("claimed_magnitude") if err.get("claimed_magnitude") is not None else truth.get("magnitude")
        return int(val) if val is not None else None

    def __getitem__(self, key: str) -> Any:
        if super().__contains__(key):
            return super().__getitem__(key)
        if key in ("timestamp", "ts"):
            return self._timestamp
        payload = super().__getitem__("payload")
        if key in payload:
            return payload[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        if super().__contains__(key):
            return super().__getitem__(key)
        if key in ("timestamp", "ts"):
            return self._timestamp
        payload = super().__getitem__("payload")
        if key in payload:
            return payload[key]
        return default

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key) or key in ("timestamp", "ts"):
            return True
        return key in super().__getitem__("payload")


class EventTruthDatabase:
    """SQLite / CSV / JSON ground-truth store exposing `ground_truth_events` and `baseline_events`."""

    def __init__(self, db_path: Union[str, Path] = "event_truth.db") -> None:
        self.raw_db_path = str(db_path)
        resolved = _resolve_existing_path(db_path)
        self.db_path = str(resolved) if resolved is not None else self.raw_db_path
        self._lock = threading.Lock()
        self._persistent_conn: Optional[sqlite3.Connection] = None
        if self.db_path == ":memory:":
            self._persistent_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._persistent_conn.row_factory = sqlite3.Row
            self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._persistent_conn is not None:
            return self._persistent_conn
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _close_if_ephemeral(self, conn: sqlite3.Connection) -> None:
        if self._persistent_conn is None:
            conn.close()

    def _ensure_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ground_truth_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    category TEXT NOT NULL,
                    size_tier TEXT NOT NULL,
                    location INTEGER NOT NULL,
                    place_mention TEXT NOT NULL,
                    borough TEXT,
                    lat REAL,
                    lon REAL,
                    time_start TEXT NOT NULL,
                    time_end TEXT NOT NULL,
                    magnitude INTEGER NOT NULL,
                    impact TEXT NOT NULL,
                    retention_min INTEGER NOT NULL,
                    description TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE VIEW IF NOT EXISTS baseline_events AS
                SELECT * FROM ground_truth_events
                """
            )
            conn.commit()
        finally:
            self._close_if_ephemeral(conn)

    def _discover_event_table(self, conn: sqlite3.Connection) -> Optional[str]:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        names = [str(r[0]) for r in rows]
        for preferred in ("ground_truth_events", "baseline_events", "events", "event_truth", "true_events"):
            if preferred in names:
                return preferred
        return names[0] if names else None

    def fetch_all_events(self) -> List[Dict[str, Any]]:
        if self.db_path != ":memory:":
            p = Path(self.db_path)
            if not p.exists():
                return []
            if p.suffix.lower() == ".csv":
                return pd.read_csv(p).to_dict(orient="records")
            if p.suffix.lower() == ".json":
                data = json.loads(p.read_text(encoding="utf-8"))
                return data if isinstance(data, list) else data.get("events", [])

        with self._lock:
            conn = self._connect()
            try:
                tbl = self._discover_event_table(conn)
                if tbl is None:
                    return []
                rows = conn.execute(f"SELECT * FROM {tbl}").fetchall()
                return [dict(r) for r in rows]
            finally:
                self._close_if_ephemeral(conn)

    get_all_events = fetch_all_events
    list_events = fetch_all_events

    def fetch_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        for row in self.fetch_all_events():
            if str(row.get("event_id")) == str(event_id):
                return row
        return None

    get_event = fetch_event

    def replace_events_bulk(self, events: Sequence[Union[StorylineEvent, Dict[str, Any]]]) -> None:
        with self._lock:
            self._ensure_schema()
            conn = self._connect()
            try:
                conn.execute("DELETE FROM ground_truth_events")
                conn.commit()
            finally:
                self._close_if_ephemeral(conn)
        self.upsert_events_bulk(events)

    def upsert_events_bulk(self, events: Sequence[Union[StorylineEvent, Dict[str, Any]]]) -> None:
        if not events:
            return
        with self._lock:
            self._ensure_schema()
            conn = self._connect()
            try:
                rows_to_insert = []
                for ev in events:
                    ev_dict = ev.to_dict() if isinstance(ev, StorylineEvent) else dict(ev)
                    geo = ev_dict.get("geo") or [ev_dict.get("lat"), ev_dict.get("lon")]
                    rows_to_insert.append(
                        (
                            str(ev_dict["event_id"]),
                            str(ev_dict.get("event_type", "concert")),
                            str(ev_dict.get("category", "entertainment")),
                            str(ev_dict.get("size_tier", "medium")),
                            int(ev_dict.get("location", ev_dict.get("zone", 0))),
                            str(ev_dict.get("place_mention") or ev_dict.get("venue_name") or ""),
                            ev_dict.get("borough"),
                            float(geo[0]) if geo and geo[0] is not None else None,
                            float(geo[1]) if geo and len(geo) > 1 and geo[1] is not None else None,
                            str(ev_dict.get("time_start") or ev_dict.get("start_time")),
                            str(ev_dict.get("time_end") or ev_dict.get("end_time")),
                            int(ev_dict.get("magnitude", 0)),
                            str(ev_dict.get("impact", "moderate")),
                            int(ev_dict.get("retention_min", 30)),
                            str(ev_dict.get("description", "")),
                        )
                    )
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO ground_truth_events (
                        event_id, event_type, category, size_tier, location, place_mention,
                        borough, lat, lon, time_start, time_end, magnitude, impact,
                        retention_min, description
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_insert,
                )
                conn.commit()
            finally:
                self._close_if_ephemeral(conn)

    def upsert_event(self, event: Union[StorylineEvent, Dict[str, Any]]) -> None:
        self.upsert_events_bulk([event])

    def close(self) -> None:
        with self._lock:
            if self._persistent_conn is not None:
                self._persistent_conn.close()
                self._persistent_conn = None


EventDatabase = EventTruthDatabase


class GeneratorDebugDatabase:
    def __init__(self, db_path: Optional[Union[str, Path]] = "generator_debug.db") -> None:
        self.db_path = str(db_path) if db_path is not None else ":memory:"
        self._lock = threading.Lock()
        self._persistent_conn: Optional[sqlite3.Connection] = None
        if self.db_path == ":memory:":
            self._persistent_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._persistent_conn.row_factory = sqlite3.Row
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._persistent_conn is not None:
            return self._persistent_conn
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _close_if_ephemeral(self, conn: sqlite3.Connection) -> None:
        if self._persistent_conn is None:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS generation_runs (
                        run_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        storyline_json TEXT NOT NULL,
                        total_emitted INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS emitted_messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL,
                        message_id TEXT NOT NULL,
                        event_id TEXT NOT NULL,
                        emitted_ts TEXT NOT NULL,
                        source TEXT NOT NULL,
                        source_type TEXT NOT NULL,
                        source_id TEXT NOT NULL,
                        category TEXT NOT NULL,
                        text TEXT NOT NULL,
                        label TEXT NOT NULL,
                        error_type TEXT NOT NULL,
                        is_llm_generated INTEGER NOT NULL,
                        error_info_json TEXT NOT NULL,
                        truth_info_json TEXT NOT NULL,
                        seed INTEGER NOT NULL
                    )
                    """
                )
                conn.commit()
            finally:
                self._close_if_ephemeral(conn)

    def record_storyline(self, run_id: str, config_dict: Dict[str, Any], events: Sequence[StorylineEvent]) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO generation_runs VALUES (?, ?, ?, ?, 0)",
                    (
                        run_id,
                        datetime.utcnow().isoformat() + "Z",
                        json.dumps(config_dict, sort_keys=True, default=str),
                        json.dumps([e.to_dict() for e in events], default=str),
                    ),
                )
                conn.commit()
            finally:
                self._close_if_ephemeral(conn)

    def log_batch(
        self,
        run_id: str,
        config_dict: Dict[str, Any],
        events: Sequence[StorylineEvent],
        items: Sequence[GeneratedEventPayload],
        replace_storyline: bool = True,
    ) -> None:
        if replace_storyline:
            self.record_storyline(run_id, config_dict, events)
        with self._lock:
            conn = self._connect()
            try:
                conn.executemany(
                    """
                    INSERT INTO emitted_messages (
                        run_id, message_id, event_id, emitted_ts, source, source_type,
                        source_id, category, text, label, error_type, is_llm_generated,
                        error_info_json, truth_info_json, seed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            run_id,
                            item.message_id,
                            str(item.true_event_id or item.payload.get("event_id", "")),
                            str(item.payload["ts"]),
                            item.source,
                            str(item.payload["source_type"]),
                            str(item.payload["source_id"]),
                            str(item.payload["category"]),
                            str(item.payload["text"]),
                            str((item.debug.get("error_info") or {}).get("label", "true")),
                            str((item.debug.get("error_info") or {}).get("error_type", "none")),
                            int(item.debug.get("is_llm_generated", 0)),
                            json.dumps(item.debug.get("error_info") or {}, default=str),
                            json.dumps(item.debug.get("truth_info") or {}, default=str),
                            int(item.seed),
                        )
                        for item in items
                    ],
                )
                conn.execute(
                    "UPDATE generation_runs SET total_emitted = (SELECT COUNT(*) FROM emitted_messages WHERE run_id = ?) WHERE run_id = ?",
                    (run_id, run_id),
                )
                conn.commit()
            finally:
                self._close_if_ephemeral(conn)

    def close(self) -> None:
        with self._lock:
            if self._persistent_conn is not None:
                self._persistent_conn.close()
                self._persistent_conn = None


@dataclass(init=False)
class GeneratorConfig:
    messages_input_path: str = "../database/messages_input.csv"
    messages_ground_truth_path: str = "../database/messages_ground_truth.csv"
    source_types: List[str] = field(default_factory=lambda: list(VALID_SOURCE_TYPES))
    output_rate: float = 1.0
    messages_per_minute: float = 1.0
    runtime_limit: Optional[float] = 3600.0
    llm_usage_scale: float = 0.0
    llm_concurrency: int = 8
    realtime: bool = False
    debug: bool = True
    text_backend: str = "database"
    date: str = "091226-091226"
    time: str = "0000-2359"
    time_period: Optional[Any] = None
    sim_date: Optional[str] = None
    sim_minutes: Optional[int] = None
    num_events: int = 15
    amount_of_events: int = 15
    target_concurrent_events: Optional[int] = 15
    event_types: Optional[Dict[str, float]] = None
    event_type_distribution: Optional[Dict[str, float]] = None
    places: Union[str, List[Union[str, int]]] = "everywhere"
    locations: Union[str, List[Union[str, int]]] = "everywhere"
    storyline: StorylineConfig = field(default_factory=StorylineConfig)
    error_distribution: DualErrorDistribution = field(default_factory=lambda: DualErrorDistribution(DEFAULT_FLAT_ERROR_RATES))
    seed: int = 42
    messages_db_path: str = "../database/messages_input.csv"
    input_db_path: str = "../database/messages_input.csv"
    ground_truth_path: str = "../database/messages_ground_truth.csv"
    debug_db_path: Optional[str] = "generator_debug.db"
    truth_db_path: str = "event_truth.db"
    db_path: str = "event_truth.db"
    extra_params: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        messages_input_path: Optional[str] = None,
        messages_ground_truth_path: Optional[str] = None,
        source_types: Optional[Sequence[str]] = None,
        output_rate: Optional[float] = None,
        messages_per_minute: Optional[float] = None,
        runtime_limit: Optional[float] = 3600.0,
        llm_usage_scale: float = 0.0,
        llm_concurrency: int = 8,
        realtime: bool = False,
        debug: bool = True,
        date: str = "091226-091226",
        time: str = "0000-2359",
        time_period: Optional[Any] = None,
        sim_date: Optional[str] = None,
        sim_minutes: Optional[int] = None,
        num_events: Optional[int] = None,
        amount_of_events: Optional[int] = None,
        event_types: Optional[Union[Dict[str, float], List[str], str]] = None,
        event_type_distribution: Optional[Union[Dict[str, float], List[str], str]] = None,
        places: Optional[Union[str, List[Union[str, int]]]] = "everywhere",
        locations: Optional[Union[str, List[Union[str, int]]]] = None,
        storyline: Optional[Union[StorylineConfig, Dict[str, Any]]] = None,
        error_distribution: Optional[Dict[str, Any]] = None,
        seed: int = 42,
        messages_db_path: Optional[str] = None,
        debug_db_path: Optional[str] = None,
        truth_db_path: Optional[str] = None,
        db_path: Optional[str] = None,
        target_concurrent_events: Optional[int] = None,
        text_backend: str = "database",
        extra_params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        in_path = str(
            messages_input_path
            or messages_db_path
            or kwargs.pop("input_db_path", None)
            or "../database/messages_input.csv"
        )
        gt_path = str(
            messages_ground_truth_path
            or kwargs.pop("ground_truth_path", None)
            or "../database/messages_ground_truth.csv"
        )
        self.messages_input_path = in_path
        self.messages_db_path = in_path
        self.input_db_path = in_path
        self.messages_ground_truth_path = gt_path
        self.ground_truth_path = gt_path

        self.source_types = _normalize_source_types(source_types)
        raw_rate = messages_per_minute if messages_per_minute is not None else (output_rate if output_rate is not None else 1.0)
        validated_rate = _validate_positive_rate(raw_rate, name="messages_per_minute")
        self.output_rate = validated_rate
        self.messages_per_minute = validated_rate
        self.runtime_limit = float(runtime_limit) if runtime_limit is not None else None
        self.llm_usage_scale = max(0.0, min(1.0, float(llm_usage_scale)))
        self.llm_concurrency = max(1, int(llm_concurrency))
        self.realtime = bool(realtime)
        self.debug = bool(debug)
        self.text_backend = str(text_backend or "database")

        self.date = str(date) if date is not None else "091226-091226"
        self.time = str(time) if time is not None else "0000-2359"
        self.time_period = time_period
        self.sim_date = sim_date
        self.sim_minutes = int(sim_minutes) if sim_minutes is not None else None
        self.seed = int(seed) if seed is not None else 42

        resolved_truth = truth_db_path if truth_db_path is not None else (db_path or "event_truth.db")
        self.truth_db_path = str(resolved_truth)
        self.db_path = str(db_path) if db_path is not None else self.truth_db_path
        self.debug_db_path = (
            str(debug_db_path)
            if debug_db_path is not None
            else (":memory:" if self.truth_db_path == ":memory:" else "generator_debug.db")
        )

        st_dict: Dict[str, Any] = (
            storyline.to_dict()
            if isinstance(storyline, StorylineConfig)
            else (dict(storyline) if isinstance(storyline, dict) else {})
        )

        resolved_num_events = (
            num_events
            if num_events is not None
            else (
                amount_of_events
                if amount_of_events is not None
                else (
                    target_concurrent_events
                    if target_concurrent_events is not None
                    else st_dict.get("num_events", 15)
                )
            )
        )
        st_dict["num_events"] = max(0, int(resolved_num_events)) if resolved_num_events is not None else 15

        resolved_event_types = (
            event_types
            if event_types is not None
            else (event_type_distribution if event_type_distribution is not None else st_dict.get("event_types"))
        )
        if resolved_event_types is not None:
            st_dict["event_types"] = resolved_event_types

        raw_places = places if places is not None else (locations if locations is not None else "everywhere")
        norm_places = self._normalize_places(raw_places)
        self.places = norm_places
        self.locations = copy.deepcopy(norm_places)

        rem = dict(extra_params) if extra_params else {}
        for k, v in kwargs.items():
            rem[k] = v

        self.storyline = StorylineConfig(**st_dict)
        self.num_events = self.storyline.num_events
        self.amount_of_events = self.storyline.num_events
        self.target_concurrent_events = self.storyline.num_events
        norm_et = self.storyline.normalized_type_percentages()
        self.event_types = norm_et
        self.event_type_distribution = copy.deepcopy(norm_et)
        self.extra_params = rem
        self.error_distribution = _flatten_error_distribution(error_distribution)

        _, _, norm_d, norm_t = self.resolve_window()
        self.date = norm_d
        self.time = norm_t

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        extra = self.__dict__.get("extra_params")
        if isinstance(extra, dict) and name in extra:
            return extra[name]
        st = self.__dict__.get("storyline")
        if st is not None and hasattr(st, name):
            return getattr(st, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def normalized_type_percentages(self) -> Optional[Dict[str, float]]:
        """Return normalized percentage mapping for `event_types` (summing to 100.0) or None."""
        direct = _normalize_event_types_map(self.event_types)
        if direct is not None:
            return direct
        if self.storyline is not None:
            return self.storyline.normalized_type_percentages()
        return None

    def validate(self) -> bool:
        _validate_positive_rate(self.messages_per_minute, name="messages_per_minute")
        _normalize_source_types(self.source_types)
        return True

    @staticmethod
    def _normalize_places(raw_places: Any) -> Union[str, List[Union[str, int]]]:
        if raw_places is None:
            return "everywhere"
        if isinstance(raw_places, str):
            cleaned = raw_places.strip()
            if cleaned.lower() in ("", "everywhere", "all", "*", "any", "none", "null"):
                return "everywhere"
            if "," in cleaned:
                parts = [p.strip() for p in cleaned.split(",") if p.strip()]
                return parts if parts else "everywhere"
            return [int(cleaned)] if cleaned.isdigit() else [cleaned]
        if isinstance(raw_places, (list, tuple, set)):
            items: List[Union[str, int]] = []
            for p in raw_places:
                if p is None:
                    continue
                if isinstance(p, int) and not isinstance(p, bool):
                    items.append(int(p))
                else:
                    s = str(p).strip()
                    if not s:
                        continue
                    if s.lower() in ("everywhere", "all", "*"):
                        return "everywhere"
                    items.append(int(s) if s.isdigit() else s)
            return items if items else "everywhere"
        return "everywhere"

    def resolve_window(self) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp], str, str]:
        return resolve_time_bounds(
            time_period=self.time_period,
            date_range=self.date if self.time_period is None else None,
            time_range=self.time if self.time_period is None else None,
            sim_date=self.sim_date,
            sim_minutes=self.sim_minutes,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "messages_input_path": self.messages_input_path,
            "messages_ground_truth_path": self.messages_ground_truth_path,
            "time_period": copy.deepcopy(self.time_period),
            "num_events": int(self.num_events),
            "event_types": copy.deepcopy(self.normalized_type_percentages()),
            "places": copy.deepcopy(self.places),
            "source_types": list(self.source_types),
            "output_rate": float(self.output_rate),
            "messages_per_minute": float(self.messages_per_minute),
            "error_distribution": dict(self.error_distribution),
            "runtime_limit": self.runtime_limit,
            "llm_usage_scale": float(self.llm_usage_scale),
            "debug": bool(self.debug),
            "seed": int(self.seed),
            "storyline": self.storyline.to_dict(),
            "truth_db_path": self.truth_db_path,
            "db_path": self.db_path,
            "debug_db_path": self.debug_db_path,
        }
        out.update(self.extra_params)
        return out

    def apply_overrides(self, **overrides: Any) -> "GeneratorConfig":
        base = self.to_dict()
        if overrides.get("storyline_overrides"):
            st = dict(base["storyline"])
            for k, v in overrides["storyline_overrides"].items():
                if v is not None:
                    st[k] = v
            base["storyline"] = st
            if "num_events" in overrides["storyline_overrides"] and overrides["storyline_overrides"]["num_events"] is not None:
                base["num_events"] = int(overrides["storyline_overrides"]["num_events"])
        for k in (
            "time_period",
            "sim_date",
            "sim_minutes",
            "num_events",
            "event_types",
            "places",
            "llm_usage_scale",
            "source_types",
            "error_distribution",
            "seed",
            "messages_input_path",
            "messages_ground_truth_path",
        ):
            if overrides.get(k) is not None:
                base[k] = overrides[k]
        if overrides.get("output_rate") is not None:
            r = _validate_positive_rate(overrides["output_rate"], name="messages_per_minute")
            base["output_rate"] = r
            base["messages_per_minute"] = r
        return GeneratorConfig(**base)

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "GeneratorConfig":
        return load_generator_config(path)


def _parse_config_value(raw_val: str) -> Any:
    s = raw_val.strip()
    if s == "" or s.lower() in ("none", "null"):
        return None
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(s)
        except Exception:
            pass
    if "," in s:
        return [item.strip() for item in s.split(",") if item.strip()]
    return s


def load_generator_config(config_path: Optional[Union[str, Path]] = None) -> GeneratorConfig:
    if config_path is None:
        return GeneratorConfig()
    resolved = _resolve_existing_path(config_path)
    if resolved is None or not resolved.exists():
        return GeneratorConfig()

    if resolved.suffix.lower() == ".py":
        spec = importlib.util.spec_from_file_location(f"cfg_mod_{uuid.uuid4().hex[:8]}", resolved)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for attr_name in ("GENERATOR_CONFIG", "EVENT_GENERATOR_CONFIG", "CONFIG", "config"):
                candidate = getattr(mod, attr_name, None)
                if isinstance(candidate, GeneratorConfig):
                    return candidate
                if isinstance(candidate, dict):
                    return GeneratorConfig(**candidate)
            merged_py: Dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
            for k in DEFAULT_CONFIG:
                if hasattr(mod, k):
                    merged_py[k] = getattr(mod, k)
                elif hasattr(mod, k.upper()):
                    merged_py[k] = getattr(mod, k.upper())
            return GeneratorConfig(**merged_py)

    raw_text = resolved.read_text(encoding="utf-8").strip()
    if not raw_text:
        return GeneratorConfig()

    if resolved.suffix.lower() == ".json" or raw_text.startswith("{"):
        data = json.loads(raw_text)
        return GeneratorConfig(**data)

    merged: Dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        sep = "=" if "=" in stripped else (":" if ":" in stripped else None)
        if sep is None:
            continue
        k, v = stripped.split(sep, 1)
        key = k.strip()
        val = _parse_config_value(v)
        if "." in key:
            parent, child = key.split(".", 1)
            if isinstance(merged.get(parent), dict):
                merged[parent][child] = val
        else:
            merged[key] = val
    return GeneratorConfig(**merged)


load_config = load_generator_config


class EventStreamGenerator:
    """Pulls raw input messages from `messages_input.csv` for EventIngestor, tracks true vs.
    false/corrupt event ground truths from `messages_ground_truth.csv`, and enforces
    configured time windows, venues, source types, event types, and error rates."""

    def __init__(
        self,
        zones: Optional[Any] = None,
        config: Optional[Union[GeneratorConfig, Dict[str, Any]]] = None,
        backend: Optional[Any] = None,
        config_path: Optional[Union[str, Path]] = None,
        db_path: Optional[Union[str, Path]] = None,
        truth_db_path: Optional[Union[str, Path]] = None,
        messages_db_path: Optional[Union[str, Path]] = None,
        messages_input_path: Optional[Union[str, Path]] = None,
        messages_ground_truth_path: Optional[Union[str, Path]] = None,
        debug_db_path: Optional[Union[str, Path]] = None,
        target_concurrent_events: Optional[int] = None,
        messages_per_minute: Optional[float] = None,
        seed: Optional[int] = None,
        **_: Any,
    ) -> None:
        self.lock = threading.RLock()
        if zones is not None and isinstance(zones, (GeneratorConfig, dict)) and config is None:
            config = zones
            self.zones = None
        else:
            self.zones = zones

        if isinstance(config, GeneratorConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = GeneratorConfig(**config)
        elif config_path is not None:
            self.config = load_generator_config(config_path)
        else:
            self.config = GeneratorConfig()

        self.cfg = self.config

        overrides: Dict[str, Any] = {}
        if messages_per_minute is not None:
            overrides["output_rate"] = messages_per_minute
        if seed is not None:
            overrides["seed"] = seed
        if target_concurrent_events is not None:
            overrides["num_events"] = int(target_concurrent_events)
            overrides["storyline_overrides"] = {"num_events": int(target_concurrent_events)}
        if overrides:
            self.config = self.config.apply_overrides(**overrides)
            self.cfg = self.config

        if truth_db_path is not None or db_path is not None:
            t_path = str(truth_db_path if truth_db_path is not None else db_path)
            self.config.truth_db_path = t_path
            self.config.db_path = t_path
        if messages_input_path is not None or messages_db_path is not None:
            in_p = str(messages_input_path if messages_input_path is not None else messages_db_path)
            self.config.messages_input_path = in_p
            self.config.messages_db_path = in_p
            self.config.input_db_path = in_p
        if messages_ground_truth_path is not None:
            gt_p = str(messages_ground_truth_path)
            self.config.messages_ground_truth_path = gt_p
            self.config.ground_truth_path = gt_p
        if debug_db_path is not None:
            self.config.debug_db_path = str(debug_db_path)

        self.llm_backend = backend
        self.backend = backend
        self.run_id = f"RUN_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.truth_db = EventTruthDatabase(self.config.truth_db_path)
        self.db = self.truth_db
        self.debug_db = GeneratorDebugDatabase(self.config.debug_db_path)

        self.input_df: pd.DataFrame = pd.DataFrame()
        self.ground_truth_df: pd.DataFrame = pd.DataFrame()
        self.joined_df: pd.DataFrame = pd.DataFrame()
        self.all_db_events: List[TrueEvent] = []
        self.false_event_ids: Set[str] = set()
        self.event_truth_map: Dict[str, Dict[str, Any]] = {}
        self.storyline_events: List[TrueEvent] = []
        self.events: List[TrueEvent] = self.storyline_events
        self._schedule: List[GeneratedEventPayload] = []
        self._cursor: int = 0
        self.message_counter: int = 0
        self.rng = random.Random(self.config.seed)
        self.current_time: Optional[pd.Timestamp] = None
        self._window_start: pd.Timestamp = pd.Timestamp("2026-09-12 10:00:00")
        self._window_end: pd.Timestamp = pd.Timestamp("2026-09-12 12:00:00")

        self._load_databases()
        self._select_subset_and_schedule()

    @property
    def gen_state(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "messages_input_rows": len(self.input_df),
            "messages_ground_truth_rows": len(self.ground_truth_df),
            "db_events_available": len(self.all_db_events),
            "false_events_tracked": len(self.false_event_ids),
            "selected_events": len(self.storyline_events),
            "scheduled_messages": len(self._schedule),
            "emitted_messages": self._cursor,
            "remaining_messages": max(0, len(self._schedule) - self._cursor),
        }

    @staticmethod
    def _read_table(path: Optional[Path]) -> pd.DataFrame:
        if path is None or not path.exists():
            return pd.DataFrame()
        suf = path.suffix.lower()
        if suf in (".db", ".sqlite", ".sqlite3"):
            conn = sqlite3.connect(str(path))
            try:
                tbl = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchone()
                return pd.read_sql_query(f"SELECT * FROM {tbl[0]}", conn) if tbl else pd.DataFrame()
            finally:
                conn.close()
        if suf == ".json":
            return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
        return pd.read_csv(path)

    def _load_databases(self) -> None:
        in_path = _resolve_existing_path(self.config.messages_input_path)
        gt_path = _resolve_existing_path(self.config.messages_ground_truth_path)

        raw_in = self._read_table(in_path)
        raw_gt = self._read_table(gt_path)

        if raw_in.empty and not raw_gt.empty:
            keep = [c for c in ("message_id", "timestamp", "source_type", "source_id", "message") if c in raw_gt.columns]
            raw_in = raw_gt[keep].copy()

        self.input_df = self._normalize_input_df(raw_in)
        self.ground_truth_df = self._normalize_ground_truth_df(raw_gt)

        if not self.input_df.empty and not self.ground_truth_df.empty and "message_id" in self.ground_truth_df.columns:
            gt_extra_cols = [c for c in self.ground_truth_df.columns if c not in ("timestamp", "source_type", "source_id", "message")]
            gt_dedup = self.ground_truth_df[gt_extra_cols].drop_duplicates(subset=["message_id"], keep="first")
            merged = self.input_df.merge(gt_dedup, on="message_id", how="left")
        elif not self.input_df.empty:
            merged = self.input_df.copy()
        else:
            merged = self.ground_truth_df.copy()

        merged = self._enrich_joined_df(merged)
        self.joined_df = merged
        self.all_db_events = self._build_events_from_df(merged)

    @staticmethod
    def _normalize_input_df(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=["message_id", "ts", "source_type", "source_group", "source_id", "text"])
        out = df.copy()
        if "message_id" not in out.columns:
            out["message_id"] = [f"MSG_{i+1:05d}" for i in range(len(out))]
        if "ts" not in out.columns:
            for cand in ("timestamp", "created_at", "time"):
                if cand in out.columns:
                    out["ts"] = out[cand]
                    break
        if "ts" not in out.columns:
            out["ts"] = "2026-09-12 10:00"
        if "text" not in out.columns:
            for cand in ("message", "content", "body"):
                if cand in out.columns:
                    out["text"] = out[cand]
                    break
        if "text" not in out.columns:
            out["text"] = ""
        if "source_type" not in out.columns:
            out["source_type"] = "Social Media"
        if "source_id" not in out.columns:
            out["source_id"] = "db_source"

        out["message_id"] = out["message_id"].astype(str).str.strip()
        out["source_group"] = out["source_type"].map(
            lambda x: SOURCE_TYPE_CANONICAL.get(str(x).strip().lower(), "Social Media")
        )
        out["ts_parsed"] = pd.to_datetime(out["ts"], errors="coerce")
        return out

    @staticmethod
    def _normalize_ground_truth_df(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        out = df.copy()
        if "message_id" in out.columns:
            out["message_id"] = out["message_id"].astype(str).str.strip()
        return out

    def _enrich_joined_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        out = df.copy()

        if "event_id" not in out.columns:
            out["event_id"] = [f"EVT_{i+1:05d}" for i in range(len(out))]
        else:
            out["event_id"] = out["event_id"].fillna("").astype(str).str.strip()
            missing_mask = out["event_id"] == ""
            if missing_mask.any():
                out.loc[missing_mask, "event_id"] = [f"EVT_ROW_{i+1:05d}" for i in range(int(missing_mask.sum()))]

        def _clean_err(val: Any) -> str:
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return "none"
            s = str(val).strip().lower()
            return "none" if s in ("", "none", "nan", "null", "clean", "false", "0") else s

        if "error_type" not in out.columns:
            out["error_type"] = "none"
        else:
            out["error_type"] = out["error_type"].map(_clean_err)

        if "error_category" not in out.columns:
            out["error_category"] = out["error_type"].map(lambda e: "none" if e == "none" else "value_errors")
        else:
            out["error_category"] = out["error_category"].fillna("none").astype(str)

        if "label" not in out.columns:
            out["label"] = out["error_type"].map(lambda e: "true" if e == "none" else "misinformation")
        else:
            out["label"] = out["label"].fillna("true").astype(str).str.strip().str.lower()

        if "venue_name" not in out.columns:
            for cand in ("true_venue_name", "place_mention", "venue"):
                if cand in out.columns:
                    out["venue_name"] = out[cand]
                    break
        if "venue_name" not in out.columns:
            out["venue_name"] = "Manhattan"
        else:
            out["venue_name"] = out["venue_name"].fillna("Manhattan").astype(str)

        if "tlc_zone_id" not in out.columns:
            for cand in ("true_location", "zone_id", "location", "zone"):
                if cand in out.columns:
                    out["tlc_zone_id"] = out[cand]
                    break
        if "tlc_zone_id" not in out.columns:
            out["tlc_zone_id"] = 186
        else:
            out["tlc_zone_id"] = pd.to_numeric(out["tlc_zone_id"], errors="coerce").fillna(186).astype(int)

        inferred = [
            _infer_event_type_and_category(txt, et)
            for txt, et in zip(
                out["text"].fillna("").astype(str),
                out["event_type"].tolist() if "event_type" in out.columns else [None] * len(out),
            )
        ]
        out["event_type"] = [x[0] for x in inferred]
        out["category"] = [x[1] for x in inferred]
        return out

    @staticmethod
    def _first_non_null(grp: pd.DataFrame, col_names: Sequence[str]) -> Any:
        for col in col_names:
            if col in grp.columns:
                non_null = grp[col].dropna()
                if not non_null.empty:
                    return non_null.iloc[0]
        return None

    def _build_events_from_df(self, df: pd.DataFrame) -> List[TrueEvent]:
        if df is None or df.empty:
            return []
        events: List[TrueEvent] = []
        venue_hood = {v["name"].lower(): v["hood"] for v in KNOWN_VENUES_META}

        for ev_id, grp in df.groupby("event_id", sort=False):
            ev_id_str = str(ev_id)
            clean_rows = grp[(grp["label"] == "true") & (grp["error_type"] == "none")]
            ref_grp = clean_rows if not clean_rows.empty else grp
            first = ref_grp.iloc[0]

            ts_series = grp["ts_parsed"].dropna() if "ts_parsed" in grp.columns else pd.Series(dtype="datetime64[ns]")
            post_ts = ts_series.min() if not ts_series.empty else pd.Timestamp("2026-09-12 10:00:00")

            s_raw = self._first_non_null(ref_grp, ("true_start_time", "time_start", "start_time", "claimed_start_time"))
            e_raw = self._first_non_null(ref_grp, ("true_end_time", "time_end", "end_time", "claimed_end_time"))
            s_ts = _parse_iso_ts(s_raw) or post_ts
            e_ts = _parse_iso_ts(e_raw) or (s_ts + pd.Timedelta(hours=2))
            if e_ts <= s_ts:
                e_ts = s_ts + pd.Timedelta(hours=2)

            mag_raw = self._first_non_null(ref_grp, ("true_magnitude", "magnitude", "attendance"))
            is_fabricated_false = (
                clean_rows.empty
                and (grp["label"] == "false").all()
                and (mag_raw is None or int(float(mag_raw)) <= 0)
            )

            if mag_raw is None or (isinstance(mag_raw, float) and math.isnan(mag_raw)) or int(float(mag_raw)) <= 0:
                c_mag = self._first_non_null(grp, ("claimed_magnitude",))
                mag_val = int(float(c_mag)) if (c_mag is not None and not pd.isna(c_mag) and int(float(c_mag)) > 0) else 1000
            else:
                mag_val = int(float(mag_raw))

            v_name = str(first.get("venue_name") or "Manhattan")
            loc_id = int(first.get("tlc_zone_id") or 186)
            etype = str(first.get("event_type") or "concert")
            cat = str(first.get("category") or "entertainment")
            hood = venue_hood.get(v_name.lower(), "Manhattan")

            ev = TrueEvent(
                event_id=ev_id_str,
                event_type=etype,
                location=loc_id,
                start_time=s_ts,
                end_time=e_ts,
                magnitude=mag_val,
                venue_name=v_name,
                category=cat,
                borough=hood,
                description=str(first.get("text") or ""),
            )

            self.event_truth_map[ev_id_str] = {
                "event_id": ev_id_str,
                "is_real_event": not is_fabricated_false,
                "has_clean_reports": not clean_rows.empty,
                "clean_message_count": int(len(clean_rows)),
                "corrupt_message_count": int(len(grp) - len(clean_rows)),
                "event": ev.to_dict(),
            }

            if is_fabricated_false:
                self.false_event_ids.add(ev_id_str)
            else:
                events.append(ev)

        return events

    def _matches_places(self, df: pd.DataFrame) -> pd.DataFrame:
        places = self.config.places
        if places == "everywhere" or not places or df.empty:
            return df

        target_zones: Set[int] = set()
        target_names: Set[str] = set()

        alias_to_canonical: Dict[str, str] = {}
        hood_to_zones: Dict[str, Set[int]] = {}
        for v in KNOWN_VENUES_META:
            cname = v["name"].lower()
            alias_to_canonical[cname] = cname
            for al in v["aliases"]:
                alias_to_canonical[al.lower()] = cname
            hood_to_zones.setdefault(v["hood"].lower(), set()).add(int(v["zone"]))

        if self.zones is not None and hasattr(self.zones, "names"):
            for zid, zname in self.zones.names.items():
                alias_to_canonical[str(zname).lower()] = str(zname).lower()

        for p in places:
            if isinstance(p, int):
                target_zones.add(int(p))
                continue
            s = str(p).strip().lower()
            if not s:
                continue
            if s.isdigit():
                target_zones.add(int(s))
                continue
            if s in alias_to_canonical:
                target_names.add(alias_to_canonical[s])
            if s in hood_to_zones:
                target_zones.update(hood_to_zones[s])
            target_names.add(s)

        def _row_ok(row: pd.Series) -> bool:
            zid = int(row.get("tlc_zone_id", -1))
            if zid in target_zones:
                return True
            vname = str(row.get("venue_name") or "").strip().lower()
            if vname in target_names:
                return True
            for t in target_names:
                if t and (t in vname or vname in t):
                    return True
            if self.zones is not None and hasattr(self.zones, "names") and zid in self.zones.names:
                zlabel = str(self.zones.names[zid]).lower()
                if any(t and t in zlabel for t in target_names):
                    return True
            return False

        mask = df.apply(_row_ok, axis=1)
        return df[mask]

    def _filter_by_time_period(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
        if df.empty or "ts_parsed" not in df.columns or df["ts_parsed"].dropna().empty:
            s_def = pd.Timestamp("2026-09-12 10:00:00")
            e_def = pd.Timestamp("2026-09-12 12:00:00")
            return df, s_def, e_def

        db_min = df["ts_parsed"].dropna().min()
        db_max = df["ts_parsed"].dropna().max()
        req_start, req_end, _, _ = self.config.resolve_window()

        if req_start is None or req_end is None:
            return df, db_min, db_max

        exact = df[(df["ts_parsed"] >= req_start) & (df["ts_parsed"] <= req_end)]
        if not exact.empty:
            return exact, req_start, req_end

        base_day = db_min.floor("D")
        s_clock = base_day + pd.Timedelta(hours=req_start.hour, minutes=req_start.minute, seconds=req_start.second)
        e_clock = base_day + pd.Timedelta(hours=req_end.hour, minutes=req_end.minute, seconds=req_end.second)
        if e_clock < s_clock:
            e_clock += pd.Timedelta(days=1)
        clock_match = df[(df["ts_parsed"] >= s_clock) & (df["ts_parsed"] <= e_clock)]
        if not clock_match.empty:
            return clock_match, s_clock, e_clock

        return df, db_min, db_max

    @staticmethod
    def _event_matches_requested_type(ev_type: str, ev_cat: str, req_type: str) -> bool:
        rt = req_type.strip().lower()
        et = ev_type.strip().lower()
        ec = ev_cat.strip().lower()
        if rt == et or rt == ec:
            return True
        expanded = EVENT_TYPE_ALIASES.get(rt, {rt})
        return et in expanded or ec in expanded or any(tok in et for tok in expanded)

    def _select_subset_and_schedule(self) -> None:
        df = self.joined_df.copy()
        if df.empty:
            self._window_start = pd.Timestamp("2026-09-12 10:00:00")
            self._window_end = pd.Timestamp("2026-09-12 12:00:00")
            self.storyline_events = []
            self.events = self.storyline_events
            self._schedule = []
            self._cursor = 0
            return

        # 1. Filter by configured time_period
        df, win_start, win_end = self._filter_by_time_period(df)
        self._window_start = win_start
        self._window_end = win_end

        # 2. Filter by configured places
        df = self._matches_places(df)

        # 3. Filter by configured source_types
        allowed_sources = set(_normalize_source_types(self.config.source_types))
        if "source_group" in df.columns:
            src_sub = df[df["source_group"].isin(allowed_sources)]
            if not src_sub.empty:
                df = src_sub

        if df.empty:
            self.storyline_events = []
            self.events = self.storyline_events
            self._schedule = []
            self._cursor = 0
            return

        # 4. Build candidate real events in this filtered slice
        cand_events = self._build_events_from_df(df)
        ev_by_id = {ev.event_id: ev for ev in cand_events}

        ev_error_type: Dict[str, str] = {}
        for ev_id, grp in df.groupby("event_id", sort=False):
            clean_sub = grp[(grp["label"] == "true") & (grp["error_type"] == "none")]
            ev_error_type[str(ev_id)] = "none" if not clean_sub.empty else str(grp.iloc[0].get("error_type", "none"))

        rng = random.Random(self.config.seed)
        target_n = self.config.num_events if self.config.num_events > 0 else len(cand_events)
        target_n = min(target_n, len(cand_events))

        # 5. Select `num_events` matching `event_types` percentage breakdown & `error_distribution`
        err_dist = dict(self.config.error_distribution)
        total_err_pct = min(100.0, sum(err_dist.values()))
        clean_pct = max(0.0, 100.0 - total_err_pct)
        desired_err_weights = {"none": clean_pct, **err_dist}

        def _weighted_sample_events(pool: List[TrueEvent], k: int) -> List[TrueEvent]:
            if k <= 0 or not pool:
                return []
            if len(pool) <= k:
                out_list = list(pool)
                rng.shuffle(out_list)
                return out_list
            by_err: Dict[str, List[TrueEvent]] = {}
            for ev in pool:
                et = ev_error_type.get(ev.event_id, "none")
                by_err.setdefault(et, []).append(ev)
            for b in by_err.values():
                rng.shuffle(b)

            err_quotas = allocate_percentage_counts(k, desired_err_weights)
            chosen: List[TrueEvent] = []
            chosen_ids: Set[str] = set()
            for et, q in err_quotas.items():
                if q <= 0:
                    continue
                avail = [e for e in by_err.get(et, []) if e.event_id not in chosen_ids]
                take = avail[:q]
                for e in take:
                    chosen.append(e)
                    chosen_ids.add(e.event_id)
            if len(chosen) < k:
                rem = [e for e in pool if e.event_id not in chosen_ids]
                rng.shuffle(rem)
                chosen.extend(rem[: k - len(chosen)])
            return chosen

        type_pcts = self.config.normalized_type_percentages()
        selected_events: List[TrueEvent] = []
        selected_ids: Set[str] = set()

        if type_pcts:
            type_quotas = allocate_percentage_counts(target_n, type_pcts)
            for req_type, quota in type_quotas.items():
                if quota <= 0:
                    continue
                matching_pool = [
                    ev
                    for ev in cand_events
                    if ev.event_id not in selected_ids
                    and self._event_matches_requested_type(ev.event_type, ev.category, req_type)
                ]
                picked = _weighted_sample_events(matching_pool, quota)
                for ev in picked:
                    selected_events.append(ev)
                    selected_ids.add(ev.event_id)

        if len(selected_events) < target_n:
            remaining_pool = [ev for ev in cand_events if ev.event_id not in selected_ids]
            picked = _weighted_sample_events(remaining_pool, target_n - len(selected_events))
            for ev in picked:
                selected_events.append(ev)
                selected_ids.add(ev.event_id)

        # Align selected storyline event dates to configured time_period date if needed
        req_start, _, _, _ = self.config.resolve_window()
        if req_start is not None and selected_events:
            base_day = selected_events[0].time_start.floor("D")
            req_day = req_start.floor("D")
            if base_day != req_day:
                shift = req_day - base_day
                for ev in selected_events:
                    ev.time_start = ev.time_start + shift
                    ev.time_end = ev.time_end + shift

        selected_events.sort(key=lambda e: (e.time_start, e.event_id))
        self.storyline_events = selected_events
        self.events = self.storyline_events

        # Persist ONLY the active true storyline events to truth_db
        self.truth_db.replace_events_bulk(self.storyline_events)

        # 6. Collect messages for selected events (and fabricated false-event distractors if error rates > 0)
        sub_df = df[df["event_id"].isin(selected_ids)].copy()

        allowed_error_types = {"none"} | {k for k, v in err_dist.items() if float(v) > 0.0}
        filtered_msg_df = sub_df[sub_df["error_type"].isin(allowed_error_types)].copy()
        if not filtered_msg_df.empty:
            sub_df = filtered_msg_df

        if self.false_event_ids and total_err_pct > 0.0:
            false_df = df[df["event_id"].isin(self.false_event_ids) & df["error_type"].isin(allowed_error_types)].copy()
            if not false_df.empty:
                max_false_msgs = max(1, int(round(len(sub_df) * (total_err_pct / 100.0))))
                sub_df = pd.concat([sub_df, false_df.head(max_false_msgs)], ignore_index=True)

        if "ts_parsed" in sub_df.columns:
            sub_df = sub_df.sort_values(["ts_parsed", "message_id"], kind="mergesort")

        payloads: List[GeneratedEventPayload] = []
        for _, row in sub_df.iterrows():
            ev_id = str(row["event_id"])
            ev = ev_by_id.get(ev_id)
            msg_id = str(row["message_id"])
            msg_ts = row["ts_parsed"] if pd.notna(row["ts_parsed"]) else win_start
            iso_ts = msg_ts.isoformat()
            s_group = str(row.get("source_group") or "Social Media")
            s_api = SOURCE_GROUP_TO_API_TYPE.get(s_group, "twitter")
            s_id = str(row.get("source_id") or "db_source")
            text = str(row.get("text") or "")

            err_type = str(row.get("error_type") or "none")
            err_cat = str(row.get("error_category") or ("none" if err_type == "none" else "value_errors"))
            label = str(row.get("label") or ("true" if err_type == "none" else "misinformation"))
            is_corrupt = err_type != "none" or label != "true"

            true_start_ts = _parse_iso_ts(row.get("true_start_time", row.get("time_start", row.get("start_time"))))
            true_end_ts = _parse_iso_ts(row.get("true_end_time", row.get("time_end", row.get("end_time"))))
            claimed_start_ts = _parse_iso_ts(row.get("claimed_start_time"))
            claimed_end_ts = _parse_iso_ts(row.get("claimed_end_time"))

            true_mag_raw = row.get("true_magnitude", row.get("magnitude", row.get("attendance")))
            true_mag = (
                int(float(true_mag_raw))
                if (true_mag_raw is not None and not pd.isna(true_mag_raw))
                else (int(ev.magnitude) if ev is not None else 0)
            )
            claimed_mag_raw = row.get("claimed_magnitude")
            claimed_mag = (
                int(float(claimed_mag_raw))
                if (claimed_mag_raw is not None and not pd.isna(claimed_mag_raw))
                else None
            )

            ev_cat = ev.category if ev is not None else str(row.get("category") or "entertainment")

            payload = {
                "message_id": msg_id,
                "ts": iso_ts,
                "timestamp": iso_ts,
                "source_type": s_api,
                "source_name": s_group,
                "author": s_id,
                "source_id": s_id,
                "category": ev_cat,
                "text": text,
            }

            error_info = {
                "label": label,
                "error_category": err_cat,
                "error_type": err_type,
                "is_corrupt": is_corrupt,
                "is_adversarial": err_type in ADVERSARIAL_ERROR_TYPES,
                "fields_with_errors": list(ERROR_FIELDS_MAP.get(err_type, [])),
                "claimed_venue_name": None if pd.isna(row.get("claimed_venue_name")) else str(row.get("claimed_venue_name")),
                "claimed_start_time": claimed_start_ts.isoformat() if claimed_start_ts is not None else None,
                "claimed_end_time": claimed_end_ts.isoformat() if claimed_end_ts is not None else None,
                "claimed_magnitude": claimed_mag,
            }

            truth_info = {
                "storyline_event_id": ev.event_id if ev is not None else ev_id,
                "event_id": ev.event_id if ev is not None else ev_id,
                "is_real_event": ev is not None,
                "event_type": ev.event_type if ev is not None else str(row.get("event_type") or "concert"),
                "size_tier": ev.size_tier if ev is not None else "small",
                "venue_name": ev.venue_name if ev is not None else str(row.get("venue_name") or "Manhattan"),
                "place_mention": ev.venue_name if ev is not None else str(row.get("venue_name") or "Manhattan"),
                "location": int(ev.location) if ev is not None else int(row.get("tlc_zone_id") or 186),
                "borough": ev.borough if ev is not None else "Manhattan",
                "time_start": true_start_ts.isoformat() if true_start_ts is not None else None,
                "start_time": true_start_ts.isoformat() if true_start_ts is not None else None,
                "time_end": true_end_ts.isoformat() if true_end_ts is not None else None,
                "end_time": true_end_ts.isoformat() if true_end_ts is not None else None,
                "magnitude": true_mag,
                "impact": ev.impact if ev is not None else "low",
                "label": label,
                "error_category": err_cat,
                "error_type": err_type,
                "db_source_row": msg_id,
            }

            dbg = (
                {
                    "is_llm_generated": 0,
                    "error_info": error_info,
                    "truth_info": truth_info,
                }
                if self.config.debug
                else {}
            )

            payloads.append(
                GeneratedEventPayload(
                    message_id=msg_id,
                    source=s_group,
                    payload=payload,
                    debug=dbg,
                    seed=self.config.seed,
                    timestamp_obj=msg_ts,
                )
            )

        self._schedule = payloads
        self._cursor = 0
        self.debug_db.record_storyline(self.run_id, self.config.to_dict(), self.storyline_events)

    @staticmethod
    def _align_item_to_sim_time(item: GeneratedEventPayload, sim_ts: pd.Timestamp, cycle: int = 0) -> GeneratedEventPayload:
        """Align a database message's timestamp and ground-truth day to the active simulation clock."""
        orig_ts = item.timestamp
        day_shift = sim_ts.floor("D") - orig_ts.floor("D")
        new_msg_id = item.message_id if cycle == 0 else f"{item.message_id}_r{cycle}"

        payload_copy = copy.deepcopy(item.payload)
        payload_copy["message_id"] = new_msg_id
        payload_copy["ts"] = sim_ts.isoformat()
        payload_copy["timestamp"] = sim_ts.isoformat()

        dbg_copy = copy.deepcopy(item.debug)
        if isinstance(dbg_copy.get("truth_info"), dict) and day_shift != pd.Timedelta(0):
            t_info = dbg_copy["truth_info"]
            for k in ("time_start", "start_time", "time_end", "end_time"):
                parsed = _parse_iso_ts(t_info.get(k))
                if parsed is not None:
                    t_info[k] = (parsed + day_shift).isoformat()
        if isinstance(dbg_copy.get("error_info"), dict) and day_shift != pd.Timedelta(0):
            e_info = dbg_copy["error_info"]
            for k in ("claimed_start_time", "claimed_end_time"):
                parsed = _parse_iso_ts(e_info.get(k))
                if parsed is not None:
                    e_info[k] = (parsed + day_shift).isoformat()

        return GeneratedEventPayload(
            message_id=new_msg_id,
            source=item.source,
            payload=payload_copy,
            debug=dbg_copy,
            seed=item.seed,
            timestamp_obj=sim_ts,
        )

    def add_true_event(self, true_event: Any) -> TrueEvent:
        with self.lock:
            ev = TrueEvent.from_any(true_event, zones=self.zones)
            self.truth_db.upsert_event(ev)
            for idx, existing in enumerate(self.storyline_events):
                if existing.event_id == ev.event_id:
                    self.storyline_events[idx] = ev
                    return ev
            self.storyline_events.append(ev)
            return ev

    def generate(
        self,
        true_event: Optional[Any] = None,
        start_time: Optional[Union[pd.Timestamp, datetime, str]] = None,
        end_time: Optional[Union[pd.Timestamp, datetime, str]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> List[GeneratedEventPayload]:
        with self.lock:
            if true_event is not None:
                self.add_true_event(true_event)
            s_ts = _parse_iso_ts(start_time) if start_time is not None else self._window_start
            e_ts = _parse_iso_ts(end_time) if end_time is not None else self._window_end
            out = [
                item
                for item in self._schedule
                if (s_ts is None or item.timestamp >= s_ts) and (e_ts is None or item.timestamp <= e_ts)
            ]
            if out:
                self.debug_db.log_batch(self.run_id, self.config.to_dict(), self.storyline_events, out, replace_storyline=False)
            return out

    def trusted_reports(
        self,
        true_event: Optional[Any] = None,
        attr: Optional[Any] = None,
        now: Optional[Union[pd.Timestamp, datetime, str, float, int]] = None,
        **_: Any,
    ) -> List[GeneratedEventPayload]:
        with self.lock:
            now_ts = _parse_iso_ts(now, preserve_tz=True) if now is not None else self._window_start
            ev = self.add_true_event(true_event) if true_event is not None else (self.storyline_events[0] if self.storyline_events else None)
            if ev is None or ev.event_id in self.false_event_ids:
                return []

            db_trusted_row = None
            if not self.joined_df.empty:
                sub = self.joined_df[
                    (self.joined_df["event_id"].astype(str) == ev.event_id)
                    & (self.joined_df["label"] == "true")
                    & (self.joined_df["error_type"] == "none")
                    & (self.joined_df["source_group"] == "Official Feeds")
                ]
                if sub.empty:
                    sub = self.joined_df[
                        (self.joined_df["event_id"].astype(str) == ev.event_id)
                        & (self.joined_df["label"] == "true")
                        & (self.joined_df["error_type"] == "none")
                    ]
                if not sub.empty:
                    db_trusted_row = sub.iloc[0]

            s_ts = _parse_iso_ts(ev.time_start, ref_tz=now_ts.tzinfo) or now_ts
            e_ts = _parse_iso_ts(ev.time_end, ref_tz=now_ts.tzinfo) or (s_ts + pd.Timedelta(hours=2))
            attr_label = ",".join(str(a) for a in attr) if isinstance(attr, (list, tuple, set)) else str(attr or "all")
            txt = (
                str(db_trusted_row["text"])
                if db_trusted_row is not None
                else (
                    f"OFFICIAL VERIFIED REPORT [{ev.event_id}] (verified={attr_label}): "
                    f"{ev.event_type.title()} at {ev.venue_name} (Zone {ev.location}), "
                    f"starts at {s_ts.isoformat()}, ends at {e_ts.isoformat()}, attendance {ev.magnitude}."
                )
            )
            self.message_counter += 1
            iso_ts = now_ts.isoformat()
            msg_id = (
                str(db_trusted_row["message_id"])
                if db_trusted_row is not None
                else f"MSG_TRUSTED_{now_ts.strftime('%Y%m%d_%H%M%S')}_{self.message_counter:05d}"
            )
            return [
                GeneratedEventPayload(
                    message_id=msg_id,
                    source="Official Feeds",
                    payload={
                        "message_id": msg_id,
                        "ts": iso_ts,
                        "timestamp": iso_ts,
                        "source_type": "trusted",
                        "source_name": "Official Feeds",
                        "author": str(db_trusted_row["source_id"]) if db_trusted_row is not None else "official_ops",
                        "source_id": str(db_trusted_row["source_id"]) if db_trusted_row is not None else "official_ops",
                        "category": ev.category,
                        "text": txt,
                    },
                    debug={
                        "is_llm_generated": 0,
                        "error_info": {"label": "true", "error_type": "none", "is_corrupt": False, "is_adversarial": False},
                        "truth_info": {
                            "storyline_event_id": ev.event_id,
                            "event_id": ev.event_id,
                            "is_real_event": True,
                            "venue_name": ev.venue_name,
                            "location": int(ev.location),
                            "time_start": s_ts.isoformat(),
                            "time_end": e_ts.isoformat(),
                            "magnitude": int(ev.magnitude),
                        },
                    },
                    seed=self.config.seed,
                    timestamp_obj=now_ts,
                )
            ]

    def generate_until(self, target_ts: Union[pd.Timestamp, datetime, str, float, int]) -> List[GeneratedEventPayload]:
        with self.lock:
            cutoff = (
                self._window_start + pd.Timedelta(seconds=float(target_ts))
                if isinstance(target_ts, (int, float))
                else (_parse_iso_ts(target_ts, preserve_tz=True) or self._window_end)
            )
            self.current_time = cutoff
            emitted: List[GeneratedEventPayload] = []
            while self._cursor < len(self._schedule):
                item = self._schedule[self._cursor]
                if (_parse_iso_ts(item.timestamp, ref_tz=cutoff.tzinfo) or cutoff) > cutoff:
                    break
                self._cursor += 1
                self.message_counter += 1
                emitted.append(item)
            if emitted:
                self.debug_db.log_batch(self.run_id, self.config.to_dict(), self.storyline_events, emitted, replace_storyline=False)
            return emitted

    def generate_item(self, config_state: Optional[Dict[str, Any]] = None) -> GeneratedEventPayload:
        """Return the next scheduled message from `messages_input.csv` as a GeneratedEventPayload."""
        with self.lock:
            sim_ts = _parse_iso_ts(config_state.get("current_time")) if config_state else None
            if not self._schedule:
                self.message_counter += 1
                fallback_ts = sim_ts or self._window_start
                mid = f"MSG_EMPTY_{self.message_counter:05d}"
                return GeneratedEventPayload(
                    message_id=mid,
                    source="Event Feeds",
                    payload={
                        "message_id": mid,
                        "ts": fallback_ts.isoformat(),
                        "timestamp": fallback_ts.isoformat(),
                        "source_type": "feed",
                        "source_name": "Event Feeds",
                        "author": "event_stream_ny",
                        "source_id": "event_stream_ny",
                        "category": "entertainment",
                        "text": "",
                    },
                    debug={},
                    seed=self.config.seed,
                    timestamp_obj=fallback_ts,
                )

            cycle = self._cursor // len(self._schedule)
            idx = self._cursor % len(self._schedule)
            base_item = self._schedule[idx]
            self._cursor += 1
            self.message_counter += 1

            if sim_ts is not None:
                item = self._align_item_to_sim_time(base_item, sim_ts, cycle=cycle)
            elif cycle > 0:
                item = self._align_item_to_sim_time(base_item, base_item.timestamp, cycle=cycle)
            else:
                item = base_item

            self.current_time = item.timestamp
            if self.config.debug:
                self.debug_db.log_batch(
                    self.run_id, self.config.to_dict(), self.storyline_events, [item], replace_storyline=False
                )
            return item

    def _generate_item_locked(self, config_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.generate_item(config_state).to_dict()

    def generate_realtime(
        self,
        config_state: Optional[Dict[str, Any]] = None,
        duration_minutes: float = 60.0,
        messages_per_minute: Optional[float] = None,
    ) -> Iterator[GeneratedEventPayload]:
        rate = _validate_positive_rate(
            messages_per_minute if messages_per_minute is not None else self.config.messages_per_minute,
            name="messages_per_minute",
        )
        interval_sec = 60.0 / rate
        total_steps = max(1, int(round(float(duration_minutes) * rate)))
        start_wall = time.monotonic()

        for step in range(total_steps):
            st = dict(config_state or {})
            item = self.generate_item(st)
            yield item
            target_elapsed = (step + 1) * interval_sec
            sleep_s = target_elapsed - (time.monotonic() - start_wall)
            if sleep_s > 0:
                time.sleep(sleep_s)

    def stream(self, realtime: bool = False) -> Iterator[GeneratedEventPayload]:
        for idx, item in enumerate(self._schedule):
            self._cursor = idx + 1
            self.message_counter += 1
            self.current_time = item.timestamp
            if realtime:
                time.sleep(60.0 / max(1e-6, self.config.messages_per_minute))
            yield item

    def evaluate_accuracy(
        self,
        ingested_records: Sequence[Dict[str, Any]],
        ground_truth_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Compare EventIngestor output records against `messages_ground_truth.csv`."""
        gt_df = (
            self._read_table(_resolve_existing_path(ground_truth_path))
            if ground_truth_path is not None
            else self.ground_truth_df
        )
        if gt_df.empty:
            return {"evaluated": 0, "error": "messages_ground_truth dataset is empty or not found"}

        gt_by_mid = {str(r["message_id"]).strip(): r for _, r in gt_df.iterrows() if "message_id" in r}
        kept_ids: Set[str] = set()
        loc_matches: List[bool] = []
        end_matches: List[bool] = []
        mag_matches: List[bool] = []

        for rec in ingested_records:
            mid = str(rec.get("message_id") or "").strip()
            if not mid or mid not in gt_by_mid:
                continue
            kept_ids.add(mid)
            gt = gt_by_mid[mid]
            payload = rec.get("payload") or {}

            if str(gt.get("label", "true")).lower() == "true":
                true_zone = gt.get("tlc_zone_id")
                pred_loc = payload.get("location")
                if true_zone is not None and not pd.isna(true_zone) and pred_loc is not None:
                    loc_matches.append(int(pred_loc) == int(true_zone))

                true_end = _parse_iso_ts(gt.get("true_end_time"))
                pred_end = _parse_iso_ts(payload.get("end_time"))
                if true_end is not None and pred_end is not None:
                    true_clock = true_end.hour * 60 + true_end.minute
                    pred_clock = pred_end.hour * 60 + pred_end.minute
                    diff_min = min(abs(pred_clock - true_clock), 1440 - abs(pred_clock - true_clock))
                    end_matches.append(diff_min <= 30)

                true_mag = gt.get("true_magnitude")
                pred_mag = payload.get("number_of_people")
                if true_mag is not None and not pd.isna(true_mag) and int(float(true_mag)) > 0 and pred_mag is not None:
                    tol = max(500.0, 0.25 * float(true_mag))
                    mag_matches.append(abs(float(pred_mag) - float(true_mag)) <= tol)

        emitted_mids = [item.message_id for item in self._schedule if item.message_id in gt_by_mid]
        tp_true_kept = sum(1 for m in emitted_mids if str(gt_by_mid[m].get("label", "true")).lower() == "true" and m in kept_ids)
        fp_misinfo_kept = sum(1 for m in emitted_mids if str(gt_by_mid[m].get("label", "true")).lower() != "true" and m in kept_ids)
        tn_misinfo_filtered = sum(1 for m in emitted_mids if str(gt_by_mid[m].get("label", "true")).lower() != "true" and m not in kept_ids)
        fn_true_dropped = sum(1 for m in emitted_mids if str(gt_by_mid[m].get("label", "true")).lower() == "true" and m not in kept_ids)

        return {
            "total_streamed_messages": len(emitted_mids),
            "ingested_kept": len(kept_ids),
            "true_messages_kept": tp_true_kept,
            "true_messages_dropped": fn_true_dropped,
            "misinfo_filtered_out": tn_misinfo_filtered,
            "misinfo_leaked": fp_misinfo_kept,
            "location_accuracy": round(sum(loc_matches) / len(loc_matches), 4) if loc_matches else None,
            "end_time_accuracy": round(sum(end_matches) / len(end_matches), 4) if end_matches else None,
            "magnitude_accuracy": round(sum(mag_matches) / len(mag_matches), 4) if mag_matches else None,
        }

    def get_storyline_summary(self) -> List[Dict[str, Any]]:
        return [ev.to_dict() for ev in self.storyline_events]

    summary = get_storyline_summary

    def reset(self) -> None:
        with self.lock:
            self._cursor = 0
            self.message_counter = 0
            self.current_time = None

    def close(self) -> None:
        self.truth_db.close()
        self.debug_db.close()