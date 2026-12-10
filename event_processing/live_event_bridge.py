"""Synchronizes EventStreamGenerator and EventIngestor with FleetPy's simulated clock and standalone modes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import pkgutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Set

import pandas as pd

INITIAL_CWD = Path.cwd().resolve()
EVENT_MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVENT_MODULE_DIR.parent
FLEETPY_DIR = REPO_ROOT
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
DATABASE_DIR = REPO_ROOT / "database"

for _p in (REPO_ROOT, EVENT_MODULE_DIR, FLEETPY_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from contracts import Zones  # noqa: E402
    from event_ingestor import EventIngestor, IngestorConfig  # noqa: E402
    from event_stream_generator import EventStreamGenerator, GeneratorConfig  # noqa: E402
    from gemini_llm_client import GeminiLLMBackend  # noqa: E402
except ImportError:
    from event_processing.contracts import Zones  # noqa: E402
    from event_processing.event_ingestor import EventIngestor, IngestorConfig  # noqa: E402
    from event_processing.event_stream_generator import EventStreamGenerator, GeneratorConfig  # noqa: E402
    from event_processing.gemini_llm_client import GeminiLLMBackend  # noqa: E402

try:
    from event_stream_generator import _validate_positive_rate  # type: ignore[attr-defined]  # noqa: E402
except ImportError:
    try:
        from event_processing.event_stream_generator import _validate_positive_rate  # type: ignore[attr-defined]  # noqa: E402
    except ImportError:
        def _validate_positive_rate(val: Any, name: str = "rate") -> float:
            fval = float(val)
            if fval <= 0:
                raise ValueError(f"{name} must be > 0, got {val}")
            return fval


_MANHATTAN_TLC_ZONES: List[tuple[int, str]] = [
    (4, "Alphabet City"),
    (12, "Battery Park"),
    (13, "Battery Park City"),
    (24, "Bloomingdale"),
    (41, "Central Harlem"),
    (42, "Central Harlem North"),
    (43, "Central Park"),
    (45, "Chinatown"),
    (48, "Clinton East"),
    (50, "Clinton West"),
    (68, "East Chelsea"),
    (74, "East Harlem North"),
    (75, "East Harlem South"),
    (79, "East Village"),
    (87, "Financial District North"),
    (88, "Financial District South"),
    (90, "Flatiron"),
    (100, "Garment District"),
    (103, "Governor's Island/Ellis Island/Liberty Island"),
    (104, "Governor's Island/Ellis Island/Liberty Island"),
    (105, "Governor's Island/Ellis Island/Liberty Island"),
    (107, "Gramercy"),
    (113, "Greenwich Village North"),
    (114, "Greenwich Village South"),
    (116, "Hamilton Heights"),
    (120, "Highbridge Park"),
    (125, "Hudson Sq"),
    (127, "Inwood"),
    (128, "Inwood Hill Park"),
    (137, "Kips Bay"),
    (140, "Lenox Hill East"),
    (141, "Lenox Hill West"),
    (142, "Lincoln Square East"),
    (143, "Lincoln Square West"),
    (144, "Little Italy/NoLiTa"),
    (148, "Lower East Side"),
    (151, "Manhattan Valley"),
    (152, "Manhattanville"),
    (153, "Marble Hill"),
    (158, "Meatpacking/West Village West"),
    (161, "Midtown Center"),
    (162, "Midtown East"),
    (163, "Midtown North"),
    (164, "Midtown South"),
    (166, "Morningside Heights"),
    (170, "Murray Hill"),
    (186, "Penn Station/Madison Sq West"),
    (194, "Randalls Island"),
    (202, "Roosevelt Island"),
    (209, "Seaport"),
    (211, "SoHo"),
    (224, "Stuy Town/Peter Cooper Village"),
    (229, "Sutton Place/Turtle Bay North"),
    (230, "Times Sq/Theatre District"),
    (231, "TriBeCa/Civic Center"),
    (232, "Two Bridges/Seward Park"),
    (233, "UN/Turtle Bay South"),
    (234, "Union Sq"),
    (236, "Upper East Side North"),
    (237, "Upper East Side South"),
    (238, "Upper West Side North"),
    (239, "Upper West Side South"),
    (243, "Washington Heights North"),
    (244, "Washington Heights South"),
    (246, "West Chelsea/Hudson Yards"),
    (249, "West Village"),
    (261, "World Trade Center"),
    (262, "Yorkville East"),
    (263, "Yorkville West"),
]


def resolve_fleetpy_root(start: Path = REPO_ROOT) -> Path:
    """Locate the repository root containing `src/simulation`."""
    for base in (start, *start.parents, REPO_ROOT, INITIAL_CWD):
        if (base / "src" / "simulation").is_dir():
            return base.resolve()
        if (base / "FleetPy" / "src" / "simulation").is_dir():
            return (base / "FleetPy").resolve()
    return REPO_ROOT


def resolve_candidate_data_roots(start: Path = REPO_ROOT) -> List[Path]:
    """Find FleetPy `data/` directories in this repo or sibling checkouts."""
    roots: List[Path] = []

    def _add(p: Optional[Path]) -> None:
        if p is None:
            return
        try:
            rp = p.resolve()
        except OSError:
            return
        if rp.is_dir() and rp not in roots:
            roots.append(rp)

    env_data = os.environ.get("FLEETPY_DATA_DIR")
    if env_data:
        _add(Path(env_data))

    _add(REPO_ROOT / "data")
    _add(FLEETPY_DIR / "data")
    _add(INITIAL_CWD / "data")
    _add(INITIAL_CWD / "FleetPy" / "data")
    _add(INITIAL_CWD / "FleetEval" / "FleetPy" / "data")

    for base in (start, *start.parents):
        _add(base / "data")
        _add(base / "FleetPy" / "data")
        _add(base / "FleetEval" / "FleetPy" / "data")

    prioritized: List[Path] = []
    others: List[Path] = []
    for r in roots:
        if (r / "zones" / "Manhattan_Taxi_Zones_repositioning").is_dir() or (
            r / "Manhattan_Taxi_Zones_repositioning"
        ).is_dir():
            prioritized.append(r)
        else:
            others.append(r)

    return [*prioritized, *others]


def resolve_processed_data_dir(start: Path = REPO_ROOT) -> Path:
    """Locate `<repo_root>/data/processed` or equivalent processed artifact directory."""
    candidates = [
        REPO_ROOT / "data" / "processed",
        EVENT_MODULE_DIR / "data" / "processed",
        EVENT_MODULE_DIR,
        DATABASE_DIR,
        INITIAL_CWD / "data" / "processed",
        *(r / "processed" for r in resolve_candidate_data_roots(start)),
    ]
    for candidate in candidates:
        if candidate.is_dir() and ((candidate / "zones.csv").is_file() or (candidate / "fare.npy").is_file()):
            return candidate.resolve()
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    return REPO_ROOT / "data" / "processed"


def resolve_zones_csv(processed_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate `zones.csv` if present on disk; returns None if `contracts.Zones()` uses built-in zones."""
    base = processed_dir or resolve_processed_data_dir()
    data_roots = resolve_candidate_data_roots()
    candidates: List[Path] = [
        base / "zones.csv",
        REPO_ROOT / "data" / "processed" / "zones.csv",
        EVENT_MODULE_DIR / "data" / "processed" / "zones.csv",
        EVENT_MODULE_DIR / "zones.csv",
        DATABASE_DIR / "zones.csv",
        *(r / "processed" / "zones.csv" for r in data_roots),
        *(r / "zones" / "Manhattan_Taxi_Zones_repositioning" / "zones.csv" for r in data_roots),
    ]
    for r in data_roots:
        z_dir = r / "zones"
        if z_dir.is_dir():
            candidates.extend(sorted(z_dir.rglob("zones.csv")))

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _create_fallback_zones_csv(data_roots: List[Path]) -> Path:
    """Create a temporary Manhattan TLC `zones.csv` if `Zones()` requires a CSV path and none exists."""
    rows_by_tlc: Dict[int, tuple[int, str, str]] = {
        tlc_id: (idx, name, "Manhattan")
        for idx, (tlc_id, name) in enumerate(_MANHATTAN_TLC_ZONES)
    }

    for r in data_roots:
        for z_dir in (
            r / "zones" / "Manhattan_Taxi_Zones_repositioning",
            r / "Manhattan_Taxi_Zones_repositioning",
        ):
            if not z_dir.is_dir():
                continue
            for csv_path in sorted(z_dir.rglob("*.csv")):
                try:
                    with csv_path.open(newline="", encoding="utf-8") as fh:
                        reader = csv.DictReader(fh)
                        cols = {c.lower(): c for c in (reader.fieldnames or [])}
                        fp_col = (
                            cols.get("zone_id")
                            or cols.get("id")
                            or cols.get("fleetpy_zone_id")
                            or cols.get("fp_zone_id")
                        )
                        tlc_col = (
                            cols.get("locationid")
                            or cols.get("location_id")
                            or cols.get("tlc_id")
                            or cols.get("tlc_zone_id")
                            or cols.get("origin_zone_id")
                        )
                        name_col = cols.get("zone_name") or cols.get("zone") or cols.get("name")
                        if fp_col and tlc_col:
                            for row in reader:
                                try:
                                    tlc_id = int(row[tlc_col])
                                    fp_id = int(row[fp_col])
                                    default_name = rows_by_tlc.get(tlc_id, (fp_id, f"Zone {tlc_id}", "Manhattan"))[1]
                                    z_name = str(row.get(name_col) or default_name) if name_col else default_name
                                    rows_by_tlc[tlc_id] = (fp_id, z_name, "Manhattan")
                                except (TypeError, ValueError):
                                    continue
                except OSError:
                    continue

    fd, tmp_name = tempfile.mkstemp(prefix="fleeteval_zones_", suffix=".csv")
    os.close(fd)
    tmp_path = Path(tmp_name)
    with tmp_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["zone_id", "LocationID", "Zone", "zone_name", "Borough", "borough"])
        for tlc_id in sorted(rows_by_tlc):
            fp_id, z_name, borough = rows_by_tlc[tlc_id]
            writer.writerow([fp_id, tlc_id, z_name, z_name, borough, borough])
    return tmp_path


def _init_zones(
    zones_path: Optional[Path],
    resolved_zones: Optional[Path],
    data_roots: List[Path],
) -> tuple[Any, Optional[Path]]:
    """Instantiate `contracts.Zones` using an explicit path, discovered CSV, built-in defaults, or fallback CSV."""
    if zones_path is not None:
        explicit = Path(zones_path).resolve()
        if not explicit.is_file():
            raise FileNotFoundError(f"Zones file not found: {explicit}")
        return Zones(explicit), None

    zones_params = [p for p in inspect.signature(Zones.__init__).parameters.values() if p.name != "self"]

    if resolved_zones is not None:
        if zones_params:
            try:
                return Zones(resolved_zones), None
            except TypeError:
                pass
        return Zones(), None

    try:
        return Zones(), None
    except (TypeError, FileNotFoundError, OSError, ValueError):
        fallback_csv = _create_fallback_zones_csv(data_roots)
        try:
            return Zones(fallback_csv), fallback_csv
        except Exception:
            fallback_csv.unlink(missing_ok=True)
            raise


def resolve_config_path(filename: str) -> Path:
    """Look in `event_processing/` first, then repository root and `experiments/`."""
    for base in (EVENT_MODULE_DIR, REPO_ROOT, EXPERIMENTS_DIR):
        candidate = base / filename
        if candidate.exists():
            return candidate
    return EVENT_MODULE_DIR / filename


def _filter_init_kwargs(cls: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter keyword arguments to match `cls.__init__` unless it accepts `**kwargs`."""
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _optional_data_kwargs(cls: Any, processed_dir: Path) -> Dict[str, Any]:
    """Pass processed_dir or files inside data/processed if the class `__init__` accepts them."""
    kwargs: Dict[str, Any] = {}
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return kwargs

    if "data_dir" in params:
        kwargs["data_dir"] = processed_dir
    if "processed_dir" in params:
        kwargs["processed_dir"] = processed_dir
    for param_name, filename in (
        ("venues_path", "venues.csv"),
        ("venue_path", "venues.csv"),
        ("poi_path", "poi.csv"),
        ("events_path", "events.csv"),
    ):
        file_candidate = processed_dir / filename
        if param_name in params and file_candidate.is_file():
            kwargs[param_name] = file_candidate
    return kwargs


def _load_tlc_to_fleetpy_map(zone_dirs: List[Path], zones_obj: Optional[Zones] = None) -> Dict[int, int]:
    """Map TLC LocationIDs (1-263) to FleetPy's internal zone IDs (0-62)."""
    mapping: Dict[int, int] = {}
    for zone_dir in zone_dirs:
        if not zone_dir.exists():
            continue
        for csv_path in sorted(zone_dir.rglob("*.csv")):
            with csv_path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                cols = {c.lower(): c for c in (reader.fieldnames or [])}
                fp_col = (
                    cols.get("zone_id")
                    or cols.get("id")
                    or cols.get("fleetpy_zone_id")
                    or cols.get("fp_zone_id")
                )
                tlc_col = (
                    cols.get("locationid")
                    or cols.get("location_id")
                    or cols.get("tlc_id")
                    or cols.get("tlc_zone_id")
                    or cols.get("origin_zone_id")
                )
                if fp_col and tlc_col:
                    for row in reader:
                        try:
                            mapping[int(row[tlc_col])] = int(row[fp_col])
                        except (TypeError, ValueError):
                            continue
            if mapping:
                return mapping

    if zones_obj is not None:
        existing_map = getattr(zones_obj, "tlc_to_fp", None)
        if isinstance(existing_map, dict) and existing_map:
            return {int(k): int(v) for k, v in existing_map.items()}
        if hasattr(zones_obj, "df"):
            df = zones_obj.df
            if "zone_id" in df.columns:
                sorted_ids = sorted(int(z) for z in df["zone_id"].dropna().unique())
                if sorted_ids and max(sorted_ids) > 62:
                    mapping = {tlc_id: idx for idx, tlc_id in enumerate(sorted_ids) if idx <= 62}
                    return mapping
        for attr in ("zone_ids", "ids", "zones"):
            raw_ids = getattr(zones_obj, attr, None)
            if isinstance(raw_ids, (list, tuple, set, dict)):
                try:
                    sorted_ids = sorted(int(z) for z in raw_ids)
                    if sorted_ids and max(sorted_ids) > 62:
                        mapping = {tlc_id: idx for idx, tlc_id in enumerate(sorted_ids) if idx <= 62}
                        return mapping
                except (TypeError, ValueError):
                    pass

    return {tlc_id: idx for idx, (tlc_id, _) in enumerate(_MANHATTAN_TLC_ZONES) if idx <= 62}


def _extract_msg_timestamp(msg: Dict[str, Any], fallback_ts: pd.Timestamp) -> pd.Timestamp:
    """Extract timestamp from top-level fields or nested GeneratedEventPayload['payload']['ts']."""
    sources = [msg]
    if isinstance(msg.get("payload"), dict):
        sources.append(msg["payload"])
    for container in sources:
        for key in ("ts", "timestamp", "time", "created_at"):
            val = container.get(key)
            if val is not None:
                try:
                    ts = pd.Timestamp(val)
                    if not pd.isna(ts):
                        return ts.tz_convert(None) if ts.tzinfo is not None else ts
                except Exception:
                    continue
    return fallback_ts


def _load_input_messages(input_path: Path, fallback_ts: pd.Timestamp) -> List[tuple[pd.Timestamp, Dict[str, Any]]]:
    """Load raw report records from either `.jsonl` or `.csv` (e.g. `database/messages_input.csv`)."""
    loaded: List[tuple[pd.Timestamp, Dict[str, Any]]] = []
    if input_path.suffix.lower() == ".csv":
        with input_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=1):
                msg_id = str(row.get("message_id") or row.get("id") or f"CSV_{idx:05d}")
                raw_ts = row.get("timestamp") or row.get("ts") or row.get("time")
                ts = _extract_msg_timestamp({"ts": raw_ts}, fallback_ts)
                src_type = str(row.get("source_type") or "Social Media")
                src_id = str(row.get("source_id") or "csv_feed")
                text = str(row.get("message") or row.get("text") or "")
                record: Dict[str, Any] = {
                    "id": msg_id,
                    "ts": ts.isoformat(),
                    "source_type": src_type,
                    "source_id": src_id,
                    "text": text,
                    "payload": {
                        "id": msg_id,
                        "ts": ts.isoformat(),
                        "source_type": src_type,
                        "source_id": src_id,
                        "text": text,
                    },
                }
                loaded.append((ts, record))
    else:
        with input_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                ts = _extract_msg_timestamp(msg, fallback_ts)
                loaded.append((ts, msg))

    loaded.sort(key=lambda pair: pair[0])
    return loaded


def _fallback_report_text(spec: Dict[str, Any]) -> str:
    """Deterministic fallback text if a batched LLM response omits an item or errors out."""
    source_type = str(spec.get("source_type") or "twitter")
    event_desc = str(spec.get("event_desc") or "Event").strip()
    fields = spec.get("fields") or {}
    parts: List[str] = []
    if "type" in fields:
        parts.append(str(fields["type"]))
    elif event_desc:
        parts.append(event_desc)
    if "venue" in fields:
        parts.append(f"at {fields['venue']}")
    if "time" in fields:
        parts.append(f"until {fields['time']}")
    if "mag" in fields:
        parts.append(f"(est. {fields['mag']} people)")
    core = " ".join(parts).strip() or event_desc
    if source_type == "feed":
        return f"[OPS FEED] {core}"
    if source_type == "trusted":
        return f"Official Transit Advisory: {core}."
    if source_type == "news":
        return f"Local Update: {core}."
    return f"Heads up: {core}!"


def _replace_deferred_token(item: Dict[str, Any], token: str, text: str) -> None:
    """Replace a deferred placeholder token inside a generated payload dictionary."""
    if isinstance(item.get("payload"), dict) and isinstance(item["payload"].get("text"), str):
        if token in item["payload"]["text"]:
            item["payload"]["text"] = item["payload"]["text"].replace(token, text)
    if isinstance(item.get("text"), str) and token in item["text"]:
        item["text"] = item["text"].replace(token, text)


class _DeferredReportCollector:
    """Temporarily captures EventStreamGenerator.write_report calls across a time window."""

    def __init__(self) -> None:
        self.specs: List[Dict[str, Any]] = []
        self.tokens: Dict[str, str] = {}

    def capture_write_report(
        self,
        event_desc: str,
        source_type: str,
        mention: Set[str],
        fields: Dict[str, Any],
        error: str = "",
    ) -> str:
        spec_id = str(len(self.specs))
        token = f"__DEFERRED_LLM_{spec_id}__"
        self.specs.append(
            {
                "id": spec_id,
                "event_desc": event_desc,
                "source_type": source_type,
                "mention": set(mention) if mention else set(),
                "fields": dict(fields) if fields else {},
                "error": error or "",
            }
        )
        self.tokens[spec_id] = token
        return token


class LiveEventSimulationBridge:
    """Drives EventStreamGenerator and EventIngestor on simulated time (with FleetPy or standalone)."""

    def __init__(
        self,
        fleetpy_root: Optional[Path] = None,
        gen_config_path: Optional[Path] = None,
        ingestor_config_path: Optional[Path] = None,
        llm_model: Optional[str] = None,
        llm_usage_override: Optional[float] = None,
        llm_provider: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        sim_date: str = "2018-11-12",
        seed: int = 0,
        truth_db_path: str = ":memory:",
        ingestor_db_path: Optional[str] = None,
        debug_db_path: Optional[str] = None,
        debug: Optional[bool] = None,
        target_concurrent_events: Optional[int] = None,
        messages_per_minute: Optional[float] = None,
        log_interval: float = 30.0,
        skip_warmup: bool = False,
        input_file: Optional[Path] = None,
        output_file: Optional[Path] = None,
        zones_path: Optional[Path] = None,
        processed_data_dir: Optional[Path] = None,
    ):
        self.fleetpy_root = Path(fleetpy_root).resolve() if fleetpy_root is not None else resolve_fleetpy_root()
        self.sim_base_ts = pd.Timestamp(sim_date)
        self.event_policy: str = "confidence"
        self.event_optimizer: str = "single"
        self.log_interval: float = float(log_interval)
        self._start_wall: float = time.monotonic()
        self._last_log_wall: float = self._start_wall

        self.total_generated: int = 0
        self.total_ingested: int = 0
        self.generator_llm_used: int = 0
        self.ingestor_llm_used: int = 0

        self.processed_data_dir = (
            Path(processed_data_dir).resolve()
            if processed_data_dir is not None
            else (Path(zones_path).resolve().parent if zones_path is not None else resolve_processed_data_dir())
        )
        data_roots = resolve_candidate_data_roots()
        resolved_zones = resolve_zones_csv(self.processed_data_dir) if zones_path is None else None
        self.zones, self._temp_zones_csv_path = _init_zones(zones_path, resolved_zones, data_roots)

        self.tlc_to_fp = _load_tlc_to_fleetpy_map(
            [
                *(r / "zones" / "Manhattan_Taxi_Zones_repositioning" for r in data_roots),
                *(r / "Manhattan_Taxi_Zones_repositioning" for r in data_roots),
            ],
            zones_obj=self.zones,
        )

        gen_cfg_path = gen_config_path or resolve_config_path("config.txt")
        ing_cfg_path = ingestor_config_path or resolve_config_path("file_event_ingestor_config.json")

        self.input_file = Path(input_file) if input_file else None
        self.output_file = Path(output_file) if output_file else None
        self._out_fh = None
        if self.output_file is not None:
            self.output_file.parent.mkdir(parents=True, exist_ok=True)
            self._out_fh = self.output_file.open("w", encoding="utf-8")

        self._preloaded_messages: List[tuple[pd.Timestamp, Dict[str, Any]]] = []
        self._preload_idx: int = 0
        if self.input_file is not None and self.input_file.exists():
            self._preloaded_messages = _load_input_messages(self.input_file, self.sim_base_ts)

        self.llm_backend: Optional[Any] = None
        if llm_provider == "gemini":
            self.llm_backend = GeminiLLMBackend(
                api_key=gemini_api_key,
                model=llm_model,
            )
            os.environ["GEMINI_API_KEY"] = self.llm_backend.api_key
            if not skip_warmup:
                self.llm_backend.warmup()

        gen_cfg = GeneratorConfig.from_file(gen_cfg_path) if gen_cfg_path.exists() else GeneratorConfig()
        gen_cfg.realtime = False
        raw_gen = json.loads(gen_cfg_path.read_text(encoding="utf-8")) if gen_cfg_path.exists() else {}
        rate = (
            messages_per_minute
            if messages_per_minute is not None
            else raw_gen.get("messages_per_minute", raw_gen.get("output_rate", gen_cfg.messages_per_minute))
        )
        self.messages_per_minute = _validate_positive_rate(rate, "messages_per_minute")
        if hasattr(gen_cfg, "messages_per_minute"):
            gen_cfg.messages_per_minute = self.messages_per_minute

        if target_concurrent_events is not None and hasattr(gen_cfg, "target_concurrent_events"):
            gen_cfg.target_concurrent_events = max(1, int(target_concurrent_events))

        if self.llm_backend is not None and hasattr(gen_cfg, "text_backend"):
            gen_cfg.text_backend = "gemini"

        ing_cfg = IngestorConfig.from_file(ing_cfg_path) if ing_cfg_path.exists() else IngestorConfig()

        # Respect explicit 0.0 in config.txt while defaulting to 0.5 when unspecified
        if self.llm_backend is None:
            effective_gen_scale = 0.0
            ing_cfg.LLM_usage = 0.0
            if hasattr(ing_cfg, "use_llm"):
                ing_cfg.use_llm = 0.0
        else:
            if llm_usage_override is not None:
                effective_gen_scale = float(llm_usage_override)
                ing_cfg.LLM_usage = float(llm_usage_override)
            else:
                effective_gen_scale = (
                    float(raw_gen["llm_usage_scale"]) if "llm_usage_scale" in raw_gen else 0.5
                )
                if float(getattr(ing_cfg, "LLM_usage", 0.0)) <= 0.0:
                    ing_cfg.LLM_usage = 0.5
            if hasattr(ing_cfg, "use_llm"):
                ing_cfg.use_llm = float(ing_cfg.LLM_usage)
            if hasattr(ing_cfg, "llm_usage_scale") and float(getattr(ing_cfg, "llm_usage_scale", 0.0)) <= 0.0:
                ing_cfg.llm_usage_scale = effective_gen_scale

        resolved_debug = (
            bool(debug)
            if debug is not None
            else bool(raw_gen.get("debug", False) or getattr(ing_cfg, "debug", False))
        )
        ing_cfg.debug = resolved_debug

        if ingestor_db_path:
            ing_cfg.db_path = str(ingestor_db_path)
            if hasattr(ing_cfg, "message_db_path"):
                ing_cfg.message_db_path = str(ingestor_db_path)
        if debug_db_path and hasattr(ing_cfg, "debug_db_path"):
            ing_cfg.debug_db_path = str(debug_db_path)

        self._temp_truth_db_path: Optional[Path] = None
        resolved_truth_db = str(truth_db_path or getattr(ing_cfg, "truth_db_path", "") or ":memory:")
        if resolved_debug and resolved_truth_db == ":memory:":
            fd, tmp_name = tempfile.mkstemp(prefix="fleeteval_truth_", suffix=".db")
            os.close(fd)
            self._temp_truth_db_path = Path(tmp_name)
            resolved_truth_db = str(self._temp_truth_db_path)
        if resolved_truth_db != ":memory:" and hasattr(ing_cfg, "truth_db_path"):
            ing_cfg.truth_db_path = resolved_truth_db

        self.gen_state: Dict[str, Any] = {
            "source_types": raw_gen.get("source_types", ["News", "Social Media", "Event Feeds", "Official Feeds"]),
            "debug": resolved_debug,
            "target_concurrent_events": getattr(gen_cfg, "target_concurrent_events", 500),
            "llm_usage_scale": effective_gen_scale,
            "error_distribution": raw_gen.get(
                "error_distribution",
                {
                    "random_errors": {"single_wrong": 15.0, "stale": 10.0},
                    "adversarial_errors": {"spam": 10.0},
                },
            ),
        }
        gen_init_params = [
            p for p in inspect.signature(EventStreamGenerator.__init__).parameters.values() if p.name != "self"
        ]
        gen_raw_kwargs: Dict[str, Any] = {
            "config": gen_cfg,
            "seed": seed,
            "backend": self.llm_backend,
            "llm": self.llm_backend,
            "db_path": resolved_truth_db,
            "config_path": gen_cfg_path if gen_cfg_path.exists() else None,
            **_optional_data_kwargs(EventStreamGenerator, self.processed_data_dir),
        }
        if gen_init_params and gen_init_params[0].name == "zones":
            self.generator = EventStreamGenerator(self.zones, **_filter_init_kwargs(EventStreamGenerator, gen_raw_kwargs))
        else:
            gen_raw_kwargs["zones"] = self.zones
            self.generator = EventStreamGenerator(**_filter_init_kwargs(EventStreamGenerator, gen_raw_kwargs))

        ing_kwargs = _filter_init_kwargs(
            EventIngestor,
            {
                "zones": self.zones,
                "config": ing_cfg,
                "llm": self.llm_backend,
                "backend": self.llm_backend,
                "use_llm": getattr(ing_cfg, "LLM_usage", getattr(ing_cfg, "llm_usage", 0.0)),
                "config_path": ing_cfg_path if ing_cfg_path.exists() else None,
                **_optional_data_kwargs(EventIngestor, self.processed_data_dir),
            },
        )
        self.ingestor = EventIngestor(**ing_kwargs)
        batch_min_val = getattr(self.ingestor.cfg, "batch_min", getattr(self.ingestor.cfg, "batch_minutes", 30))
        self.ingestor_wake_interval_min = max(1, int(batch_min_val))

        self._last_sim_minute: Optional[int] = None
        self._minutes_since_ingest: int = 0
        self._msg_carry: float = 0.0
        self._pending_messages: List[Dict[str, Any]] = []
        self._last_published_events: List[Dict[str, Any]] = []

    def _align_preloaded_to_sim_base(self) -> None:
        if not self._preloaded_messages:
            return
        first_day = self._preloaded_messages[0][0].floor("D")
        target_day = self.sim_base_ts.floor("D")
        day_shift = target_day - first_day
        if day_shift == pd.Timedelta(0):
            return
        shifted: List[tuple[pd.Timestamp, Dict[str, Any]]] = []
        for ts, msg in self._preloaded_messages:
            new_ts = ts + day_shift
            msg_copy = dict(msg)
            if "ts" in msg_copy:
                msg_copy["ts"] = new_ts.isoformat()
            if isinstance(msg_copy.get("payload"), dict):
                payload_copy = dict(msg_copy["payload"])
                if "ts" in payload_copy:
                    payload_copy["ts"] = new_ts.isoformat()
                msg_copy["payload"] = payload_copy
            shifted.append((new_ts, msg_copy))
        self._preloaded_messages = shifted

    def _write_jsonl(self, record: Dict[str, Any]) -> None:
        if self._out_fh is not None:
            self._out_fh.write(json.dumps(record, default=str) + "\n")
            self._out_fh.flush()

    def _record_generated_items(self, items: List[Dict[str, Any]]) -> None:
        self.total_generated += len(items)
        for item in items:
            if (item.get("debug") or {}).get("is_llm_generated") == 1:
                self.generator_llm_used += 1

    def get_llm_usage_counts(self) -> Dict[str, Any]:
        parsed_llm = int(
            getattr(self.ingestor.extract, "n_llm", 0) or getattr(self.ingestor.extract, "n_live", 0)
        )
        effective_ing_llm = max(self.ingestor_llm_used, parsed_llm)
        return {
            "provider": getattr(self.llm_backend, "provider", "gemini") if self.llm_backend is not None else None,
            "model": self.llm_backend.model if self.llm_backend is not None else None,
            "generator_llm_used": self.generator_llm_used,
            "ingestor_llm_used": effective_ing_llm,
            "total_llm_items": self.generator_llm_used + effective_ing_llm,
            "llm_api_calls": self.llm_backend.call_count if self.llm_backend is not None else 0,
            "llm_api_success": self.llm_backend.success_count if self.llm_backend is not None else 0,
            "llm_api_errors": self.llm_backend.error_count if self.llm_backend is not None else 0,
        }

    def _maybe_log_live_progress(self, sim_ts: pd.Timestamp) -> None:
        if self.log_interval <= 0:
            return
        now_wall = time.monotonic()
        if (now_wall - self._last_log_wall) < self.log_interval:
            return
        llm_counts = self.get_llm_usage_counts()
        print(
            f"[live-stream {sim_ts.strftime('%H:%M')}] "
            f"generated={self.total_generated} | ingested={self.total_ingested} | "
            f"buffered={len(self._pending_messages)} | "
            f"active_events={len(self._last_published_events)} | "
            f"llm_used={llm_counts['total_llm_items']} "
            f"(gen={llm_counts['generator_llm_used']}, ing={llm_counts['ingestor_llm_used']}, "
            f"api_ok={llm_counts['llm_api_success']}/{llm_counts['llm_api_calls']})",
            flush=True,
        )
        self._last_log_wall = now_wall

    def generate_for_minute(self, sim_ts: pd.Timestamp) -> List[Dict[str, Any]]:
        """Generate one simulated minute of raw messages (or pull from --input-file if loaded)."""
        emitted: List[Dict[str, Any]] = []
        if self._preloaded_messages:
            while (
                self._preload_idx < len(self._preloaded_messages)
                and self._preloaded_messages[self._preload_idx][0] <= sim_ts
            ):
                emitted.append(self._preloaded_messages[self._preload_idx][1])
                self._preload_idx += 1
            return emitted

        self._msg_carry += self.messages_per_minute
        n_to_emit = int(self._msg_carry)
        self._msg_carry -= n_to_emit
        if n_to_emit <= 0:
            return emitted

        gen_locked = getattr(self.generator, "_generate_item_locked", None)
        llm_active = self.llm_backend is not None and float(self.gen_state.get("llm_usage_scale", 0.0)) > 0.0
        max_workers = min(n_to_emit, max(1, int(getattr(self.generator.cfg, "llm_concurrency", 8))))

        if llm_active and callable(gen_locked) and max_workers > 1:
            states = []
            for _ in range(n_to_emit):
                st = dict(self.gen_state)
                st["current_time"] = sim_ts
                states.append(st)
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="bridge-gen") as pool:
                emitted.extend(pool.map(gen_locked, states))
        else:
            for _ in range(n_to_emit):
                step_state = dict(self.gen_state)
                step_state["current_time"] = sim_ts
                emitted.append(self.generator.generate_item(step_state).to_dict())

        self._record_generated_items(emitted)
        return emitted

    def generate_window_batched(self, start_ts: pd.Timestamp, minutes: int) -> List[Dict[str, Any]]:
        """Plan `minutes` of simulated reports locally and render all LLM reports in ONE API call."""
        if minutes <= 0:
            return []
        if self._preloaded_messages:
            emitted: List[Dict[str, Any]] = []
            for m in range(minutes):
                emitted.extend(self.generate_for_minute(start_ts + pd.Timedelta(minutes=m)))
            return emitted

        llm_scale = float(self.gen_state.get("llm_usage_scale", 0.0))
        batch_fn = getattr(self.llm_backend, "write_reports_batch", None) if self.llm_backend is not None else None
        can_batch = self.llm_backend is not None and llm_scale > 0.0 and callable(batch_fn)

        if not can_batch:
            emitted = []
            for m in range(minutes):
                emitted.extend(self.generate_for_minute(start_ts + pd.Timedelta(minutes=m)))
            return emitted

        collector = _DeferredReportCollector()
        orig_write_report = getattr(self.llm_backend, "write_report", None)
        planned_items: List[Dict[str, Any]] = []
        spec_to_item_idx: Dict[str, int] = {}

        # 1. Plan every minute sequentially so EventTruthDatabase, RNG, and error rates stay exact
        try:
            if orig_write_report is not None:
                setattr(self.llm_backend, "write_report", collector.capture_write_report)

            for m in range(minutes):
                sim_ts = start_ts + pd.Timedelta(minutes=m)
                self._msg_carry += self.messages_per_minute
                n_to_emit = int(self._msg_carry)
                self._msg_carry -= n_to_emit

                for _ in range(n_to_emit):
                    prev_spec_count = len(collector.specs)
                    step_state = dict(self.gen_state)
                    step_state["current_time"] = sim_ts
                    item = self.generator.generate_item(step_state).to_dict()
                    item_idx = len(planned_items)
                    planned_items.append(item)

                    if len(collector.specs) > prev_spec_count:
                        for s_idx in range(prev_spec_count, len(collector.specs)):
                            spec_to_item_idx[str(s_idx)] = item_idx
        finally:
            if orig_write_report is not None:
                setattr(self.llm_backend, "write_report", orig_write_report)

        # 2. Render all captured specs across the entire window in a single API request
        if collector.specs:
            rendered_map: Dict[str, str] = {}
            try:
                rendered_map = batch_fn(collector.specs)
            except Exception as exc:
                print(
                    f"[LLM WARNING] Batched window generator failed ({len(collector.specs)} items); "
                    f"using deterministic fallbacks: {exc}",
                    flush=True,
                )

            for spec in collector.specs:
                sid = spec["id"]
                token = collector.tokens[sid]
                item_idx = spec_to_item_idx[sid]
                item = planned_items[item_idx]
                rendered = rendered_map.get(sid)

                if rendered:
                    if spec.get("source_type") == "twitter" and len(rendered) > 280:
                        rendered = rendered[:277].rstrip() + "..."
                    _replace_deferred_token(item, token, rendered)
                else:
                    fallback = _fallback_report_text(spec)
                    _replace_deferred_token(item, token, fallback)
                    if isinstance(item.get("debug"), dict):
                        item["debug"]["is_llm_generated"] = 0

        self._record_generated_items(planned_items)
        return planned_items

    def advance_to(self, sim_time_sec: float) -> List[Dict[str, Any]]:
        """Buffer events across each 30-minute window and wake ingestor once every 30 minutes to ingest all."""
        if self._last_sim_minute is None and self._preloaded_messages:
            self._align_preloaded_to_sim_base()

        current_minute = int(sim_time_sec // 60)
        if self._last_sim_minute is None:
            self._last_sim_minute = current_minute - 1

        while self._last_sim_minute < current_minute:
            avail_mins = current_minute - self._last_sim_minute
            mins_until_flush = max(1, self.ingestor_wake_interval_min - self._minutes_since_ingest)
            chunk_mins = min(avail_mins, mins_until_flush)

            chunk_start_min = self._last_sim_minute + 1
            chunk_start_ts = self.sim_base_ts + pd.Timedelta(minutes=chunk_start_min)

            if chunk_mins > 1 and not self._preloaded_messages:
                new_msgs = self.generate_window_batched(chunk_start_ts, chunk_mins)
            else:
                new_msgs = self.generate_for_minute(chunk_start_ts)
                chunk_mins = 1

            self._pending_messages.extend(new_msgs)
            self._last_sim_minute += chunk_mins
            self._minutes_since_ingest += chunk_mins

            end_ts = self.sim_base_ts + pd.Timedelta(minutes=self._last_sim_minute)
            if self._minutes_since_ingest >= self.ingestor_wake_interval_min:
                self._flush_ingestor(end_ts)

            self._maybe_log_live_progress(end_ts)

        return self._last_published_events

    def _flush_ingestor(self, sim_ts: pd.Timestamp) -> None:
        """Wake ingestor once per batch interval (30 min), pack all pending messages, and ingest in one batch."""
        batch_len = len(self._pending_messages)
        if batch_len > 0:
            # Ensure the ingestor packs the entire 30-minute batch into as few LLM API calls as possible
            cur_pack = int(getattr(self.ingestor.cfg, "llm_pack_size", 0) or 0)
            if batch_len > cur_pack:
                self.ingestor.cfg.llm_pack_size = batch_len
                extract_obj = getattr(self.ingestor, "extract", None)
                if extract_obj is not None and hasattr(extract_obj, "pack_size"):
                    extract_obj.pack_size = batch_len

            try:
                records = self.ingestor.ingest_messages(self._pending_messages)
                self.total_ingested += len(records)
                for rec in records:
                    llm_flag = str((rec.get("payload") or {}).get("llm_generated", "no")).lower()
                    if llm_flag in ("yes", "parsed_only", "1", "true"):
                        self.ingestor_llm_used += 1
            finally:
                self._pending_messages.clear()

        if hasattr(self.ingestor, "publish"):
            self._last_published_events = self.ingestor.publish(sim_ts)
        else:
            self._last_published_events = self.ingestor.store.snapshot()
        self._minutes_since_ingest = 0

        if self._out_fh is not None:
            self._write_jsonl(
                {
                    "sim_timestamp": sim_ts.isoformat(),
                    "active_events": self._last_published_events,
                }
            )

    def run_generator_only(self, total_minutes: int = 1440, realtime: bool = False) -> int:
        """Standalone generator loop without FleetPy; batches windows into single API calls."""
        count = 0
        if realtime and hasattr(self.generator, "generate_realtime"):
            rt_state = dict(self.gen_state)
            rt_state["realtime"] = True
            for msg in self.generator.generate_realtime(
                rt_state,
                duration_minutes=float(total_minutes),
                messages_per_minute=self.messages_per_minute,
            ):
                self._record_generated_items([msg])
                self._write_jsonl(msg)
                count += 1
                self._maybe_log_live_progress(_extract_msg_timestamp(msg, pd.Timestamp.now()))
            return count

        step_mins = max(1, self.ingestor_wake_interval_min)
        minute = 0
        while minute < total_minutes:
            chunk = min(step_mins, total_minutes - minute)
            start_ts = self.sim_base_ts + pd.Timedelta(minutes=minute)
            msgs = self.generate_window_batched(start_ts, chunk)
            for m in msgs:
                self._write_jsonl(m)
                count += 1
            end_ts = self.sim_base_ts + pd.Timedelta(minutes=minute + chunk - 1)
            self._maybe_log_live_progress(end_ts)
            minute += chunk
        return count

    def run_ingestor_only(self, total_minutes: int = 1440, realtime: bool = False) -> List[Dict[str, Any]]:
        """Standalone ingestor loop from --input-file or synthetic/realtime stream."""
        if self._preloaded_messages:
            start_ts = self._preloaded_messages[0][0].floor("min")
            end_ts = self._preloaded_messages[-1][0].ceil("min")
            span_minutes = max(1, int((end_ts - start_ts).total_seconds() // 60) + 1)
            for minute in range(span_minutes):
                sim_ts = start_ts + pd.Timedelta(minutes=minute)
                self._pending_messages.extend(self.generate_for_minute(sim_ts))
                self._minutes_since_ingest += 1
                if self._minutes_since_ingest >= self.ingestor_wake_interval_min:
                    self._flush_ingestor(sim_ts)
                self._maybe_log_live_progress(sim_ts)
            if self._pending_messages or self._minutes_since_ingest > 0:
                self._flush_ingestor(end_ts)
            return self._last_published_events

        if realtime and hasattr(self.generator, "generate_realtime"):
            rt_state = dict(self.gen_state)
            rt_state["realtime"] = True
            last_slot: Optional[pd.Timestamp] = None
            last_ts = pd.Timestamp.now().floor("min")
            bm = self.ingestor_wake_interval_min
            for msg in self.generator.generate_realtime(
                rt_state,
                duration_minutes=float(total_minutes),
                messages_per_minute=self.messages_per_minute,
            ):
                self._record_generated_items([msg])
                msg_ts = _extract_msg_timestamp(msg, pd.Timestamp.now().floor("s"))
                last_ts = msg_ts
                cur_slot = msg_ts.floor(f"{bm}min")
                if last_slot is None:
                    last_slot = cur_slot
                elif cur_slot > last_slot:
                    self._flush_ingestor(cur_slot)
                    last_slot = cur_slot
                self._pending_messages.append(msg)
                self._maybe_log_live_progress(msg_ts)
            if self._pending_messages:
                self._flush_ingestor(last_ts)
            return self._last_published_events

        self.advance_to(total_minutes * 60)
        if self._pending_messages or self._minutes_since_ingest > 0:
            end_ts = self.sim_base_ts + pd.Timedelta(minutes=max(0, total_minutes - 1))
            self._flush_ingestor(end_ts)
        return self._last_published_events

    def get_active_events_for_fleetpy(self, sim_time_sec: float) -> List[Dict[str, Any]]:
        """Return active ingested events mapped to FleetPy's internal zone IDs (0-62)."""
        self.advance_to(sim_time_sec)
        if self.event_policy == "none":
            return []
        mapped: List[Dict[str, Any]] = []
        for ev in self._last_published_events:
            raw_loc = ev.get("location")
            if raw_loc is None:
                continue
            fp_zone = self.tlc_to_fp.get(int(raw_loc), int(raw_loc))
            if not (0 <= fp_zone <= 62):
                continue
            item = dict(ev)
            item["tlc_location"] = int(raw_loc)
            item["location"] = fp_zone
            mapped.append(item)
        return mapped

    def close(self) -> None:
        global _ACTIVE_BRIDGE
        if _ACTIVE_BRIDGE is self:
            _ACTIVE_BRIDGE = None
        if self._out_fh is not None:
            self._out_fh.close()
            self._out_fh = None
        self.ingestor.close()
        if getattr(self.generator, "db", None) is not None:
            self.generator.db.close()
        if self._temp_truth_db_path is not None:
            for suffix in ("", "-wal", "-shm"):
                Path(f"{self._temp_truth_db_path}{suffix}").unlink(missing_ok=True)
            self._temp_truth_db_path = None
        if self._temp_zones_csv_path is not None:
            self._temp_zones_csv_path.unlink(missing_ok=True)
            self._temp_zones_csv_path = None


_ACTIVE_BRIDGE: Optional[LiveEventSimulationBridge] = None


def get_active_bridge() -> Optional[LiveEventSimulationBridge]:
    return _ACTIVE_BRIDGE


def _patch_fleetpy_directory_resolver(fp_root: Path) -> None:
    """Resolve FleetPy data/study paths against `<repo>/data` or sibling checkout data roots."""
    try:
        cfg_mod = importlib.import_module("src.misc.config")
    except ImportError:
        return

    orig_fn = getattr(cfg_mod, "get_directory_dict", None)
    if orig_fn is None or getattr(orig_fn, "_live_stream_patched", False):
        return

    data_roots = resolve_candidate_data_roots()
    fp_data_prefix = (fp_root / "data").resolve()

    def _patched_get_directory_dict(*args, **kwargs):
        dir_names = orig_fn(*args, **kwargs)
        if not isinstance(dir_names, dict):
            return dir_names

        for key, raw_val in list(dir_names.items()):
            if not isinstance(raw_val, (str, Path)):
                continue
            p = Path(raw_val)
            if p.exists():
                continue

            rel_sub: Optional[Path] = None
            try:
                rel_sub = p.resolve().relative_to(fp_data_prefix)
            except ValueError:
                parts = p.parts
                if "data" in parts:
                    idx = len(parts) - 1 - parts[::-1].index("data")
                    rel_sub = Path(*parts[idx + 1 :])

            if rel_sub is None:
                continue

            for d_root in data_roots:
                candidate = d_root / rel_sub
                if candidate.exists():
                    dir_names[key] = str(candidate)
                    break

        return dir_names

    _patched_get_directory_dict._live_stream_patched = True
    cfg_mod.get_directory_dict = _patched_get_directory_dict

    for mod in list(sys.modules.values()):
        if getattr(mod, "get_directory_dict", None) is orig_fn:
            setattr(mod, "get_directory_dict", _patched_get_directory_dict)


def _iter_package_classes(pkg_name: str, pkg_dir: Optional[Path] = None, errors: Optional[List[str]] = None):
    """Yield every class defined inside any submodule of `pkg_name`."""
    modules = []
    try:
        pkg = importlib.import_module(pkg_name)
        pkg_paths = getattr(pkg, "__path__", None)
        if pkg_paths:
            for _, mod_name, _ in pkgutil.walk_packages(pkg_paths, prefix=f"{pkg_name}."):
                try:
                    modules.append(importlib.import_module(mod_name))
                except Exception as exc:
                    if errors is not None:
                        errors.append(f"{mod_name}: {exc!r}")
    except Exception as exc:
        if errors is not None:
            errors.append(f"{pkg_name}: {exc!r}")

    if not modules and pkg_dir is not None and pkg_dir.is_dir():
        for py_file in sorted(pkg_dir.rglob("*.py")):
            if py_file.name.startswith("__"):
                continue
            rel_parts = py_file.relative_to(pkg_dir).with_suffix("").parts
            mod_name = ".".join((pkg_name, *rel_parts))
            try:
                if mod_name in sys.modules:
                    modules.append(sys.modules[mod_name])
                else:
                    spec = importlib.util.spec_from_file_location(mod_name, py_file)
                    if spec and spec.loader:
                        mod = importlib.util.module_from_spec(spec)
                        sys.modules[mod_name] = mod
                        spec.loader.exec_module(mod)
                        modules.append(mod)
            except Exception as exc:
                if errors is not None:
                    errors.append(f"{py_file.name}: {exc!r}")

    for mod in modules:
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if obj.__module__ == mod.__name__:
                yield obj


def _wrap_sim_tick_method(cls: type, method_name: str) -> str:
    """Wrap `fn(self)` or `fn(self, sim_time, ...)`; return 'wrapped', 'already_wrapped', or 'none'."""
    raw_fn = cls.__dict__.get(method_name)
    if raw_fn is None or not callable(raw_fn):
        return "none"
    if getattr(raw_fn, "_live_stream_wrapped", False):
        return "already_wrapped"

    params = list(inspect.signature(raw_fn).parameters.values())
    takes_sim_time_arg = len(params) >= 2 and params[1].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )

    if takes_sim_time_arg:
        def _wrapped_with_arg(self, sim_time, *args, _fn=raw_fn, **kwargs):
            if _ACTIVE_BRIDGE is not None and isinstance(sim_time, (int, float)):
                _ACTIVE_BRIDGE.advance_to(sim_time)
            return _fn(self, sim_time, *args, **kwargs)
        wrapper = _wrapped_with_arg
    else:
        def _wrapped_no_arg(self, *args, _fn=raw_fn, **kwargs):
            if _ACTIVE_BRIDGE is not None:
                cur_t = getattr(self, "sim_time", getattr(self, "start_time", 0))
                if isinstance(cur_t, (int, float)):
                    _ACTIVE_BRIDGE.advance_to(cur_t)
            return _fn(self, *args, **kwargs)
        wrapper = _wrapped_no_arg

    wrapper._live_stream_wrapped = True
    setattr(cls, method_name, wrapper)
    return "wrapped"


def install_fleetpy_hooks(bridge: LiveEventSimulationBridge) -> None:
    """Dynamically hook FleetPy's directory resolver, simulation step, fleet control, and repositioning."""
    global _ACTIVE_BRIDGE
    _ACTIVE_BRIDGE = bridge

    fp_root = resolve_fleetpy_root()
    if str(fp_root) not in sys.path:
        sys.path.insert(0, str(fp_root))

    _patch_fleetpy_directory_resolver(fp_root)

    import_errors: List[str] = []

    hooked_sim = 0
    for sim_cls in _iter_package_classes("src.simulation", fp_root / "src" / "simulation", import_errors):
        for candidate_method in ("step_simulation", "step", "check_sim_env_status", "add_new_requests"):
            if candidate_method in sim_cls.__dict__:
                status = _wrap_sim_tick_method(sim_cls, candidate_method)
                if status in ("wrapped", "already_wrapped"):
                    hooked_sim += 1
                break

    hooked_fc = 0
    for fc_cls in _iter_package_classes("src.fleetctrl", fp_root / "src" / "fleetctrl", import_errors):
        if "time_trigger" in fc_cls.__dict__:
            status = _wrap_sim_tick_method(fc_cls, "time_trigger")
            if status in ("wrapped", "already_wrapped"):
                hooked_fc += 1

    if hooked_sim == 0 and hooked_fc == 0:
        err_detail = f" Import errors: {import_errors[:3]}" if import_errors else ""
        raise RuntimeError(
            f"Could not hook any FleetPy simulation or fleetctrl step method under {fp_root / 'src'}.{err_detail}"
        )

    for repo_cls in _iter_package_classes("src.fleetctrl.repositioning", fp_root / "src" / "fleetctrl" / "repositioning"):
        if "determine_and_create_repositioning_plans" in repo_cls.__dict__ and not getattr(
            repo_cls, "_live_stream_patched", False
        ):
            _orig_repo = repo_cls.__dict__["determine_and_create_repositioning_plans"]

            def _repo_with_ingested_events(self, sim_time, *args, _fn=_orig_repo, **kwargs):
                if _ACTIVE_BRIDGE is not None:
                    self.live_ingested_events = _ACTIVE_BRIDGE.get_active_events_for_fleetpy(sim_time)
                    self.live_event_policy = _ACTIVE_BRIDGE.event_policy
                    self.live_event_optimizer = _ACTIVE_BRIDGE.event_optimizer
                return _fn(self, sim_time, *args, **kwargs)

            repo_cls.determine_and_create_repositioning_plans = _repo_with_ingested_events
            repo_cls._live_stream_patched = True