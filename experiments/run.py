"""Run every combination in a scenario file through FleetPy, with optional Gemini LLM event streaming.

    python experiments/run.py experiments/scenarios/surge_x2.yaml            # run all
    python experiments/run.py experiments/scenarios/surge_x2.yaml --dry-run  # print configs only
    python experiments/run.py experiments/scenarios/surge_x2.yaml --only reservation5

    # Run with live Gemini LLM event generation & ingestion:
    python experiments/run.py experiments/scenarios/surge_x2.yaml --llm-provider gemini

Works from any directory. Results go to results/<study>/<run>/; the composed config and
the hash of every layer file are written next to them in results/<study>/configs/<run>.yaml.
"""
from __future__ import annotations

import argparse
import functools
import inspect
import json
import multiprocessing as mp
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compose import FLEETPY, RUNNER_KEYS, expand  # noqa: E402

EVENT_DIR = FLEETPY / "event_processing"
for _p in (FLEETPY, EVENT_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from event_processing.gemini_llm_client import DEFAULT_GEMINI_MODEL  # noqa: E402
from event_processing.live_event_bridge import (  # noqa: E402
    LiveEventSimulationBridge,
    install_fleetpy_hooks,
    resolve_config_path,
    resolve_processed_data_dir,
)

RESULTS = FLEETPY / "results"
PROCESSED_DATA_DIR = resolve_processed_data_dir(FLEETPY)


def _resolve_user_path(raw_path: str, base_cwd: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return (base_cwd / p).resolve()


def _suffix_path_for_run(path: Optional[Path], run_name: str, multi_run: bool) -> Optional[Path]:
    if path is None or not multi_run:
        return path
    return path.with_name(f"{path.stem}_{run_name}{path.suffix}")


def _resolve_processed_dir(data_dir: Path) -> Path:
    """Locate the directory containing processed artifacts (`fare.npy`, `zones.csv`, etc.)."""
    candidates = (
        data_dir,
        PROCESSED_DATA_DIR,
        FLEETPY / "data" / "processed",
        EVENT_DIR / "data" / "processed",
        EVENT_DIR,
        FLEETPY,
    )
    for candidate in candidates:
        p = Path(candidate)
        if (p / "fare.npy").is_file() or (p / "zones.csv").is_file():
            return p.resolve()
    return data_dir.resolve()


def _resolve_zones_csv(
    bridge: LiveEventSimulationBridge,
    zones_path: Optional[Path],
    proc_dir: Path,
) -> Optional[Path]:
    """Locate the active `zones.csv` file used by the bridge."""
    bridge_zones = getattr(bridge, "zones", None)
    candidates = (
        zones_path,
        getattr(bridge_zones, "path", None),
        getattr(bridge_zones, "zones_path", None),
        proc_dir / "zones.csv",
        PROCESSED_DATA_DIR / "zones.csv",
        EVENT_DIR / "zones.csv",
        FLEETPY / "zones.csv",
    )
    for candidate in candidates:
        if candidate is not None:
            p = Path(candidate)
            if p.is_file():
                return p.resolve()
    return None


def _patch_contracts_paths(proc_dir: Path, zones_csv: Optional[Path]) -> None:
    """Point `contracts.PROC` and `contracts.Zones()` to the resolved processed data directory."""
    try:
        from event_processing import contracts
    except ImportError:
        try:
            import contracts  # type: ignore[no-redef]
        except ImportError:
            return

    old_proc = getattr(contracts, "PROC", None)
    if proc_dir.is_dir():
        contracts.PROC = proc_dir
        if old_proc is not None:
            old_proc_path = Path(old_proc)
            for attr_name, attr_val in list(vars(contracts).items()):
                if isinstance(attr_val, (str, Path)):
                    p = Path(attr_val)
                    try:
                        rel = p.relative_to(old_proc_path)
                        candidate = proc_dir / rel
                        if candidate.exists():
                            setattr(contracts, attr_name, candidate if isinstance(attr_val, Path) else str(candidate))
                    except ValueError:
                        pass

    if zones_csv is None or not zones_csv.is_file():
        return

    for z_attr in ("ZONES_CSV", "ZONES_PATH", "DEFAULT_ZONES_PATH"):
        if hasattr(contracts, z_attr):
            cur = getattr(contracts, z_attr)
            setattr(contracts, z_attr, zones_csv if isinstance(cur, Path) else str(zones_csv))

    zones_cls = getattr(contracts, "Zones", None)
    if zones_cls is None:
        return
    orig_init = zones_cls.__init__
    if getattr(orig_init, "_zones_path_patched", False):
        return

    sig = inspect.signature(orig_init)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    first_param = params[0] if params else None

    @functools.wraps(orig_init)
    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if first_param is not None:
            pname = first_param.name
            if not args and pname not in kwargs:
                default_val = first_param.default
                if (
                    default_val is inspect.Parameter.empty
                    or default_val is None
                    or not Path(default_val).exists()
                ):
                    kwargs[pname] = str(zones_csv)
            elif args and (args[0] is None or not Path(args[0]).exists()):
                args = (str(zones_csv), *args[1:])
            elif pname in kwargs and (kwargs[pname] is None or not Path(kwargs[pname]).exists()):
                kwargs[pname] = str(zones_csv)
        orig_init(self, *args, **kwargs)

    _patched_init._zones_path_patched = True  # type: ignore[attr-defined]
    zones_cls.__init__ = _patched_init


def _is_preingested_event_file(path: Optional[Path]) -> bool:
    """Return True if `path` is a JSONL file of already-ingested event snapshots rather than raw reports."""
    if path is None or not path.is_file() or path.suffix.lower() == ".csv":
        return False
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    return False
                if "events" in obj or "active_events" in obj:
                    return True
                if "event_id" in obj and "location" in obj and "text" not in obj:
                    return True
                return False
    except Exception:
        return False
    return False


def _install_preingested_replay(bridge: LiveEventSimulationBridge, snapshot_path: Path, sim_date: str) -> int:
    """Feed pre-ingested event snapshots from `snapshot_path` into `bridge.ingestor.store` as sim time advances."""
    import pandas as pd

    try:
        from event_processing.event_ingestor import EventRecord
    except ImportError:
        from event_ingestor import EventRecord  # type: ignore[no-redef]

    def _parse_ts(val: Any) -> Optional[pd.Timestamp]:
        if val is None or (isinstance(val, str) and not val.strip()):
            return None
        ts = pd.Timestamp(val)
        if pd.isna(ts):
            return None
        return ts.tz_convert(None) if ts.tzinfo is not None else ts

    base_day = pd.Timestamp(sim_date).normalize()
    timeline: List[tuple[pd.Timestamp, List[Dict[str, Any]], bool]] = []

    with snapshot_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            if "events" in obj or "active_events" in obj:
                ev_list = obj.get("events") if "events" in obj else obj.get("active_events")
                ts_raw = (
                    obj.get("sim_timestamp")
                    or obj.get("time")
                    or obj.get("timestamp")
                    or obj.get("sim_time")
                )
                ts = _parse_ts(ts_raw) or base_day
                timeline.append((ts, list(ev_list or []), True))
            elif "event_id" in obj and "location" in obj:
                ts_raw = obj.get("last_updated") or obj.get("time_start") or obj.get("first_seen")
                ts = _parse_ts(ts_raw) or base_day
                timeline.append((ts, [obj], False))

    timeline.sort(key=lambda item: item[0])
    if timeline:
        day_shift = base_day - timeline[0][0].floor("D")
        if day_shift != pd.Timedelta(0):
            shifted_timeline: List[tuple[pd.Timestamp, List[Dict[str, Any]], bool]] = []
            for ts, ev_dicts, is_full_snapshot in timeline:
                shifted_evs: List[Dict[str, Any]] = []
                for ev in ev_dicts:
                    ev_copy = dict(ev)
                    for k in ("time_start", "time_end", "first_seen", "last_updated"):
                        parsed_k = _parse_ts(ev_copy.get(k))
                        if parsed_k is not None:
                            ev_copy[k] = (parsed_k + day_shift).isoformat()
                    shifted_evs.append(ev_copy)
                shifted_timeline.append((ts + day_shift, shifted_evs, is_full_snapshot))
            timeline = shifted_timeline

    cursor = {"idx": 0}

    def _apply_until(sim_seconds: float) -> List[Dict[str, Any]]:
        now_ts = base_day + pd.Timedelta(seconds=float(sim_seconds))
        while cursor["idx"] < len(timeline) and timeline[cursor["idx"]][0] <= now_ts:
            snap_ts, ev_dicts, is_full_snapshot = timeline[cursor["idx"]]
            cursor["idx"] += 1
            seen_ids = set()
            for ev in ev_dicts:
                eid = str(ev.get("event_id") or "")
                if not eid:
                    continue
                seen_ids.add(eid)
                t_start = _parse_ts(ev.get("time_start"))
                t_end = _parse_ts(ev.get("time_end"))
                rec = EventRecord(
                    event_id=eid,
                    event_type=str(ev.get("event_type") or "other"),
                    location=int(ev["location"]) if ev.get("location") is not None else None,
                    start_time=t_start,
                    end_time=t_end,
                    magnitude=int(ev["magnitude"]) if ev.get("magnitude") is not None else None,
                    confidence=float(ev.get("confidence_level", ev.get("confidence", 0.5))),
                    attr_confidence=dict(ev.get("attr_confidence") or {}),
                    status=str(ev.get("status") or "active"),
                    first_seen=t_start or snap_ts,
                    last_updated=snap_ts,
                )
                bridge.ingestor.store.upsert(rec)
            if is_full_snapshot:
                for active_rec in list(bridge.ingestor.store.active()):
                    if active_rec.event_id not in seen_ids:
                        bridge.ingestor.store.drop(active_rec.event_id, "snapshot_ended", snap_ts)
        bridge._last_published_events = bridge.ingestor.store.snapshot()
        return bridge._last_published_events

    for hook_name in ("advance_to", "sync_to_sim_time", "step_to", "on_sim_step"):
        if hasattr(bridge, hook_name):
            setattr(bridge, hook_name, _apply_until)

    _apply_until(0.0)
    return len(timeline)


def _attach_llm_diagnostics(bridge: LiveEventSimulationBridge) -> Dict[str, Any]:
    """Thread-safely wrap LLM backend methods to record per-component call counts, latencies, and errors."""
    gen_scale = float(bridge.gen_state.get("llm_usage_scale", 0.0))
    ing_usage = float(getattr(bridge.ingestor.cfg, "LLM_usage", 0.0))
    diag_lock = threading.Lock()

    backend_url = getattr(bridge.llm_backend, "base_url", None)

    diag: Dict[str, Any] = {
        "enabled": bridge.llm_backend is not None,
        "provider": getattr(bridge.llm_backend, "provider", "gemini") if bridge.llm_backend is not None else None,
        "url": backend_url,
        "model": getattr(bridge.llm_backend, "model", None),
        "config": {
            "generator_llm_usage_scale": gen_scale,
            "ingestor_llm_usage": ing_usage,
            "ingestor_batch_min": bridge.ingestor_wake_interval_min,
        },
        "totals": {
            "calls_attempted": 0,
            "calls_ok": 0,
            "calls_failed": 0,
            "total_latency_s": 0.0,
        },
        "ingestor": {
            "calls_ok": 0,
            "calls_failed": 0,
            "total_latency_s": 0.0,
        },
        "generator": {
            "calls_ok": 0,
            "calls_failed": 0,
            "storyline_calls_ok": 0,
            "storyline_calls_failed": 0,
            "report_calls_ok": 0,
            "report_calls_failed": 0,
            "total_latency_s": 0.0,
        },
        "last_error": None,
    }
    bridge._llm_diag = diag  # type: ignore[attr-defined]

    backend = bridge.llm_backend
    if backend is None:
        return diag

    def _wrap_method(method_name: str, component: str, sub_key: Optional[str] = None) -> None:
        orig_fn: Optional[Callable[..., Any]] = getattr(backend, method_name, None)
        if orig_fn is None or getattr(orig_fn, "_diag_wrapped", False):
            return

        @functools.wraps(orig_fn)
        def _instrumented(*args: Any, **kwargs: Any) -> Any:
            with diag_lock:
                diag["totals"]["calls_attempted"] += 1
            t0 = time.perf_counter()
            try:
                result = orig_fn(*args, **kwargs)
            except Exception as exc:
                dt = time.perf_counter() - t0
                with diag_lock:
                    diag["totals"]["calls_failed"] += 1
                    diag["totals"]["total_latency_s"] += dt
                    diag[component]["calls_failed"] += 1
                    diag[component]["total_latency_s"] += dt
                    if sub_key:
                        diag[component][f"{sub_key}_calls_failed"] += 1
                    diag["last_error"] = {
                        "component": component,
                        "method": method_name,
                        "error": repr(exc),
                    }
                    fail_n = diag["totals"]["calls_failed"]
                if fail_n <= 3:
                    print(f"[LLM ERROR][{component}.{method_name}] {exc}", flush=True)
                raise

            dt = time.perf_counter() - t0
            with diag_lock:
                diag["totals"]["calls_ok"] += 1
                diag["totals"]["total_latency_s"] += dt
                diag[component]["calls_ok"] += 1
                diag[component]["total_latency_s"] += dt
                if sub_key:
                    diag[component][f"{sub_key}_calls_ok"] += 1
                comp_ok = diag[component]["calls_ok"]

            if comp_ok == 1:
                print(f"[LLM] First {component} call succeeded via {method_name} ({dt:.2f}s)", flush=True)
            return result

        _instrumented._diag_wrapped = True  # type: ignore[attr-defined]
        setattr(backend, method_name, _instrumented)

    _wrap_method("_call", "ingestor")
    _wrap_method("complete", "generator", sub_key="storyline")
    _wrap_method("write_report", "generator", sub_key="report")
    _wrap_method("write_reports_batch", "generator", sub_key="report")
    return diag


def _print_llm_startup_banner(bridge: LiveEventSimulationBridge, run_name: str) -> None:
    diag: Optional[Dict[str, Any]] = getattr(bridge, "_llm_diag", None)
    if not diag or not diag.get("enabled"):
        print(
            f"[LLM] Run={run_name} | Status=DISABLED (no --llm-provider gemini or --gemini-api-key provided; "
            "using deterministic/rule-based logic)",
            flush=True,
        )
        return

    cfg = diag["config"]
    print(
        f"[LLM] Run={run_name} | Status=ENABLED | Provider={diag.get('provider')} | "
        f"Model={diag['model']} | BatchInterval={cfg['ingestor_batch_min']}m | "
        f"ConfigScales(gen={cfg['generator_llm_usage_scale']}, ingestor={cfg['ingestor_llm_usage']})",
        flush=True,
    )


def _print_llm_diagnostics(bridge: LiveEventSimulationBridge, run_name: str) -> None:
    diag: Optional[Dict[str, Any]] = getattr(bridge, "_llm_diag", None)
    print("\n=== LLM Diagnostic Summary ===")
    if not diag or not diag.get("enabled"):
        print(f"Scenario Run        : {run_name}")
        print("LLM Status          : DISABLED (no --llm-provider gemini or --gemini-api-key provided)")
        print("==============================\n", flush=True)
        return

    totals = diag["totals"]
    ing = diag["ingestor"]
    gen = diag["generator"]
    cfg = diag["config"]

    attempted = totals["calls_attempted"]
    ok = totals["calls_ok"]
    failed = totals["calls_failed"]
    success_rate = f"{(ok / attempted * 100.0):.1f}%" if attempted > 0 else "N/A (0 calls)"
    avg_total_ms = (totals["total_latency_s"] / attempted * 1000.0) if attempted > 0 else 0.0

    ing_total = ing["calls_ok"] + ing["calls_failed"]
    ing_avg_ms = (ing["total_latency_s"] / ing_total * 1000.0) if ing_total > 0 else 0.0

    gen_total = gen["calls_ok"] + gen["calls_failed"]
    gen_avg_ms = (gen["total_latency_s"] / gen_total * 1000.0) if gen_total > 0 else 0.0

    print(f"Scenario Run        : {run_name}")
    print(f"Provider / Model    : {diag.get('provider')}  |  model={diag['model']}")
    print(f"Endpoint            : {diag['url']}")
    print(f"Ingestor Wake Cycle : every {cfg['ingestor_batch_min']} simulated minutes")
    print(
        f"Config LLM Scales   : generator.llm_usage_scale={cfg['generator_llm_usage_scale']}, "
        f"ingestor.LLM_usage={cfg['ingestor_llm_usage']}"
    )
    print(
        f"Total LLM Calls     : attempted={attempted}, succeeded={ok}, failed={failed}, "
        f"success_rate={success_rate}, avg_latency={avg_total_ms:.1f}ms, total_time={totals['total_latency_s']:.2f}s"
    )
    print(
        f"Ingestor Calls      : succeeded={ing['calls_ok']}, failed={ing['calls_failed']}, "
        f"avg_latency={ing_avg_ms:.1f}ms"
    )
    print(
        f"Generator Calls     : succeeded={gen['calls_ok']} "
        f"(storyline={gen['storyline_calls_ok']}, report={gen['report_calls_ok']}), "
        f"failed={gen['calls_failed']} "
        f"(storyline={gen['storyline_calls_failed']}, report={gen['report_calls_failed']}), "
        f"avg_latency={gen_avg_ms:.1f}ms"
    )

    if hasattr(bridge, "get_llm_usage_counts"):
        print(f"Stream Item Counts  : {json.dumps(bridge.get_llm_usage_counts())}")

    if diag["last_error"] is not None:
        print(f"Last LLM Error      : {diag['last_error']}")

    if attempted == 0:
        print("Diagnosis           : 0 calls triggered (check LLM usage scales or input window).")
    elif failed > 0 and ok == 0:
        print("Diagnosis           : All LLM calls failed; components fell back to the built-in parser.")
    elif failed > 0:
        print("Diagnosis           : Partial LLM failures occurred; failed calls fell back to the built-in parser or templates.")
    else:
        print("Diagnosis           : Healthy — LLM actively served all attempted calls.")
    print("==============================\n", flush=True)


def _infer_sim_date(params: dict, explicit_sim_date: Optional[str]) -> str:
    if explicit_sim_date:
        return explicit_sim_date
    for key in ("start_time", "rq_file"):
        val = str(params.get(key) or "")
        match = re.search(r"\d{4}-\d{2}-\d{2}", val)
        if match:
            return match.group(0)
    return "2018-11-12"


def _setup_llm_bridge(params: dict, llm_opts: Dict[str, Any]) -> LiveEventSimulationBridge:
    run_name = str(params.get("scenario_name") or "run")
    multi_run = bool(llm_opts.get("multi_run", False))
    sim_date = _infer_sim_date(params, llm_opts.get("sim_date"))

    in_path: Optional[Path] = llm_opts.get("input_file")
    out_path: Optional[Path] = _suffix_path_for_run(llm_opts.get("output_file"), run_name, multi_run)
    zones_path: Optional[Path] = llm_opts.get("zones_file")
    proc_dir: Path = llm_opts["processed_data_dir"]

    truth_db_raw = str(llm_opts.get("truth_db") or ":memory:")
    truth_db = (
        ":memory:"
        if truth_db_raw == ":memory:"
        else str(_suffix_path_for_run(Path(truth_db_raw), run_name, multi_run))
    )
    ing_db_path = _suffix_path_for_run(llm_opts.get("ingestor_db"), run_name, multi_run)
    dbg_db_path = _suffix_path_for_run(llm_opts.get("debug_db"), run_name, multi_run)

    preingested_mode = _is_preingested_event_file(in_path)
    bridge_input_file = None if preingested_mode else in_path
    effective_llm_provider = None if preingested_mode else llm_opts.get("llm_provider")

    if effective_llm_provider == "gemini":
        resolved_model = (
            llm_opts.get("llm_model")
            or os.environ.get("GEMINI_MODEL")
            or os.environ.get("GEMINI_FLASH_MODEL")
            or DEFAULT_GEMINI_MODEL
        )
    else:
        resolved_model = None

    effective_policy = llm_opts.get("event_policy") or params.get("op_event_policy", "confidence")
    effective_optimizer = llm_opts.get("optimizer") or params.get("op_event_optimizer", "single")

    bridge = LiveEventSimulationBridge(
        fleetpy_root=FLEETPY,
        gen_config_path=llm_opts["gen_config"],
        ingestor_config_path=llm_opts["ingestor_config"],
        llm_model=resolved_model,
        llm_usage_override=llm_opts.get("llm_usage"),
        llm_provider=effective_llm_provider,
        gemini_api_key=llm_opts.get("gemini_api_key"),
        sim_date=sim_date,
        seed=int(llm_opts.get("stream_seed", 0)),
        truth_db_path=truth_db,
        ingestor_db_path=str(ing_db_path) if ing_db_path is not None else None,
        debug_db_path=str(dbg_db_path) if dbg_db_path is not None else None,
        debug=True if llm_opts.get("debug") else None,
        target_concurrent_events=llm_opts.get("concurrent_events"),
        messages_per_minute=llm_opts.get("rate_per_min"),
        log_interval=float(llm_opts.get("log_interval", 30.0)),
        input_file=bridge_input_file,
        output_file=out_path,
        zones_path=zones_path,
        processed_data_dir=proc_dir,
    )
    bridge.event_policy = str(effective_policy)
    bridge.event_optimizer = str(effective_optimizer)

    _attach_llm_diagnostics(bridge)
    _print_llm_startup_banner(bridge, run_name)

    _patch_contracts_paths(proc_dir, _resolve_zones_csv(bridge, zones_path, proc_dir))
    install_fleetpy_hooks(bridge)
    if preingested_mode and in_path is not None:
        n_snaps = _install_preingested_replay(bridge, in_path, sim_date)
        print(f"[simulation] Replaying {n_snaps} pre-ingested event snapshots from {in_path} into FleetPy...", flush=True)

    params["op_event_policy"] = bridge.event_policy
    params["op_event_optimizer"] = bridge.event_optimizer

    return bridge


def _simulate(params: dict, llm_opts: Optional[Dict[str, Any]] = None):
    bridge: Optional[LiveEventSimulationBridge] = None
    run_name = str(params.get("scenario_name") or "run")
    if llm_opts and llm_opts.get("enabled"):
        bridge = _setup_llm_bridge(params, llm_opts)

    try:
        os.chdir(FLEETPY)
        if str(FLEETPY) not in sys.path:
            sys.path.insert(0, str(FLEETPY))
        from src.misc.config import ConstantConfig
        from src.misc.init_modules import load_simulation_environment
        print(f"RUNNING {params['scenario_name']}", flush=True)
        load_simulation_environment(ConstantConfig(params)).run()
        print(f"COMPLETED {params['scenario_name']}", flush=True)
    except KeyboardInterrupt:
        if bridge is not None:
            _print_llm_diagnostics(bridge, f"{run_name} (interrupted)")
        raise
    finally:
        if bridge is not None:
            print("Ingestor Summary:", json.dumps(bridge.ingestor.summary(), indent=2, default=str), flush=True)
            _print_llm_diagnostics(bridge, run_name)
            bridge.close()


def main():
    launch_cwd = Path.cwd().resolve()

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario")
    parser.add_argument("--dry-run", action="store_true", help="print composed configs, run nothing")
    parser.add_argument("--only", help="run only names containing this text")

    # ---- Gemini LLM & Live Event Stream Options ----
    parser.add_argument(
        "--llm-provider",
        choices=["gemini"],
        default=None,
        help="Enable LLM backend provider ('gemini', uses GEMINI_API_KEY)",
    )
    parser.add_argument(
        "--gemini-api-key",
        default=None,
        help="Google Gemini API key (defaults to GEMINI_API_KEY / GOOGLE_API_KEY env var)",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help=f"Gemini model name (default: {DEFAULT_GEMINI_MODEL})",
    )
    parser.add_argument(
        "--llm-usage",
        type=float,
        default=None,
        help="Share of reports/messages sent to the LLM (0..1]; defaults to config files",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="Optional JSONL or CSV input file (raw reports for ingestor, or pre-ingested event snapshots)",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional JSONL output file for ingested event snapshots",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help=f"Path to processed data directory (defaults to {PROCESSED_DATA_DIR})",
    )
    parser.add_argument(
        "--zones-file",
        default=None,
        help="Optional explicit path to zones.csv (defaults to <data-dir>/zones.csv)",
    )
    parser.add_argument(
        "--gen-config",
        default=None,
        help="Path to generator config (defaults to event_processing/config.txt)",
    )
    parser.add_argument(
        "--ingestor-config",
        default=None,
        help="Path to ingestor config (defaults to event_processing/file_event_ingestor_config.json)",
    )
    parser.add_argument(
        "--truth-db",
        default=":memory:",
        help="Path to EventTruthDatabase SQLite file (default: :memory:, or auto temp file in --debug mode)",
    )
    parser.add_argument(
        "--ingestor-db",
        default=None,
        help="Optional SQLite path for active EventIngestor outputs & active messages",
    )
    parser.add_argument(
        "--debug-db",
        default=None,
        help="Optional SQLite path for EventIngestor debug accuracy stats & per-event debug records",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug truth tracking and EventIngestor prediction accuracy evaluation",
    )
    parser.add_argument(
        "--concurrent-events",
        type=int,
        default=None,
        help="Override target concurrent events in EventStreamGenerator rolling storyline",
    )
    parser.add_argument(
        "--rate-per-min",
        type=float,
        default=None,
        help="Override generated messages per simulated minute (> 0)",
    )
    parser.add_argument(
        "--log-interval",
        type=float,
        default=30.0,
        help="Wall-clock seconds between live stream progress updates (default: 30)",
    )
    parser.add_argument(
        "--sim-date",
        default=None,
        help="Simulation base date override (defaults to run start_time date or 2018-11-12)",
    )
    parser.add_argument("--stream-seed", type=int, default=0)
    parser.add_argument(
        "--event-policy",
        choices=["none", "generic", "confidence", "decision_aware"],
        default=None,
        help="Verification policy override for live ingested events",
    )
    parser.add_argument(
        "--optimizer",
        choices=["single", "lookahead"],
        default=None,
        help="Event optimizer override ('single' or 'lookahead')",
    )
    args = parser.parse_args()

    if args.gemini_api_key and args.llm_provider is None:
        args.llm_provider = "gemini"

    has_llm_target = args.llm_provider == "gemini"
    if (args.llm_model or args.llm_usage is not None) and not has_llm_target:
        parser.error("--llm-model/--llm-usage require --llm-provider gemini (or --gemini-api-key)")

    llm_enabled = has_llm_target or bool(args.input_file)

    spec, runs = expand(args.scenario)
    if args.only:
        runs = [r for r in runs if args.only in r.name]
    print(f"{spec['study']}: {len(runs)} run(s)")
    for run in runs:
        print("  " + run.name)
    if args.dry_run:
        for run in runs:
            print(f"\n# {run.name}\n" + yaml.safe_dump(run.params, sort_keys=False))
        return

    raw_data_dir = _resolve_user_path(args.data_dir, launch_cwd) if args.data_dir else PROCESSED_DATA_DIR
    llm_opts: Optional[Dict[str, Any]] = None
    if llm_enabled:
        llm_opts = {
            "enabled": True,
            "multi_run": len(runs) > 1,
            "llm_provider": args.llm_provider,
            "gemini_api_key": args.gemini_api_key,
            "llm_model": args.llm_model,
            "llm_usage": args.llm_usage,
            "input_file": _resolve_user_path(args.input_file, launch_cwd) if args.input_file else None,
            "output_file": _resolve_user_path(args.output_file, launch_cwd) if args.output_file else None,
            "processed_data_dir": _resolve_processed_dir(raw_data_dir),
            "zones_file": _resolve_user_path(args.zones_file, launch_cwd) if args.zones_file else None,
            "gen_config": (
                _resolve_user_path(args.gen_config, launch_cwd)
                if args.gen_config
                else resolve_config_path("config.txt")
            ),
            "ingestor_config": (
                _resolve_user_path(args.ingestor_config, launch_cwd)
                if args.ingestor_config
                else resolve_config_path("file_event_ingestor_config.json")
            ),
            "truth_db": (
                args.truth_db
                if args.truth_db == ":memory:"
                else str(_resolve_user_path(args.truth_db, launch_cwd))
            ),
            "ingestor_db": _resolve_user_path(args.ingestor_db, launch_cwd) if args.ingestor_db else None,
            "debug_db": _resolve_user_path(args.debug_db, launch_cwd) if args.debug_db else None,
            "debug": args.debug,
            "concurrent_events": args.concurrent_events,
            "rate_per_min": args.rate_per_min,
            "log_interval": args.log_interval,
            "sim_date": args.sim_date,
            "stream_seed": args.stream_seed,
            "event_policy": args.event_policy,
            "optimizer": args.optimizer,
        }

    config_dir = RESULTS / spec["study"] / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for run in runs:
        (config_dir / f"{run.name}.yaml").write_text(yaml.safe_dump(
            {"provenance": run.provenance(), "params": run.params}, sort_keys=False))
        jobs.append({k: v for k, v in run.params.items() if k not in RUNNER_KEYS})

    n_parallel = int(runs[0].params.get("n_parallel_sim", 1)) if runs else 1
    if n_parallel == 1:
        for job in jobs:
            _simulate(job, llm_opts)
    else:
        with mp.Pool(n_parallel) as pool:
            pool.starmap(_simulate, [(job, llm_opts) for job in jobs])


if __name__ == "__main__":
    main()