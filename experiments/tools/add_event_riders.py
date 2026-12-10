"""Add events' extra riders to a FleetPy request file.

    python experiments/tools/add_event_riders.py --event experiments/streams/my_events.json \
        --event-scale 0.05 --out-suffix my_events

Event JSON (the format EventAwareRepositioning reads):
  {"events": [{"location": 161, "end_time": "19:00", "magnitude": 15000}, ...],
   "event_duration_h": 2.0}
location is a TLC zone ID; end_time is HH:MM on --date or a full timestamp; an event may
set its own "event_duration_h". Each event gets start = end - event_duration_h, as
EventAwareRepositioning assumes.

For every clock hour the fitted event table (data/models/xgboost/event_uplift.json) gives
extra real trips per hour; times --event-scale that is the Poisson mean of added riders in
that hour. Each rider:
  * request time uniform within the hour,
  * origin: a random network node of a FleetPy zone mapped to the event's TLC zone,
  * destination: the destination of a random base-file request that starts in the same
    zone (any base request if there are none).
With --taxi-share s (team heuristic, matches XGBoostDemandForecast op_forecast_event_model: taxi_share) the
event instead adds Poisson(attendance x s x --event-scale) riders, request times uniform over the
--departure-min minutes (default 60) after the event's end.
Writes <base>_<suffix>.csv to --out-dir (default data/demand; same columns, new request IDs
above the base file's maximum) and <base>_<suffix>_riders.csv listing only the added riders,
with the index of the event that produced each rider. The base file is not changed.
Same seed, same output. With one event the output equals the original single-event script's
(FleetEval/evaluation/scripts/add_event_riders.py in AMS-560-Project).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # AMS-560-Group8
sys.path.insert(0, str(ROOT))
from src.fleetctrl.forecast.xgboost_demand_model import XGBoostDemandModel, extra_trips  # noqa: E402

DEMAND = ROOT / "data" / "demand"
ZONES = ROOT / "data" / "zones"
MODEL = ROOT / "data" / "models" / "xgboost"


def events_from_json(path, date):
    """[(tlc_zone, start, attendance), ...] for every event in the JSON."""
    spec = json.loads(Path(path).read_text())
    events = spec.get("events", [])
    if not events:
        raise ValueError("The event JSON lists no events")
    default_duration = float(spec.get("event_duration_h", 2.0))
    out = []
    for e in events:
        end = (pd.Timestamp(e["end_time"]) if len(str(e["end_time"])) > 5
               else date + pd.Timedelta(str(e["end_time"]) + ":00"))
        start = end - pd.Timedelta(hours=float(e.get("event_duration_h", default_duration)))
        out.append((int(e["location"]), start, float(e["magnitude"])))
    return out


def expected_riders_per_hour(table, attendance, start, date, event_scale):
    """{hour index since midnight: Poisson mean of added riders}."""
    start_hour = start.floor("h")
    out = {}
    for offset in table["offsets"]:
        hour = start_hour + pd.Timedelta(hours=int(offset))
        mean = extra_trips(table, attendance, offset) * event_scale
        if mean > 0 and hour.normalize() == date:
            out[int((hour - date) / pd.Timedelta(hours=1))] = mean
    return out


def add_riders(base, nodes_by_zone, tlc_zone, crosswalk, per_hour, rng, next_id):
    zones = [z for z, tlc in crosswalk.items() if tlc == tlc_zone]
    origins = np.concatenate([nodes_by_zone[z] for z in zones if z in nodes_by_zone]) if zones else np.array([])
    if origins.size == 0:
        raise ValueError(f"TLC zone {tlc_zone} has no nodes in the FleetPy zone system")
    from_zone = base[base.start.isin(origins)]
    pool = (from_zone if len(from_zone) else base).end.to_numpy()
    rows = []
    # per_hour: {hour: mean} (uplift) or {(t_start, t_end): mean} (taxi share), times in s since midnight
    intervals = sorted(((h * 3600, (h + 1) * 3600) if not isinstance(h, tuple) else h, m) for h, m in per_hour.items())
    for (t_start, t_end), mean in intervals:
        for _ in range(rng.poisson(mean)):
            rows.append(dict(request_id=next_id, rq_time=int(t_start + rng.integers(0, t_end - t_start)),
                             start=int(rng.choice(origins)), end=int(rng.choice(pool))))
            next_id += 1
    riders = pd.DataFrame(rows, columns=["request_id", "rq_time", "start", "end"])
    return riders[riders.start != riders.end], next_id


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--event", required=True, help="event JSON (as for EventAwareRepositioning); one or more events")
    p.add_argument("--base", default="2018-11-12_sample_5_1.csv", help="request file in data/demand")
    p.add_argument("--date", default="2018-11-12", help="date of sim_time 0")
    p.add_argument("--event-scale", type=float, default=0.05,
                   help="fraction of the events' real extra trips to add (0.05 = same as a 5%% sample)")
    p.add_argument("--taxi-share", type=float, default=None,
                   help="share of attendees taking a taxi after the end (e.g. 0.5); default: the fitted uplift")
    p.add_argument("--departure-min", type=float, default=60.0, help="with --taxi-share: minutes over which they leave")
    p.add_argument("--model", default=str(MODEL))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-suffix", required=True)
    p.add_argument("--out-dir", default=str(DEMAND), help="where to write the files (default data/demand)")
    args = p.parse_args(argv)
    if not np.isfinite(args.event_scale) or args.event_scale < 0:
        p.error("--event-scale must be finite and nonnegative")

    date = pd.Timestamp(args.date).normalize()
    events = events_from_json(args.event, date)
    spec = json.loads(Path(args.event).read_text())
    durations = [float(e.get("event_duration_h", spec.get("event_duration_h", 2.0))) for e in spec["events"]]
    if args.taxi_share is not None:
        if not 0 <= args.taxi_share <= 1 or args.departure_min <= 0:
            p.error("--taxi-share must be in [0, 1] and --departure-min positive")
        table = None
    else:
        table = XGBoostDemandModel.load(args.model).uplift
        if table is None:
            p.error("The model folder has no event_uplift.json")

    base = pd.read_csv(DEMAND / args.base)
    node_zone = pd.read_csv(ZONES / "node_zone_info.csv")
    nodes_by_zone = {z: g.node_index.to_numpy() for z, g in node_zone.groupby("zone_id")}
    info = pd.read_csv(ZONES / "general_information.csv")
    crosswalk = dict(zip(info.zone_id.astype(int), info.taxi_zone.astype(int)))

    rng = np.random.default_rng(args.seed)
    next_id = int(base.request_id.max()) + 1
    added = []
    for k, (tlc_zone, start, attendance) in enumerate(events):
        if args.taxi_share is not None:
            leave = (start + pd.Timedelta(hours=durations[k]) - date).total_seconds()
            per_hour = {(int(leave), int(leave + 60 * args.departure_min)):
                        attendance * args.taxi_share * args.event_scale}
        else:
            per_hour = expected_riders_per_hour(table, attendance, start, date, args.event_scale)
        riders, next_id = add_riders(base, nodes_by_zone, tlc_zone, crosswalk, per_hour, rng, next_id)
        added.append(riders.assign(event_index=k))
        print(f"Event {k}: TLC zone {tlc_zone}, start {start}, attendance {attendance:,.0f} -> {len(riders)} riders; "
              f"expected {({(f'{h:02d}:00' if not isinstance(h, tuple) else f'{h[0] // 3600:02d}:{h[0] % 3600 // 60:02d}+{(h[1] - h[0]) // 60}min'): round(m, 2) for h, m in per_hour.items()})}")
    riders = pd.concat(added, ignore_index=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.base).stem
    out = out_dir / f"{stem}_{args.out_suffix}.csv"
    combined = pd.concat([base, riders[base.columns]], ignore_index=True).sort_values(["rq_time", "request_id"])
    combined.to_csv(out, index=False)
    riders_out = riders if len(events) > 1 else riders.drop(columns="event_index")
    riders_out.to_csv(out_dir / f"{stem}_{args.out_suffix}_riders.csv", index=False)
    print(f"Event scale {args.event_scale}: added {len(riders)} riders -> {out.name} "
          f"({len(combined)} requests; base {len(base)})")
    return out


if __name__ == "__main__":
    main()
