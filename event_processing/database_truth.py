"""The team's event database -> the ground truth for the event generator.

The database supplies the TRUTH only (which events exist, where, when, how big). The stream generator writes
the reports from that truth, so noise and misinformation are experiment settings (error_spec). The database's
own messages are not replayed into the ingestor.

    python event_processing/database_truth.py                    # defaults below
    python event_processing/database_truth.py --n 4 --max-magnitude 20000 --offset-h 0 --name db_day

Steps (README section C and known problems 1-3):

1. Read database/messages_ground_truth.csv, keep the `label == true` rows and one row per event_id
   (event_id, event_type, tlc_zone_id, start, end, magnitude).
2. Select the events (known problem 1: the 4,200 true events are not one coherent day). One event per TLC zone
   (the largest, so no two events overlap at one place; venues that share a zone, e.g. Madison Square Garden
   and the Hammerstein Ballroom, count as one place), optionally only events with magnitude <= --max-magnitude,
   then the --n largest. --n 0 keeps one per zone.
3. Map the times onto the simulated day (known problem 2): the date is replaced with --date (2018-11-12, the
   forecaster's op_forecast_start_date), plus an optional --offset-h.
4. Carry each event's own duration as event_duration_h (known problem 3). The controller uses it per zone and
   hands the end time to the forecaster; add_event_riders.py already honours it.
5. Write two stream JSONs with the same events that differ only in error_spec:
     experiments/streams/<name>_noise.json         noise only (garbled text, duplicated posts)
     experiments/streams/<name>_adversarial.json   the same noise plus misinformation (wrong values)
   and the same events for the full-information forecaster: data/events/<name>/true_event.csv.

Riders for FleetPy then come from experiments/tools/add_event_riders.py on the noise JSON (same events in both).
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "database" / "messages_ground_truth.csv"

# error_spec of each stream (event_stream_generator.parse_error_specs): attribute/size/condition
NOISE = ["text/medium/single", "author/medium/duplicated"]
MISINFORMATION = ["location/large/single", "magnitude/large/spam", "end_time/medium/contradictory"]

# Controller settings: the same as the midtown streams (experiments/streams/midtown_1800_*.json).
CONTROLLER = {"budget_per_step": 1, "budget_total": 6, "risk_tolerance": 0.5}
CORROBORATION = {"social_only_cap": 0.55}

_TYPE = re.compile(r"\b((?:[a-z\-]+ )?(?:game|match|concert|show|night|performance|festival|gala|set|event|"
                   r"party|screening|rally|parade|marathon|tournament|expo|convention|fair))\b")


def event_type(messages):
    """The most common event phrase in the event's true messages (the database has no event_type column)."""
    found = pd.Series([m.group(1) for text in messages for m in [_TYPE.search(str(text).lower())] if m])
    return found.mode().iloc[0] if not found.empty else "event"


def truth_table(path=DATABASE):
    """One row per true event: event_id, event_type, venue_name, tlc_zone_id, start, end, magnitude."""
    rows = pd.read_csv(path)
    true = rows[rows["label"].astype(str).str.lower() == "true"]
    types = true.groupby("event_id")["message"].apply(event_type)
    events = true.drop_duplicates("event_id").set_index("event_id")
    return pd.DataFrame({
        "event_type": types,
        "venue_name": events["venue_name"],
        "tlc_zone_id": events["tlc_zone_id"].astype(int),
        "start": pd.to_datetime(events["true_start_time"]),
        "end": pd.to_datetime(events["true_end_time"]),
        "magnitude": events["true_magnitude"].astype(int),
    }).rename_axis("event_id").reset_index()


def select(table, n=4, max_magnitude=20000, min_magnitude=0):
    """Known problem 1: one event per TLC zone (its largest), within the magnitude bounds, then the n largest."""
    keep = table[(table["magnitude"] <= max_magnitude) & (table["magnitude"] >= min_magnitude)]
    keep = keep.sort_values(["magnitude", "event_id"], ascending=[False, True]).drop_duplicates("tlc_zone_id")
    if n:
        keep = keep.head(n)
    return keep.sort_values(["end", "event_id"]).reset_index(drop=True)


def to_sim_day(ts, date, offset_h):
    """Known problem 2: replace the date with the simulated day, then add the optional offset."""
    day = pd.Timestamp(date) + (ts - ts.normalize())
    return day + pd.Timedelta(hours=offset_h)


def build(name="db_day", n=4, max_magnitude=20000, min_magnitude=0, date="2018-11-12", offset_h=0.0,
          seed=0, stream_hours=3.0, database=DATABASE):
    chosen = select(truth_table(database), n, max_magnitude, min_magnitude)
    if chosen.empty:
        raise SystemExit("no event left after the selection")
    events = []
    for e in chosen.itertuples():
        end = to_sim_day(e.end, date, offset_h)
        events.append({"event_id": e.event_id, "event_type": e.event_type, "venue_name": e.venue_name,
                       "location": int(e.tlc_zone_id), "end_time": end.strftime("%Y-%m-%d %H:%M"),
                       "magnitude": int(e.magnitude),
                       "event_duration_h": round((e.end - e.start).total_seconds() / 3600, 2)})
    database = Path(database).resolve()
    common = {
        "source": str(database.relative_to(ROOT)) if database.is_relative_to(ROOT) else str(database),
        "selection": {"one_per_zone": True, "n_largest": n, "max_magnitude": max_magnitude,
                      "min_magnitude": min_magnitude, "date": date, "offset_h": offset_h},
        "events": events,
        "seed": seed,
        "stream_hours": stream_hours,
        # each event's reports cover the stream_hours before its own end (events end at different times)
        "stream_window": "before_end",
        "event_duration_h": 2.0,          # only for a believed event at a zone with no database event
        "cost_per_mile": 1.0,
        "corroboration": CORROBORATION,
        "controller": CONTROLLER,
    }
    streams = ROOT / "experiments" / "streams"
    streams.mkdir(parents=True, exist_ok=True)
    out = {}
    for kind, spec, doc in (("noise", NOISE, "noise only: garbled text and duplicated posts, no wrong values"),
                            ("adversarial", NOISE + MISINFORMATION,
                             "the same noise plus misinformation: wrong location, inflated crowd size (spam), "
                             "contradictory end times")):
        path = streams / f"{name}_{kind}.json"
        body = {"_doc": f"Events from the team's database (event_processing/database_truth.py); {doc}.",
                **common, "error_spec": spec}
        path.write_text(json.dumps(body, indent=2) + "\n")
        out[kind] = path
    # the same events for the full-information forecaster (op_forecast_event_file)
    truth_dir = ROOT / "data" / "events" / name
    truth_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"start_time": (pd.Timestamp(e["end_time"]) - pd.Timedelta(hours=e["event_duration_h"]))
                   .strftime("%Y-%m-%d %H:%M:%S"),
                   "end_time": pd.Timestamp(e["end_time"]).strftime("%Y-%m-%d %H:%M:%S"),
                   "location_id": e["location"], "expected_attendance": e["magnitude"],
                   "event_id": e["event_id"]} for e in events]).to_csv(truth_dir / "true_event.csv", index=False)
    out["truth"] = truth_dir / "true_event.csv"
    return events, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="db_day")
    ap.add_argument("--n", type=int, default=4, help="keep the n largest events (0 = one per zone, all zones)")
    ap.add_argument("--max-magnitude", type=int, default=20000)
    ap.add_argument("--min-magnitude", type=int, default=0)
    ap.add_argument("--date", default="2018-11-12", help="the simulated day (op_forecast_start_date)")
    ap.add_argument("--offset-h", type=float, default=0.0, help="shift every event by this many hours")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stream-hours", type=float, default=3.0)
    args = ap.parse_args()
    events, out = build(args.name, args.n, args.max_magnitude, args.min_magnitude, args.date, args.offset_h,
                        args.seed, args.stream_hours)
    for e in events:
        print(f"{e['event_id']}  zone {e['location']:>3}  {e['venue_name']:<24} {e['event_type']:<22} "
              f"ends {e['end_time']}  {e['event_duration_h']} h  {e['magnitude']:>6} people")
    for path in out.values():
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
