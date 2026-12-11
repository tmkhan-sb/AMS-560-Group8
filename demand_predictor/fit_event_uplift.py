"""Fit the two-part demand model: normal-day XGBoost + event extra-trips table.

    python demand_predictor/fit_event_uplift.py            # writes data/models/xgboost/

1. Normal day: the three XGBoost quantile models are retrained only on "quiet"
   zone-hours (no event in that zone from 2 h before to 5 h after its start),
   with 1000 trees at learning rate 0.1 (the 300 x 0.05 setting underfit busy
   zones). Event features are all zero there, so the trees learn no event effect.
2. Events: predicted pickups = normal + extra(attendance band, hours since start),
   in real trips per hour at the event's zone. For each band and hour offset,
   extra = sum(actual - normal) / (number of events + PRIOR_EVENTS), i.e. the
   average excess shrunk toward 0 by PRIOR_EVENTS pseudo-events with no effect.
   Events overlapping another event in the same zone are left out. The table is
   made non-decreasing in attendance for every offset (weighted isotonic
   regression) and floored at 0; between band centres it is interpolated in log
   attendance.
   Additive, not multiplicative: an event adds riders, not a percentage. US Open
   nights add ~100 trips/h to a zone with ~2/h normally; a 15,000-person event at
   Madison Square Garden adds a similar number to a zone with ~200/h. A fitted
   multiplier therefore over-predicts big events in busy zones (see holdout).
The fit uses the first 80% of the time window; the last 20% is the hold-out
reported in event_uplift.json, with the multiplicative and per-attendee forms
for comparison. training_data.csv has event START hours only (data_pipeline.py
drops PredictHQ's end times), so offsets count from the start hour.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.fleetctrl.forecast.xgboost_demand_model import XGBoostDemandModel, FEATURES, extra_trips  # noqa: E402

BANDS = [0, 2000, 5000, 15000, 50000, np.inf]
OFFSETS = list(range(-1, 5))          # hours relative to the event's start hour
WINDOW = (-2, 5)                      # quiet = no event in this window
PRIOR_EVENTS = 5.0
TRAIN_FRACTION = 0.80
# TLC zones in FleetPy's Manhattan zone system (evaluation/reports/manhattan_tlc_zone_tt)
MANHATTAN = {4, 12, 13, 24, 41, 42, 43, 45, 48, 50, 68, 74, 75, 79, 87, 88, 90, 100, 107, 113, 114, 116, 120,
             125, 127, 128, 137, 140, 141, 142, 143, 144, 148, 151, 152, 158, 161, 162, 163, 164, 166, 170,
             186, 209, 211, 224, 229, 230, 231, 232, 233, 234, 236, 237, 238, 239, 243, 244, 246, 249, 261,
             262, 263}


def pava(values, weights):
    """Weighted isotonic (non-decreasing) regression."""
    blocks = [[v, w, 1] for v, w in zip(values, weights)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            v0, w0, n0 = blocks[i]
            v1, w1, n1 = blocks[i + 1]
            w = w0 + w1
            blocks[i] = [(v0 * w0 + v1 * w1) / w if w > 0 else (v0 + v1) / 2, w, n0 + n1]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return [b[0] for b in blocks for _ in range(b[2])]


def event_table(data):
    ev = data[data.has_event == 1][["pickup_location_id", "pickup_hour", "expected_attendance"]].copy()
    ev = ev.rename(columns={"pickup_location_id": "zone", "pickup_hour": "start", "expected_attendance": "attendance"})
    ev = ev.sort_values(["zone", "start"])
    gap_prev = ev.groupby("zone").start.diff()
    gap_next = -ev.groupby("zone").start.diff(-1)
    span = pd.Timedelta(hours=WINDOW[1] - WINDOW[0])
    ev["isolated"] = ~((gap_prev < span) | (gap_next < span))
    return ev.reset_index(drop=True)


def mark_quiet(data, events):
    near = set()
    for z, s in zip(events.zone, events.start):
        for k in range(WINDOW[0], WINDOW[1] + 1):
            near.add((z, s + pd.Timedelta(hours=k)))
    keys = list(zip(data.pickup_location_id, data.pickup_hour))
    return np.array([key not in near for key in keys])


def offset_rows(data, events, normal):
    """One row per (isolated event, offset) with actual and normal demand."""
    lookup = dict(zip(zip(data.pickup_location_id, data.pickup_hour), zip(data.total_trips, normal)))
    rows = []
    for e in events[events.isolated].itertuples():
        for k in OFFSETS:
            hit = lookup.get((e.zone, e.start + pd.Timedelta(hours=k)))
            if hit is not None:
                rows.append(dict(zone=e.zone, start=e.start, attendance=e.attendance, offset=k,
                                 actual=float(hit[0]), normal=float(max(hit[1], 0.0))))
    return pd.DataFrame(rows)


def band_of(attendance):
    return pd.cut(attendance, BANDS, right=False, labels=False)


def fit_extra(rows):
    """Extra trips/hour by attendance band and offset (additive, shrunk, isotonic)."""
    rows = rows.assign(band=band_of(rows.attendance))
    centres, counts, table = [], [], {}
    for b in range(len(BANDS) - 1):
        sub = rows[rows.band == b]
        centres.append(float(np.exp(np.log(sub.attendance).mean())) if len(sub) else float(BANDS[b] or 1000))
        counts.append(int(len(sub[sub.offset == 0])))
    for k in OFFSETS:
        raw, w, seen = [], [], []
        for b in range(len(BANDS) - 1):
            sub = rows[(rows.band == b) & (rows.offset == k)]
            if len(sub):
                raw.append(float((sub.actual - sub.normal).sum() / (len(sub) + PRIOR_EVENTS)))
                w.append(len(sub) + PRIOR_EVENTS)
                seen.append(b)
        # Isotonic over bands with events only; an empty band copies the band below it.
        fitted = dict(zip(seen, pava(raw, w)))
        values, last = [], 0.0
        for b in range(len(BANDS) - 1):
            last = fitted.get(b, last)
            values.append(float(max(0.0, last)))
        table[k] = values
    return {"kind": "additive_trips_per_hour", "bands": [b if np.isfinite(b) else None for b in BANDS],
            "band_centres": centres, "events_per_band": counts, "offsets": OFFSETS,
            "extra_trips_per_hour": {str(k): v for k, v in table.items()}, "prior_events": PRIOR_EVENTS}


def fit_multiplier(rows):
    """For comparison only: uplift ratio by band and offset (same shrinkage and isotonic step)."""
    rows = rows.assign(band=band_of(rows.attendance))
    table = {}
    for k in OFFSETS:
        raw, w = [], []
        for b in range(len(BANDS) - 1):
            sub = rows[(rows.band == b) & (rows.offset == k)]
            prior = PRIOR_EVENTS * (sub.normal.mean() if len(sub) else 1.0)
            raw.append(float((sub.actual - sub.normal).sum() / (sub.normal.sum() + prior)) if len(sub) else 0.0)
            w.append(sub.normal.sum() + prior)
        table[k] = [float(max(0.0, v)) for v in pava(raw, w)]
    return table


def main(out_dir=HERE.parent / "data" / "models" / "xgboost"):    # currently: HERE / "saved_models"
    data = pd.read_csv(HERE / "training_data.csv", parse_dates=["pickup_hour"]).sort_values("pickup_hour")
    events = event_table(data)
    data["quiet"] = mark_quiet(data, events)
    cutoff = data.pickup_hour.quantile(TRAIN_FRACTION)
    train = data[(data.pickup_hour < cutoff) & data.quiet]

    model = XGBoostDemandModel()
    model.train(train, train_fraction=1.0, n_estimators=1000, learning_rate=0.1, event_weight=1.0)
    model.unique_zones = [int(z) for z in sorted(data.pickup_location_id.unique())]
    X = data[FEATURES].copy()
    for col in ("expected_attendance", "event_lag_1h", "event_lag_2h", "event_lead_1h", "event_lead_2h", "has_event"):
        X[col] = 0
    X["pickup_location_id"] = pd.Categorical(X.pickup_location_id, categories=model.unique_zones)
    normal = np.maximum(model.models["median"].predict(X), 0)

    rows = offset_rows(data, events, normal)
    fit_rows = rows[rows.start < cutoff]
    table = fit_extra(fit_rows)

    # Hold-out: event hours after the cutoff
    test = rows[rows.start >= cutoff].copy()
    bands = band_of(test.attendance).to_numpy()
    mult = fit_multiplier(fit_rows)
    rho = {k: max(0.0, float((g.actual - g.normal).sum() / (g.attendance.sum() + PRIOR_EVENTS * g.attendance.median())))
           for k, g in fit_rows.groupby("offset")}
    forms = {
        "normal_only": test.normal,
        "additive_by_band (used)": test.normal + [extra_trips(table, a, o) for a, o in zip(test.attendance, test.offset)],
        "multiplier_by_band": test.normal * (1 + np.array([mult[o][b] for o, b in zip(test.offset, bands)])),
        "per_attendee": test.normal + test.attendance * test.offset.map(rho),
    }
    big = test.attendance >= 15000
    manhattan = test.zone.isin(MANHATTAN)
    def mae(p, sel): return round(float(np.abs(np.asarray(p)[sel] - test.actual.to_numpy()[sel]).mean()), 2)
    table["holdout_mae_trips_per_hour"] = {
        "rows": {"all": int(len(test)), "15k_plus": int(big.sum()), "manhattan": int(manhattan.sum())},
        **{name: {"all": mae(p, np.ones(len(test), bool)), "15k_plus": mae(p, big.to_numpy()),
                  "manhattan": mae(p, manhattan.to_numpy())} for name, p in forms.items()}}
    quiet_test = data[(data.pickup_hour >= cutoff) & data.quiet]
    table["holdout_mae_quiet_hours_normal_model"] = round(float(np.abs(
        normal[data.index.get_indexer(quiet_test.index)] - quiet_test.total_trips).mean()), 2)
    table["fit_window_end"] = str(cutoff)
    uplift = table
    model.save(out_dir)
    (Path(out_dir) / "event_uplift.json").write_text(json.dumps(uplift, indent=1))
    print(json.dumps({k: uplift[k] for k in ("band_centres", "events_per_band", "extra_trips_per_hour",
                                             "holdout_mae_trips_per_hour", "holdout_mae_quiet_hours_normal_model")}, indent=1))
    return uplift


if __name__ == "__main__":
    main()
