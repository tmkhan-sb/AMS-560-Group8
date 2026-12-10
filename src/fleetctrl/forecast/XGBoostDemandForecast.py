"""FleetPy adapter for the event-aware XGBoost demand model (Demand_Predictor).

Departures: the model predicts pickups per TLC zone per clock hour. A query
interval [t0, t1] is integrated hour by hour, so a forecast spanning an event's
end sees the surge in the right hour (rather than a constant rate).
Predictions depend only on the calendar and the scheduled event table, so each
hour is inferred once and cached for the whole run; set_events() clears it.

Destinations: the model has none. P(d | o) is estimated from every request
observed so far (causal, never future demand), smoothed toward the overall
observed destination share with weight op_forecast_dest_smoothing, and uniform
before anything is observed. OD counts = departures(o) * P(d | o). Arrivals mean
destination trip counts, not completion-time estimates.

Time: sim_time is seconds after midnight of op_forecast_start_date, matching
FleetPy's start_time/end_time. Zones: FleetPy zone IDs are translated with the
taxi_zone column of general_information.csv; every active zone needs one.
Scale: the model counts all yellow-taxi pickups, so set op_forecast_scale to the
demand sample fraction of the request file (e.g. 0.05 for a 5% sample).
op_forecast_event_scale (default: op_forecast_scale) scales only the event part
when the model has an event table; match it to add_event_riders.py --event-scale.

Event demand model (op_forecast_event_model):
  uplift      (default) the fitted event uplift of the model (extra trips per hour from one hour before the
              event's start to four hours after), keyed on the start hour.
  taxi_share  a fixed share of attendees take a taxi when the event ends (team heuristic):
              riders = expected_attendance x op_forecast_event_taxi_share (default 0.5) x op_forecast_event_scale,
              departing from the event's zone, spread evenly over op_forecast_event_departure_min minutes
              (default 60) after the end. End = start_time + op_forecast_event_duration_h (default 2.0, the
              controller's event_duration_h), unless the record has an end_time. The background stays the
              XGBoost prediction without events. Use the same rule for the injected riders
              (experiments/tools/add_event_riders.py --taxi-share).

Optional event CSV (op_forecast_events_path): start_time, location_id (TLC),
expected_attendance. Relative paths resolve against FleetPy's main directory.
Model directory (op_forecast_model_path): model_{lower,median,upper}.json and
metadata.json as written by XGBoostDemandModel.save or demand_predictor.py.
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from src.fleetctrl.forecast.ZoneForecastAdapter import ZoneForecastAdapter
from src.fleetctrl.forecast.xgboost_demand_model import XGBoostDemandModel, DemandFeatures, attendance_table


INPUT_PARAMETERS_XGBoostDemandForecast = {
    "doc": "Event-aware XGBoost quantile model of hourly pickups; destinations from observed OD shares.",
    "inherit": "ForecastZoneSystemBase",
    "input_parameters_mandatory": ["op_temporal_resolution", "op_forecast_model_path", "op_forecast_start_date"],
    "input_parameters_optional": ["op_forecast_quantile", "op_forecast_events_path", "op_forecast_scale",
                                  "op_forecast_event_scale", "op_forecast_event_model", "op_forecast_event_taxi_share",
                                  "op_forecast_event_duration_h", "op_forecast_event_departure_min",
                                  "op_forecast_dest_smoothing", "op_forecast_lookback", "op_forecast_seed"],
    "mandatory_modules": [], "optional_modules": [],
}

HOUR = 3600.0


class XGBoostDemandForecast(ZoneForecastAdapter):
    def __init__(self, zone_network_dir, scenario_parameters, dir_names, operator_attributes):
        self._options = operator_attributes
        super().__init__(zone_network_dir, scenario_parameters, dir_names, operator_attributes)
        if "op_forecast_start_date" not in operator_attributes:
            raise ValueError("XGBoostDemandForecast requires op_forecast_start_date (YYYY-MM-DD)")
        self.start_date = pd.Timestamp(operator_attributes["op_forecast_start_date"]).normalize()
        self.dest_smoothing = float(operator_attributes.get("op_forecast_dest_smoothing", 1.0))
        # Event riders may be scaled differently from the background sample (stress tests).
        event_scale = operator_attributes.get("op_forecast_event_scale")
        event_scale = self.output_scale if event_scale in (None, "") else float(event_scale)
        if not np.isfinite(event_scale) or event_scale < 0:
            raise ValueError("op_forecast_event_scale must be finite and nonnegative")
        if event_scale > 0 and self.output_scale == 0:
            raise ValueError("op_forecast_event_scale needs a positive op_forecast_scale")
        self.event_scale = event_scale
        self._event_ratio = event_scale / self.output_scale if self.output_scale > 0 else 0.0
        if not np.isfinite(self.dest_smoothing) or self.dest_smoothing < 0:
            raise ValueError("op_forecast_dest_smoothing must be finite and nonnegative")
        n = len(self.zone_ids)
        self.observed_od = np.zeros((n, n))
        self._hourly = {}
        self._counterfactual = {}
        self._dest_share = None
        self._attendance = {}
        self.event_model = str(operator_attributes.get("op_forecast_event_model") or "uplift").lower()
        if self.event_model not in ("uplift", "taxi_share"):
            raise ValueError("op_forecast_event_model must be 'uplift' or 'taxi_share'")
        self.taxi_share = float(operator_attributes.get("op_forecast_event_taxi_share", 0.5))
        self.event_duration = pd.Timedelta(hours=float(operator_attributes.get("op_forecast_event_duration_h", 2.0)))
        self.departure_window = 60.0 * float(operator_attributes.get("op_forecast_event_departure_min", 60.0))
        if not (0 <= self.taxi_share <= 1) or self.departure_window <= 0:
            raise ValueError("op_forecast_event_taxi_share must be in [0, 1] and the departure window positive")
        self._tlc_index = {}
        for i, tlc in enumerate(self.tlc_ids):
            self._tlc_index.setdefault(int(tlc), []).append(i)
        self._event_records = []
        events = operator_attributes.get("op_forecast_events_path")
        if events:
            path = Path(events)
            if not path.is_absolute():
                path = Path(dir_names["main"]) / path
            self.set_events(pd.read_csv(path))
        self.log_path = Path(dir_names["output"]) / "xgboost_forecast.csv" if dir_names.get("output") else None

    def _load_model(self, filename, dir_names):
        if not filename:
            raise ValueError("XGBoostDemandForecast requires op_forecast_model_path (trained model directory)")
        path = Path(filename)
        if not path.is_absolute():
            path = Path(dir_names["main"]) / path
        if self.general_info_df is None or "taxi_zone" not in self.general_info_df:
            raise ValueError("XGBoostDemandForecast requires general_information.csv with a taxi_zone column")
        crosswalk = {int(z): int(row.taxi_zone) for z, row in self.general_info_df.iterrows()}
        missing = [z for z in self.zone_ids if z not in crosswalk]
        if missing:
            raise ValueError(f"Zones {missing} have no taxi_zone in general_information.csv")
        self.tlc_ids = tuple(crosswalk[z] for z in self.zone_ids)
        model = XGBoostDemandModel.load(path, self._options.get("op_forecast_quantile", "median"))
        unknown = set(self.tlc_ids) - set(model.unique_zones)
        if unknown:
            raise ValueError(f"TLC zones {sorted(unknown)} were not in the model's training data")
        return model

    # ------------------------------------------------------------------ events
    def set_events(self, events):
        """Replace the event table (DataFrame or records: start_time, location_id,
        expected_attendance). Use this to feed an updated event belief mid-run."""
        self._event_records = self._share_records(events) if self.event_model == "taxi_share" else []
        self._attendance = {} if self.event_model == "taxi_share" else attendance_table(events)
        self._hourly.clear()

    def get_departure_forecasts_for_events(self, t0, t1, events):
        """Counterfactual departures over [t0, t1] if the event table were `events`
        (same format as set_events). Leaves the live event table and its cache
        untouched; used by EventAwareRepositioning for what-if demand."""
        if self.now is None:
            raise RuntimeError("Call time_trigger(as_of) before querying forecasts")
        if not np.isfinite([t0, t1]).all() or t0 < self.now or t1 < t0:
            raise ValueError("Expected a future interval t1 >= t0 >= as_of")
        records = self._share_records(events) if self.event_model == "taxi_share" else []
        attendance = {} if self.event_model == "taxi_share" else attendance_table(events)
        key = frozenset(attendance.items())
        cache = self._counterfactual
        total = np.zeros(len(self.zone_ids))
        start = t0
        while start < t1:
            hour_index = int(np.floor(start / HOUR))
            end = min(t1, (hour_index + 1) * HOUR)
            if (hour_index, key) not in cache:
                hour_start = self.start_date + pd.Timedelta(hours=hour_index)
                cache[(hour_index, key)] = self._predict_hour(hour_start, attendance)
                self.inference_count += 1
            total += cache[(hour_index, key)] * ((end - start) / HOUR)
            start = end
        total += self._share_departures(t0, t1, records)
        return dict(zip(self.zone_ids, map(float, total * self.output_scale)))

    # ------------------------------------------------------- taxi-share events
    def _share_records(self, events):
        """[(departure_start_s, tlc_zone, riders before output_scale)] for op_forecast_event_model taxi_share."""
        frame = pd.DataFrame(events)
        if frame.empty:
            return []
        missing = {"start_time", "location_id", "expected_attendance"} - set(frame.columns)
        if missing:
            raise ValueError(f"Event table lacks columns {sorted(missing)}")
        out = []
        for _, row in frame.iterrows():
            attendance = float(row["expected_attendance"])
            if not np.isfinite(attendance) or attendance < 0:
                raise ValueError("Event attendance must be finite and nonnegative")
            end = (pd.Timestamp(row["end_time"]) if "end_time" in frame.columns and pd.notna(row.get("end_time"))
                   else pd.Timestamp(row["start_time"]) + self.event_duration)
            out.append(((end - self.start_date).total_seconds(), int(row["location_id"]),
                        attendance * self.taxi_share * self._event_ratio))
        return out

    def _share_departures(self, t0, t1, records):
        """Event departures over [t0, t1] (before output_scale): each event's riders leave its zone evenly
        over the departure window after its end."""
        total = np.zeros(len(self.zone_ids))
        for leave, tlc, riders in records:
            overlap = max(0.0, min(t1, leave + self.departure_window) - max(t0, leave))
            zones = self._tlc_index.get(tlc)
            if overlap > 0 and zones:
                total[zones] += riders * overlap / self.departure_window / len(zones)
        return total

    # ----------------------------------------------------------- observations
    def register_new_request(self, sim_time, plan_request):
        super().register_new_request(sim_time, plan_request)
        _, origin, destination = self.history[-1]
        self.observed_od[self.zone_index[origin], self.zone_index[destination]] += 1
        self._dest_share = None

    def time_trigger(self, sim_time):
        super().time_trigger(sim_time)
        self._dest_share = None

    # ---------------------------------------------------------------- forecast
    def _hour_pickups(self, hour_index):
        """Pickups per hour for every zone in clock hour hour_index (seconds // 3600)."""
        if hour_index not in self._hourly:
            hour_start = self.start_date + pd.Timedelta(hours=int(hour_index))
            prediction = self._predict_hour(hour_start, self._attendance)
            if prediction.shape != (len(self.zone_ids),):
                raise ValueError("Model must return one pickup rate per zone")
            self._hourly[hour_index] = prediction
            self.inference_count += 1
            if self.log_path:
                exists = self.log_path.exists()
                with self.log_path.open("a", newline="") as stream:
                    writer = csv.writer(stream)
                    if not exists:
                        writer.writerow(["as_of", "hour_start", "zone_id", "taxi_zone", "pickups_per_hour",
                                         "quantile", "event_attendance", "output_scale"])
                    for i, zone in enumerate(self.zone_ids):
                        writer.writerow([self.now, hour_start, zone, self.tlc_ids[i], prediction[i],
                                         self.model.quantile, self._attendance.get((hour_start, self.tlc_ids[i]), 0.0),
                                         self.output_scale])
        return self._hourly[hour_index]

    def _predict_hour(self, hour_start, attendance):
        """Pickups per hour before output_scale; the event part is reweighted so that
        after output_scale it is scaled by op_forecast_event_scale."""
        features = DemandFeatures(self.tlc_ids, hour_start, attendance)
        if hasattr(self.model, "predict_parts"):
            normal, extra = self.model.predict_parts(features)
            return normal + self._event_ratio * extra
        return self.model.predict(features)

    def _departures(self, t0, t1):
        total = np.zeros(len(self.zone_ids))
        start = t0
        while start < t1:
            hour_index = int(np.floor(start / HOUR))
            end = min(t1, (hour_index + 1) * HOUR)
            total += self._hour_pickups(hour_index) * ((end - start) / HOUR)
            start = end
        if self._event_records:
            total += self._share_departures(t0, t1, self._event_records)
        return total

    def _destination_shares(self):
        if self._dest_share is None:
            n = len(self.zone_ids)
            column_totals = self.observed_od.sum(axis=0)
            overall = column_totals / column_totals.sum() if column_totals.sum() > 0 else np.full(n, 1.0 / n)
            weighted = self.observed_od + self.dest_smoothing * overall
            rows = weighted.sum(axis=1, keepdims=True)
            # A row is zero only with no observations from that origin and zero smoothing.
            self._dest_share = np.where(rows > 0, weighted / np.where(rows > 0, rows, 1), overall)
        return self._dest_share

    def _counts(self, t0, t1, aggregation_level=None, scale=None):
        if aggregation_level is not None:
            raise NotImplementedError("Only configured zone-level forecasts are supported")
        if self.now is None:
            raise RuntimeError("Call time_trigger(as_of) before querying forecasts")
        multiplier = 1.0 if scale is None else float(scale)
        if (not np.isfinite([t0, t1, multiplier]).all() or t0 < self.now
                or t1 < t0 or multiplier < 0):
            raise ValueError("Expected a future interval t1 >= t0 >= as_of and nonnegative finite scale")
        departures = self._departures(t0, t1) * self.output_scale * multiplier
        result = departures[:, None] * self._destination_shares()
        self._validate_matrix(result)
        return result
