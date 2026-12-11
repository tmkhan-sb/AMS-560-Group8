"""Pure model interface: event-aware XGBoost quantile model of hourly pickups.

Ported from demand_predictor/demand_predictor.py. Three quantile regressors
(0.10, 0.50, 0.90) predict pickups per TLC zone per clock hour from calendar
features and scheduled event attendance. Training data comes from
demand_predictor/data_pipeline.py (training_data.csv).

With event_uplift.json in the model directory (demand_predictor/fit_event_uplift.py),
prediction is the normal-day model plus extra trips per hour that depend on the
event's attendance and the hours since its start hour, at the event's zone only.

predict(features) returns a nonnegative finite vector of expected PICKUPS PER
HOUR, one entry per features.tlc_zone_ids. The model does not predict
destinations or trip times; the adapter supplies those. Event features use only
the scheduled event table, never observed future demand.

Event features match the training pipeline: for zone z and hour h,
expected_attendance = sum of attendance of events starting in hour h in zone z,
event_lag_kh = attendance(z, h - k), event_lead_kh = attendance(z, h + k),
has_event = expected_attendance > 0.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["pickup_location_id", "expected_attendance", "event_lag_1h", "event_lag_2h",
            "event_lead_1h", "event_lead_2h", "has_event", "hour_of_day", "day_of_week", "is_weekend"]
QUANTILES = {"lower": 0.10, "median": 0.50, "upper": 0.90}
MODEL_FILES = {"lower": "model_lower.json", "median": "model_median.json", "upper": "model_upper.json"}


@dataclass(frozen=True)
class DemandFeatures:
    tlc_zone_ids: tuple
    hour_start: pd.Timestamp
    # {(hour_start Timestamp, tlc_zone): summed attendance}; empty means no events
    attendance: dict = field(default_factory=dict)


def attendance_table(events):
    """Turn events (DataFrame or records with start_time, location_id,
    expected_attendance) into {(hour_start, tlc_zone): attendance}."""
    events = pd.DataFrame(events)
    if events.empty:
        return {}
    missing = {"start_time", "location_id", "expected_attendance"} - set(events.columns)
    if missing:
        raise ValueError(f"Event table lacks columns {sorted(missing)}")
    hours = pd.to_datetime(events["start_time"]).dt.floor("h")
    attendance = pd.to_numeric(events["expected_attendance"], errors="raise").astype(float)
    if not np.isfinite(attendance).all() or (attendance < 0).any():
        raise ValueError("Event attendance must be finite and nonnegative")
    grouped = attendance.groupby([hours, events["location_id"].astype(int)]).sum()
    return {(hour, int(zone)): float(value) for (hour, zone), value in grouped.items()}


class XGBoostDemandModel:
    def __init__(self, quantile="median"):
        if quantile not in QUANTILES:
            raise ValueError("Forecast quantile must be lower, median or upper")
        self.quantile = quantile
        self.models = {}
        self.unique_zones = []
        self.uplift = None  # event_uplift.json from fit_event_uplift.py, if present

    # ------------------------------------------------------------------ training
    @staticmethod
    def _new_regressor(alpha, n_estimators=300, learning_rate=0.05):
        import xgboost as xgb  # imported lazily so other forecasters need no xgboost
        return xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=alpha, n_estimators=n_estimators,
                                learning_rate=learning_rate, max_depth=6, enable_categorical=True, random_state=42)

    def train(self, training_data, train_fraction=0.80, n_estimators=300, learning_rate=0.05, event_weight=10.0):
        """Fit all three quantiles on the first train_fraction of the time window.
        Event and adjacent hours are upweighted event_weight times (defaults are
        demand_predictor.py's settings; fit_event_uplift.py uses 1000 x 0.1, weight 1)."""
        data = training_data.copy()
        data["pickup_hour"] = pd.to_datetime(data["pickup_hour"])
        data = data.sort_values("pickup_hour")
        self.unique_zones = [int(z) for z in sorted(data["pickup_location_id"].unique())]
        data["pickup_location_id"] = pd.Categorical(data["pickup_location_id"], categories=self.unique_zones)
        train = data[data["pickup_hour"] < data["pickup_hour"].quantile(train_fraction)]
        weights = np.where((train["has_event"] == 1) | (train["event_lag_1h"] > 0)
                           | (train["event_lead_1h"] > 0), float(event_weight), 1.0)
        for name, alpha in QUANTILES.items():
            self.models[name] = self._new_regressor(alpha, n_estimators, learning_rate)
            self.models[name].fit(train[FEATURES], train["total_trips"], sample_weight=weights)
        return self

    def save(self, model_dir):
        out = Path(model_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, filename in MODEL_FILES.items():
            self.models[name].save_model(out / filename)
        (out / "metadata.json").write_text(json.dumps({"unique_zones": self.unique_zones}))

    @classmethod
    def load(cls, model_dir, quantile="median"):
        """Load only the requested quantile; this is the single loading point."""
        model_dir = Path(model_dir)
        model = cls(quantile)
        model.unique_zones = [int(z) for z in json.loads((model_dir / "metadata.json").read_text())["unique_zones"]]
        regressor = cls._new_regressor(QUANTILES[quantile])
        regressor.load_model(model_dir / MODEL_FILES[quantile])
        model.models[quantile] = regressor
        uplift_file = model_dir / "event_uplift.json"
        model.uplift = json.loads(uplift_file.read_text()) if uplift_file.exists() else None
        return model

    # ----------------------------------------------------------------- inference
    def frame(self, features):
        """Build the model input rows for one hour, in features.tlc_zone_ids order."""
        unknown = set(features.tlc_zone_ids) - set(self.unique_zones)
        if unknown:
            raise ValueError(f"TLC zones {sorted(unknown)} were not in the model's training data")
        hour = pd.Timestamp(features.hour_start).floor("h")
        att = features.attendance

        def lagged(zone, k):
            return att.get((hour + pd.Timedelta(hours=k), zone), 0.0)

        zones = list(features.tlc_zone_ids)
        df = pd.DataFrame({
            "pickup_location_id": pd.Categorical(zones, categories=self.unique_zones),
            "expected_attendance": [lagged(z, 0) for z in zones],
            "event_lag_1h": [lagged(z, -1) for z in zones],
            "event_lag_2h": [lagged(z, -2) for z in zones],
            "event_lead_1h": [lagged(z, 1) for z in zones],
            "event_lead_2h": [lagged(z, 2) for z in zones],
        })
        df["has_event"] = (df["expected_attendance"] > 0).astype(int)
        df["hour_of_day"] = hour.hour
        df["day_of_week"] = hour.dayofweek
        df["is_weekend"] = int(hour.dayofweek in (5, 6))
        return df[FEATURES]

    def predict(self, features):
        normal, extra = self.predict_parts(features)
        return normal + extra

    def predict_parts(self, features):
        """(normal, event extra) pickups per hour. Without an event table the single
        model's prediction is returned as `normal` and `extra` is zero."""
        if self.uplift is None:  # single model with event features (demand_predictor.py)
            normal = np.asarray(self.models[self.quantile].predict(self.frame(features)), dtype=float)
            extra = np.zeros(len(normal))
        else:  # normal-day model with no events, plus extra trips from each event
            quiet = DemandFeatures(features.tlc_zone_ids, features.hour_start, {})
            normal = np.asarray(self.models[self.quantile].predict(self.frame(quiet)), dtype=float)
            extra = self.event_extra(features)
        if not (np.isfinite(normal).all() and np.isfinite(extra).all()):
            raise ValueError("XGBoost model returned nonfinite demand")
        return np.maximum(normal, 0.0), np.maximum(extra, 0.0)

    def event_extra(self, features):
        """Extra pickups per hour per zone, summed over every event whose start hour
        is within the fitted offsets of features.hour_start."""
        hour = pd.Timestamp(features.hour_start).floor("h")
        index = {z: i for i, z in enumerate(features.tlc_zone_ids)}
        out = np.zeros(len(index))
        for (start, zone), attendance in features.attendance.items():
            if zone in index:
                offset = int((hour - pd.Timestamp(start)) / pd.Timedelta(hours=1))
                out[index[zone]] += extra_trips(self.uplift, attendance, offset)
        return out


def extra_trips(table, attendance, offset):
    """Extra pickups per hour from one event `offset` hours after its start hour,
    interpolated in log attendance between band centres (constant beyond the ends)."""
    if table.get("kind") != "additive_trips_per_hour":
        raise ValueError("event_uplift.json must be an additive table from fit_event_uplift.py")
    key = str(int(offset))
    if attendance <= 0 or key not in table["extra_trips_per_hour"]:
        return 0.0
    return float(np.interp(np.log(attendance), np.log(table["band_centres"]), table["extra_trips_per_hour"][key]))
