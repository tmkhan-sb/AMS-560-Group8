import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb


class DemandPredictor:
    def __init__(self):
        params = dict(
            objective="reg:quantileerror",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            enable_categorical=True,
            random_state=42,
        )
        self.model_lower = xgb.XGBRegressor(quantile_alpha=0.10, **params)
        self.model_median = xgb.XGBRegressor(quantile_alpha=0.50, **params)
        self.model_upper = xgb.XGBRegressor(quantile_alpha=0.90, **params)

        self.features = [
            "pickup_location_id",
            "expected_attendance",
            "event_lag_1h",
            "event_lag_2h",
            "event_lead_1h",
            "event_lead_2h",
            "has_event",
            "hour_of_day",
            "day_of_week",
            "is_weekend",
        ]
        self.unique_zones = []

    def train_models(self, training_data):
        """Trains on the first 80% of the available window, leaving the last 20% for testing."""
        sorted_data = training_data.copy()
        sorted_data["pickup_hour"] = pd.to_datetime(sorted_data["pickup_hour"])
        sorted_data = sorted_data.sort_values("pickup_hour")

        self.unique_zones = [int(z) for z in sorted(sorted_data["pickup_location_id"].unique())]
        sorted_data["pickup_location_id"] = pd.Categorical(
            sorted_data["pickup_location_id"], categories=self.unique_zones
        )

        cutoff_time = sorted_data["pickup_hour"].quantile(0.80)
        train_df = sorted_data[sorted_data["pickup_hour"] < cutoff_time]

        X_train = train_df[self.features]
        y_train = train_df["total_trips"]

        # Upweight event and surrounding hours so XGBoost learns the surge signal
        is_event_window = (
            (train_df["has_event"] == 1)
            | (train_df["event_lag_1h"] > 0)
            | (train_df["event_lead_1h"] > 0)
        )
        weights = np.where(is_event_window, 10.0, 1.0)

        print(f"Training on {len(train_df):,} rows before {cutoff_time}...")
        self.model_lower.fit(X_train, y_train, sample_weight=weights)
        self.model_median.fit(X_train, y_train, sample_weight=weights)
        self.model_upper.fit(X_train, y_train, sample_weight=weights)
        print("Training Complete.")

    def save_models(self, model_dir="saved_models"):
        """Saves the three quantile models and zone metadata to disk."""
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self.model_lower.save_model(out_dir / "model_lower.json")
        self.model_median.save_model(out_dir / "model_median.json")
        self.model_upper.save_model(out_dir / "model_upper.json")

        with open(out_dir / "metadata.json", "w") as f:
            json.dump({"unique_zones": self.unique_zones}, f)

        print(f"Models saved to {out_dir}/")

    def load_models(self, model_dir="saved_models"):
        """Loads previously trained models and zone metadata from disk."""
        in_dir = Path(model_dir)

        self.model_lower.load_model(in_dir / "model_lower.json")
        self.model_median.load_model(in_dir / "model_median.json")
        self.model_upper.load_model(in_dir / "model_upper.json")

        with open(in_dir / "metadata.json", "r") as f:
            self.unique_zones = json.load(f)["unique_zones"]

        print(f"Loaded pre-trained models from {in_dir}/")

    def load_or_train(self, data_path="training_data.csv", model_dir="saved_models"):
        """Loads saved models if available; otherwise trains from CSV and saves them."""
        meta_file = Path(model_dir) / "metadata.json"
        if meta_file.exists():
            self.load_models(model_dir)
        else:
            df = pd.read_csv(data_path)
            self.train_models(df)
            self.save_models(model_dir)

    def predict_demand_by_zones(self, target_time, event_state=None):
        """Outputs lower, median, and upper demand bounds for all NYC taxi zones."""
        target_time = pd.to_datetime(target_time)

        inference_df = pd.DataFrame({
            "pickup_location_id": pd.Categorical(self.unique_zones, categories=self.unique_zones)
        })

        inference_df["hour_of_day"] = target_time.hour
        inference_df["day_of_week"] = target_time.dayofweek
        inference_df["is_weekend"] = 1 if target_time.dayofweek in [5, 6] else 0

        inference_df["expected_attendance"] = 0
        inference_df["event_lag_1h"] = 0
        inference_df["event_lag_2h"] = 0
        inference_df["event_lead_1h"] = 0
        inference_df["event_lead_2h"] = 0
        inference_df["has_event"] = 0

        if event_state:
            zone_mask = inference_df["pickup_location_id"] == event_state.get("location_id")
            inference_df.loc[zone_mask, "expected_attendance"] = event_state.get("expected_attendance", 0)
            inference_df.loc[zone_mask, "has_event"] = 1 if event_state.get("expected_attendance", 0) > 0 else 0
            inference_df.loc[zone_mask, "event_lag_1h"] = event_state.get("lag_1h", 0)
            inference_df.loc[zone_mask, "event_lag_2h"] = event_state.get("lag_2h", 0)
            inference_df.loc[zone_mask, "event_lead_1h"] = event_state.get("lead_1h", 0)
            inference_df.loc[zone_mask, "event_lead_2h"] = event_state.get("lead_2h", 0)

        X_predict = inference_df[self.features]

        inference_df["predicted_demand_lower"] = self.model_lower.predict(X_predict)
        inference_df["predicted_demand_median"] = self.model_median.predict(X_predict)
        inference_df["predicted_demand_upper"] = self.model_upper.predict(X_predict)

        for col in ["predicted_demand_lower", "predicted_demand_median", "predicted_demand_upper"]:
            inference_df[col] = inference_df[col].clip(lower=0)

        inference_df["predicted_demand_lower"] = np.minimum(
            inference_df["predicted_demand_lower"], inference_df["predicted_demand_median"]
        )
        inference_df["predicted_demand_upper"] = np.maximum(
            inference_df["predicted_demand_upper"], inference_df["predicted_demand_median"]
        )

        return inference_df[
            [
                "pickup_location_id",
                "predicted_demand_lower",
                "predicted_demand_median",
                "predicted_demand_upper",
            ]
        ]


if __name__ == "__main__":
    # Running this file directly trains and saves the models to saved_models/
    predictor = DemandPredictor()
    predictor.load_or_train(data_path="training_data.csv", model_dir="saved_models")

    sample = predictor.predict_demand_by_zones(
        target_time="2026-09-25 18:00:00",
        event_state={"location_id": 142, "expected_attendance": 1500},
    )
    print(sample[sample["pickup_location_id"] == 142])
