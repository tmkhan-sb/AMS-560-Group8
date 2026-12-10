"""Oracle FleetPy adapter: exact loaded future demand plus reproducible noise.

Snapshot the loaded request stream once before simulation consumes it. Cache
each (decision time, t0, t1) prediction; the model's keyed RNG makes query order
irrelevant. Inherit marginal/OD/sample APIs from ZoneForecastAdapter. Destination
counts are destinations of requests in the interval, not timed drop-off counts.
The truth covers the loaded simulation request window, not the whole raw day.
"""
import csv
from pathlib import Path
import numpy as np

from src.fleetctrl.forecast.ZoneForecastAdapter import ZoneForecastAdapter
from src.fleetctrl.forecast.gaussian_noise_model import GaussianNoiseModel


INPUT_PARAMETERS_GaussianNoiseForecast = {
    "doc": "Oracle experiment: actual future OD demand plus seeded relative or absolute Gaussian noise.",
    "inherit": "ForecastZoneSystemBase",
    "input_parameters_mandatory": ["op_temporal_resolution"],
    "input_parameters_optional": ["op_forecast_scale", "op_forecast_seed", "op_forecast_noise_mean",
                                  "op_forecast_noise_std", "op_forecast_noise_mode"],
    "mandatory_modules": [], "optional_modules": [],
}


class GaussianNoiseForecast(ZoneForecastAdapter):
    def __init__(self, zone_network_dir, scenario_parameters, dir_names, operator_attributes):
        self._options = operator_attributes
        super().__init__(zone_network_dir, scenario_parameters, dir_names, operator_attributes)
        self._truth = None
        self._cache = {}
        self.log_path = Path(dir_names["output"]) / "gaussian_forecast.csv" if dir_names.get("output") else None

    def _load_model(self, filename, dir_names):
        if filename:
            raise ValueError("GaussianNoiseForecast uses actual demand, not a prior/model artifact")
        return GaussianNoiseModel(mean=self._options.get("op_forecast_noise_mean", 0.0),
                                  std=self._options.get("op_forecast_noise_std", 0.2),
                                  seed=self._options.get("op_forecast_seed", 0),
                                  mode=self._options.get("op_forecast_noise_mode", "relative"))

    def register_demand_ref(self, demand_ref):
        if self._truth is not None:
            raise RuntimeError("Oracle demand must be registered once, before requests are consumed")
        super().register_demand_ref(demand_ref)
        truth = []
        for time, requests in demand_ref.future_requests.items():
            for request in requests.values():
                origin = self.get_zone_from_pos(request.o_pos)
                destination = self.get_zone_from_pos(request.d_pos)
                if not np.isfinite(time) or origin not in self.zone_index or destination not in self.zone_index:
                    raise ValueError("Oracle request must have finite time and mapped origin/destination")
                truth.append((float(time), self.zone_index[origin], self.zone_index[destination]))
        self._truth = tuple(sorted(truth))

    def register_new_request(self, sim_time, plan_request):
        # Truth was snapshotted; arrivals and rejected requests must not add it again.
        pass

    def time_trigger(self, sim_time):
        previous = self.now
        super().time_trigger(sim_time)
        if sim_time != previous:
            self._cache.clear()

    def _counts(self, t0, t1, aggregation_level=None, scale=None):
        if aggregation_level is not None:
            raise NotImplementedError("Only configured zone-level forecasts are supported")
        if self.now is None or self._truth is None:
            raise RuntimeError("Register demand and call time_trigger before querying oracle forecasts")
        multiplier = 1.0 if scale is None else float(scale)
        if (not np.isfinite([t0, t1, multiplier]).all() or t0 < self.now or t1 < t0 or multiplier < 0):
            raise ValueError("Expected t1 >= t0 >= as_of and finite nonnegative scale")
        key = (float(self.now), float(t0), float(t1), self.zone_ids)
        if key not in self._cache:
            actual = np.zeros((len(self.zone_ids), len(self.zone_ids)))
            for time, origin, destination in self._truth:
                if t0 <= time < t1:
                    actual[origin, destination] += 1
            # An empty interval is always zero, even with absolute noise.
            prediction = (self.model.predict(actual, key=key) if t1 > t0 else actual.copy()) * self.output_scale
            self._validate_matrix(prediction)
            self._cache[key] = prediction.copy()
            self.inference_count += 1
            if self.log_path:
                exists = self.log_path.exists()
                with self.log_path.open("a", newline="") as stream:
                    writer = csv.writer(stream)
                    if not exists:
                        writer.writerow(["as_of", "t0", "t1", "zone_id", "actual_departures", "departures",
                                         "actual_destinations", "destinations", "noise_mean", "noise_std",
                                         "noise_mode", "noise_seed", "output_scale"])
                    for i, zone in enumerate(self.zone_ids):
                        writer.writerow([self.now, t0, t1, zone, actual[i].sum(), prediction[i].sum(),
                                         actual[:, i].sum(), prediction[:, i].sum(), self.model.mean,
                                         self.model.std, self.model.mode, self.model.seed, self.output_scale])
        result = self._cache[key] * multiplier
        self._validate_matrix(result)
        return result
