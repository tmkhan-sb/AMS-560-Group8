"""Shared plumbing for our zone forecasters (formerly the non-model part of DummyZoneForecast).

Subclasses provide two methods:
  _load_model(filename, dir_names) -> model object (called once, at init)
  _counts(t0, t1, aggregation_level=None, scale=None) -> N x N expected OD counts over [t0, t1]

This class supplies zone indexing, the observed-request history, decision-time
handling, validation, and the query API FleetPy's repositioning modules call
(departure/arrival/OD forecasts and request samples). Arrivals mean destination
trip counts, not completion-time estimates or available vehicles. Sampling uses
a local RNG seeded by op_forecast_seed.
"""
import numpy as np

from src.fleetctrl.forecast.ForecastZoneSystemBase import ForecastZoneSystemBase


INPUT_PARAMETERS_ZoneForecastAdapter = {
    "doc": "Base for zone forecasters: history, decision times, validation and the forecast query API.",
    "inherit": "ForecastZoneSystemBase",
    "input_parameters_mandatory": ["op_temporal_resolution"],
    "input_parameters_optional": ["op_forecast_lookback", "op_forecast_scale",
                                  "op_forecast_model_path", "op_forecast_seed"],
    "mandatory_modules": [], "optional_modules": [],
}


class ZoneForecastAdapter(ForecastZoneSystemBase):
    def __init__(self, zone_network_dir, scenario_parameters, dir_names, operator_attributes):
        super().__init__(zone_network_dir, scenario_parameters, dir_names, operator_attributes)
        self.zone_ids = tuple(sorted(z for z in self.get_all_zones() if z >= 0))
        self.zone_index = {z: i for i, z in enumerate(self.zone_ids)}
        self.fc_temp_resolution = float(operator_attributes["op_temporal_resolution"])
        self.lookback = float(operator_attributes.get("op_forecast_lookback", self.fc_temp_resolution))
        self.output_scale = float(operator_attributes.get("op_forecast_scale", 1.0))
        if (not np.isfinite([self.fc_temp_resolution, self.lookback, self.output_scale]).all()
                or min(self.fc_temp_resolution, self.lookback) <= 0 or self.output_scale < 0):
            raise ValueError("Positive finite resolution/lookback and nonnegative finite forecast scale required")
        self.rng = np.random.default_rng(int(operator_attributes.get("op_forecast_seed", 0)))
        self.history = []
        self.now = None
        self.inference_count = 0
        # This is the only model loading point; no loading on each inference.
        self.model = self._load_model(operator_attributes.get("op_forecast_model_path"), dir_names)
        self.log_path = None

    def _load_model(self, filename, dir_names):
        raise NotImplementedError

    def _counts(self, t0, t1, aggregation_level=None, scale=None):
        raise NotImplementedError

    def _validate_matrix(self, matrix):
        if (matrix.shape != (len(self.zone_ids), len(self.zone_ids))
                or not np.isfinite(matrix).all() or (matrix < 0).any()):
            raise ValueError("Model must return finite nonnegative N x N OD counts")

    def register_new_request(self, sim_time, plan_request):
        origin = self.get_zone_from_pos(plan_request.get_o_stop_info()[0])
        destination = self.get_zone_from_pos(plan_request.get_d_stop_info()[0])
        if not np.isfinite(sim_time) or origin not in self.zone_index or destination not in self.zone_index:
            raise ValueError("Observed request must have finite time and mapped origin/destination")
        self.history.append((sim_time, origin, destination))

    def register_rejected_request(self, sim_time, plan_request):
        # Rejected demand was already observed in register_new_request. Do not
        # count it a second time or train only on requests which got served.
        pass

    def time_trigger(self, sim_time):
        if not np.isfinite(sim_time) or (self.now is not None and sim_time < self.now):
            raise ValueError("Forecast decision times must be finite and nondecreasing")
        if sim_time != self.now:
            self.history = [r for r in self.history if r[0] >= sim_time - self.lookback]
            self.now = sim_time

    def get_trip_departure_forecasts(self, t0, t1, aggregation_level=None, scale=None):
        counts = self._counts(t0, t1, aggregation_level, scale).sum(axis=1)
        return dict(zip(self.zone_ids, map(float, counts)))

    def get_trip_arrival_forecasts(self, t0, t1, aggregation_level=None, scale=None):
        counts = self._counts(t0, t1, aggregation_level, scale).sum(axis=0)
        return dict(zip(self.zone_ids, map(float, counts)))

    def get_trip_od_forecasts(self, t0, t1, aggregation_level=None, scale=None):
        counts = self._counts(t0, t1, aggregation_level, scale)
        return {o: {d: float(counts[i, j]) for j, d in enumerate(self.zone_ids)}
                for i, o in enumerate(self.zone_ids)}

    def draw_future_request_sample(self, t0, t1, request_attribute=None, attribute_value=None, scale=None):
        if request_attribute is not None or attribute_value is not None:
            raise NotImplementedError("Zone forecasters do not model request attributes")
        counts = self._counts(t0, t1, scale=scale)
        samples = []
        for i, origin in enumerate(self.zone_ids):
            for j, destination in enumerate(self.zone_ids):
                number = self.rng.poisson(counts[i, j])
                origins = self.get_all_nodes_in_zone(origin)
                destinations = self.get_all_nodes_in_zone(destination)
                for _ in range(number):
                    samples.append((float(self.rng.uniform(t0, t1)),
                                    (int(self.rng.choice(origins)), None, None),
                                    (int(self.rng.choice(destinations)), None, None)))
        return sorted(samples, key=lambda sample: sample[0])
