"""Learned background demand plus an explicitly isolated Gaussian event oracle.

Only the event-only input is read ahead. Background pickups come from the saved
XGBoost model; background OD shares use observed background requests only.
Both components are restricted to the loaded simulation window. The built-in
XGBoost attendance/uplift pathway is disabled to prevent counting an event twice.
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from src.fleetctrl.forecast.XGBoostDemandForecast import XGBoostDemandForecast
from src.fleetctrl.forecast.gaussian_noise_model import GaussianNoiseModel

INPUT_PARAMETERS_XGBoostGaussianEventForecast = {
    'doc': __doc__, 'inherit': 'ForecastZoneSystemBase',
    'input_parameters_mandatory': ['op_temporal_resolution', 'op_forecast_model_path',
                                   'op_forecast_start_date', 'op_forecast_event_requests_path'],
    'input_parameters_optional': ['op_forecast_quantile', 'op_forecast_scale',
        'op_forecast_dest_smoothing', 'op_forecast_seed', 'op_forecast_noise_mean',
        'op_forecast_noise_std', 'op_forecast_noise_mode', 'op_forecast_event_oracle_scale'],
    'mandatory_modules': [], 'optional_modules': [],
}


class XGBoostGaussianEventForecast(XGBoostDemandForecast):
    def __init__(self, zone_network_dir, scenario_parameters, dir_names, operator_attributes):
        if operator_attributes.get('op_forecast_events_path'):
            raise ValueError('Hybrid uses event-only Gaussian; do not also supply XGBoost attendance')
        options = dict(operator_attributes, op_forecast_event_scale=0.0)
        super().__init__(zone_network_dir, scenario_parameters, dir_names, options)
        self.window_start = float(scenario_parameters.get('start_time', 0))
        self.window_end = float(scenario_parameters.get('end_time', 86400))
        step = float(scenario_parameters.get('time_step', 30))
        if step <= 0 or not np.isfinite(step) or self.window_end <= self.window_start:
            raise ValueError('Invalid simulation window/time step')
        path = Path(options['op_forecast_event_requests_path'])
        if not path.is_absolute():
            path = Path(dir_names['main']) / path
        events = pd.read_csv(path)
        required = {'request_id', 'rq_time', 'start', 'end'}
        if not required <= set(events) or events.request_id.duplicated().any():
            raise ValueError('Event-only requests need unique IDs and request_id/rq_time/start/end')
        self.event_ids = set(events.request_id)
        truth = []
        for row in events.itertuples():
            time = float(row.rq_time // step * step)
            origin = self.get_zone_from_pos((int(row.start), None, None))
            destination = self.get_zone_from_pos((int(row.end), None, None))
            if not np.isfinite(time) or origin not in self.zone_index or destination not in self.zone_index:
                raise ValueError('Event request must have finite time and mapped nodes')
            if self.window_start <= time < self.window_end and row.start != row.end:
                truth.append((time, self.zone_index[origin], self.zone_index[destination]))
        self.event_truth = tuple(sorted(truth))
        self.event_scale = float(options.get('op_forecast_event_oracle_scale', 1.0))
        if not np.isfinite(self.event_scale) or self.event_scale < 0:
            raise ValueError('Event oracle scale must be finite and nonnegative')
        self.event_model = GaussianNoiseModel(
            mean=options.get('op_forecast_noise_mean', 0),
            std=options.get('op_forecast_noise_std', .2),
            seed=options.get('op_forecast_seed', 0),
            mode=options.get('op_forecast_noise_mode', 'relative'))
        self.hybrid_cache = {}
        self.background_observations = 0
        self._observed_ids = set()
        output = dir_names.get('output')
        self.hybrid_log = Path(output) / 'hybrid_forecast.csv' if output else None
        self.observation_log = Path(output) / 'hybrid_background_observations.csv' if output else None

    def register_demand_ref(self, demand_ref):
        # Deliberately do not retain or inspect future_requests. Only the explicit
        # event-only artifact is an oracle input; the background remains learned.
        self.demand = None

    @staticmethod
    def _append(path, fields, rows):
        if path is None:
            return
        exists = path.exists()
        with path.open('a', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if not exists:
                writer.writeheader()
            writer.writerows(rows)

    def register_new_request(self, sim_time, plan_request):
        rid = plan_request.get_rid()
        if rid in self.event_ids:
            return
        if rid in self._observed_ids:
            raise ValueError('A background request must be registered only once')
        super().register_new_request(sim_time, plan_request)
        self._observed_ids.add(rid)
        self.background_observations += 1
        _, origin, destination = self.history[-1]
        self._append(self.observation_log,
                     ['sequence', 'sim_time', 'request_id', 'origin_zone', 'destination_zone'],
                     [dict(sequence=self.background_observations, sim_time=sim_time,
                           request_id=rid, origin_zone=origin, destination_zone=destination)])

    def time_trigger(self, sim_time):
        previous = self.now
        super().time_trigger(sim_time)
        if previous != sim_time:
            self.hybrid_cache.clear()

    def _counts(self, t0, t1, aggregation_level=None, scale=None):
        if aggregation_level is not None:
            raise NotImplementedError('Only configured zone-level forecasts are supported')
        if self.now is None:
            raise RuntimeError('Call time_trigger before querying forecasts')
        multiplier = 1.0 if scale is None else float(scale)
        if not np.isfinite([t0, t1, multiplier]).all() or t0 < self.now or t1 < t0 or multiplier < 0:
            raise ValueError('Expected t1 >= t0 >= as_of and finite nonnegative scale')
        key = (float(self.now), float(t0), float(t1), self.zone_ids)
        cache_key = (key, self.background_observations)
        if cache_key not in self.hybrid_cache:
            start, end = max(t0, self.window_start), min(t1, self.window_end)
            background = (super()._counts(start, end) if end > start
                          else np.zeros((len(self.zone_ids), len(self.zone_ids))))
            actual_event = np.zeros_like(background)
            for time, origin, destination in self.event_truth:
                if t0 <= time < t1:
                    actual_event[origin, destination] += 1
            # Same query key as the all-demand Gaussian benchmark: the event's
            # multiplicative errors are paired, including shared background OD cells.
            event = (self.event_model.predict(actual_event, key=key)
                     if t1 > t0 else actual_event.copy()) * self.event_scale
            total = background + event
            self._validate_matrix(total)
            self.hybrid_cache[cache_key] = total.copy()
            rows = []
            for i, zone in enumerate(self.zone_ids):
                rows.append(dict(as_of=self.now, t0=t0, t1=t1, zone_id=zone,
                    background_departures=float(background[i].sum()),
                    event_departures=float(event[i].sum()), departures=float(total[i].sum()),
                    background_destinations=float(background[:, i].sum()),
                    event_destinations=float(event[:, i].sum()), destinations=float(total[:, i].sum()),
                    event_actual_departures=float(actual_event[i].sum()),
                    event_actual_destinations=float(actual_event[:, i].sum()),
                    background_observations=self.background_observations,
                    background_scale=self.output_scale, event_scale=self.event_scale))
            self._append(self.hybrid_log, list(rows[0]) if rows else [], rows)
        return self.hybrid_cache[cache_key].copy() * multiplier
