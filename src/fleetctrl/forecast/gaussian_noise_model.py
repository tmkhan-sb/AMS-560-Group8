"""Seeded oracle error model for controlled forecasting experiments.

This model consumes actual FUTURE OD counts, not past observations. It is not an
operational predictor. Relative mode: max(0, actual * (1 + Normal(mean, std))).
Absolute mode: max(0, actual + Normal(mean, std)), in request-count units per OD
cell per query interval. Clipping introduces upward bias, especially near zero.
Counts remain fractional. Noise is independent per directed OD cell.
"""
import hashlib
import json
import numpy as np


class GaussianNoiseModel:
    def __init__(self, mean=0.0, std=0.2, seed=0, mode="relative"):
        self.mean, self.std = float(mean), float(std)
        if not np.isfinite([self.mean, self.std]).all() or self.std < 0:
            raise ValueError("Noise mean must be finite and noise std finite and nonnegative")
        if isinstance(seed, bool) or int(seed) != seed or seed < 0:
            raise ValueError("Noise seed must be a nonnegative integer")
        if mode not in ("relative", "absolute"):
            raise ValueError("Noise mode must be relative or absolute")
        self.seed, self.mode = int(seed), mode

    def predict(self, actual_od_counts, *, key):
        """Return noisy counts. Stable key makes draws independent of call order.

        key identifies (decision time, interval start, interval end, zone order).
        The input is copied, and NumPy's global RNG is never used.
        """
        actual = np.asarray(actual_od_counts, dtype=float)
        if actual.ndim != 2 or actual.shape[0] != actual.shape[1] or not np.isfinite(actual).all() or (actual < 0).any():
            raise ValueError("Actual demand must be a finite nonnegative square OD matrix")
        digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).digest()
        entropy = [self.seed, *np.frombuffer(digest, dtype="<u4").tolist()]
        rng = np.random.default_rng(np.random.SeedSequence(entropy))
        noise = rng.normal(self.mean, self.std, actual.shape)
        with np.errstate(over="ignore", invalid="ignore"):
            prediction = actual * (1.0 + noise) if self.mode == "relative" else actual + noise
        if not np.isfinite(prediction).all():
            raise ValueError("Noise parameters produced nonfinite predictions")
        return np.maximum(prediction, 0)
