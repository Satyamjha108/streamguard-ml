"""Online streaming anomaly detection engine with automated drift-triggered retraining."""

from __future__ import annotations

import asyncio
import os
import time
from collections import deque

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from app.drift import compute_adwin_shift, compute_psi
from app.schemas import EventRecord, PredictionOut


class OnlineAnomalyEngine:
    """Sub-10ms streaming anomaly scorer with PSI + ADWIN drift monitoring."""

    def __init__(self, n_features: int = 4, window_size: int = 120) -> None:
        self.n_features = n_features
        self.window_size = window_size
        self.model_version = 1
        self.retrain_count = 0
        self.events_processed = 0
        self.stream_backend = "redis-streams" if os.getenv("REDIS_URL") else "asyncio-queue"
        self.async_queue: asyncio.Queue[list[float]] = asyncio.Queue(maxsize=2000)

        self._scaler = StandardScaler()
        self._clf = SGDClassifier(loss="log_loss", random_state=42)
        self._baseline_x, self._baseline_y = self._generate_baseline(n_samples=240)
        self._scaler.fit(self._baseline_x)
        self._clf.partial_fit(
            self._scaler.transform(self._baseline_x),
            self._baseline_y,
            classes=np.array([0, 1]),
        )

        self._baseline_f0 = self._baseline_x[:, 0].copy()
        self._live_f0: deque[float] = deque(maxlen=window_size)
        self._live_scores: deque[float] = deque(maxlen=window_size)
        self._live_features: deque[list[float]] = deque(maxlen=window_size)
        self._last_psi = 0.0
        self._last_adwin = 0.0
        self._drift_detected = False

    def _generate_baseline(self, n_samples: int = 240) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(42)
        n_norm = int(n_samples * 0.85)
        n_anom = n_samples - n_norm
        normal = rng.normal(loc=0.0, scale=1.0, size=(n_norm, self.n_features))
        anomalies = rng.normal(loc=3.2, scale=1.1, size=(n_anom, self.n_features))
        x = np.vstack([normal, anomalies])
        y = np.array([0] * n_norm + [1] * n_anom)
        return x, y

    def _fit_vector(self, features: list[float]) -> np.ndarray:
        arr = np.asarray(features[: self.n_features], dtype=np.float64)
        if len(arr) < self.n_features:
            arr = np.pad(arr, (0, self.n_features - len(arr)))
        return arr

    def score_event(self, event: EventRecord) -> PredictionOut:
        t0 = time.perf_counter()
        vec = self._fit_vector(event.features)
        x_scaled = self._scaler.transform(vec.reshape(1, -1))
        prob = float(self._clf.predict_proba(x_scaled)[0, 1])
        is_anom = prob >= 0.55

        self._live_f0.append(float(vec[0]))
        self._live_scores.append(prob)
        self._live_features.append(vec.tolist())
        self.events_processed += 1

        if event.label is not None:
            self._clf.partial_fit(x_scaled, np.array([event.label]))

        self.evaluate_drift()
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        return PredictionOut(
            event_id=event.event_id,
            is_anomaly=is_anom,
            anomaly_score=round(prob, 4),
            latency_ms=latency_ms,
            model_version=self.model_version,
            drift_detected=self._drift_detected,
        )

    def evaluate_drift(self) -> bool:
        if len(self._live_f0) < 20:
            self._drift_detected = False
            return False

        self._last_psi = compute_psi(
            self._baseline_f0, np.asarray(self._live_f0, dtype=np.float64)
        )
        adwin_flag, self._last_adwin = compute_adwin_shift(list(self._live_scores))
        self._drift_detected = (self._last_psi >= 0.25) or adwin_flag
        return self._drift_detected

    def retrain_on_window(self) -> tuple[bool, int, float]:
        t0 = time.perf_counter()
        if len(self._live_features) < 20:
            return False, 0, round((time.perf_counter() - t0) * 1000, 3)

        x_live = np.asarray(self._live_features, dtype=np.float64)
        # Pseudo-label upper tail of live window as anomalies under the new regime
        norms = np.linalg.norm(x_live - np.median(x_live, axis=0), axis=1)
        thresh = float(np.percentile(norms, 85))
        y_live = (norms >= thresh).astype(int)
        if len(np.unique(y_live)) < 2:
            y_live[-1] = 1 - y_live[0]

        self._scaler.fit(x_live)
        self._clf = SGDClassifier(loss="log_loss", random_state=42)
        self._clf.fit(self._scaler.transform(x_live), y_live)

        self._baseline_f0 = x_live[:, 0].copy()
        self._live_f0.clear()
        self._live_scores.clear()
        self._drift_detected = False
        self._last_psi = 0.0
        self._last_adwin = 0.0
        self.model_version += 1
        self.retrain_count += 1

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
        return True, len(x_live), elapsed_ms

    def drift_status(self) -> dict[str, object]:
        return {
            "window_size": len(self._live_f0),
            "psi": self._last_psi,
            "adwin_shift": self._last_adwin,
            "drift_detected": self._drift_detected,
            "retrain_count": self.retrain_count,
            "model_version": self.model_version,
        }
