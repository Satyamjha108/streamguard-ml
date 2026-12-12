"""Concept & feature drift detectors (PSI + ADWIN sliding-window mean shift)."""

from __future__ import annotations

import math

import numpy as np


def compute_psi(baseline: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between baseline and current 1D arrays."""
    if len(baseline) < 5 or len(current) < 5:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.percentile(baseline, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Ensure strictly increasing bin edges when baseline is constant
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-6

    base_counts, _ = np.histogram(baseline, bins=edges)
    curr_counts, _ = np.histogram(current, bins=edges)

    base_pct = np.clip(base_counts / max(1, len(baseline)), 1e-4, 1.0)
    curr_pct = np.clip(curr_counts / max(1, len(current)), 1e-4, 1.0)

    psi = float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))
    return round(max(0.0, psi), 4)


def compute_adwin_shift(window: list[float], delta: float = 0.05) -> tuple[bool, float]:
    """ADWIN-inspired Hoeffding-bound mean-shift test between older and recent sub-windows."""
    n = len(window)
    if n < 24:
        return False, 0.0

    arr = np.asarray(window, dtype=np.float64)
    mid = n // 2
    left = arr[:mid]
    right = arr[mid:]

    mean_diff = abs(float(np.mean(right)) - float(np.mean(left)))
    std_scale = max(1e-3, float(np.std(arr)))
    norm_diff = mean_diff / std_scale

    m = 1.0 / (1.0 / len(left) + 1.0 / len(right))
    eps = math.sqrt((1.0 / (2.0 * m)) * math.log(4.0 / delta))
    return norm_diff > max(eps, 0.85), round(norm_diff, 4)
