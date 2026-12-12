"""Reproducible benchmark for StreamGuard ML latency, drift detection, and retraining."""

from __future__ import annotations

import json
import sys
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.detector import OnlineAnomalyEngine  # noqa: E402
from app.schemas import EventRecord  # noqa: E402


def main() -> None:
    engine = OnlineAnomalyEngine()
    rng = np.random.default_rng(7)
    latencies: list[float] = []
    drift_triggered_at: int | None = None

    tracemalloc.start()
    # 200 normal-regime events + 200 shifted-regime events
    for i in range(400):
        loc = 0.0 if i < 200 else 4.5
        feats = rng.normal(loc=loc, scale=0.8, size=4).tolist()
        pred = engine.score_event(EventRecord(event_id=f"bench-{i}", features=feats))
        latencies.append(pred.latency_ms)
        if pred.drift_detected and drift_triggered_at is None:
            drift_triggered_at = i
            engine.retrain_on_window()

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    lat_sorted = sorted(latencies)
    payload = {
        "events_evaluated": len(latencies),
        "p50_latency_ms": round(lat_sorted[len(lat_sorted) // 2], 3),
        "p95_latency_ms": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 3),
        "drift_triggered_at_event": drift_triggered_at,
        "retrain_count": engine.retrain_count,
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 3),
    }

    out_dir = ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
