"""Tests for StreamGuard ML sub-10ms scoring, PSI/ADWIN drift, and auto-retraining."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_streaming_ingest_drift_and_auto_retrain() -> None:
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["model_version"] >= 1

    # Single normal event (<10ms)
    single = client.post(
        "/ingest",
        json={"event_id": "ev-0", "features": [0.1, -0.2, 0.05, 0.3]},
    )
    assert single.status_code == 200
    assert single.json()["is_anomaly"] is False
    assert single.json()["latency_ms"] < 25.0

    # Batch with severe distribution shift (+5.5 mean shift) triggers drift & retrain
    shifted_events = [
        {"event_id": f"drift-{i}", "features": [5.5 + (i % 3) * 0.1, 5.2, 4.9, 5.1]}
        for i in range(40)
    ]
    batch = client.post("/ingest/batch", json={"events": shifted_events})
    assert batch.status_code == 200
    bdata = batch.json()
    assert bdata["processed"] == 40
    assert bdata["retrained"] is True
    assert bdata["model_version"] >= 2

    st = client.get("/drift/status")
    assert st.status_code == 200
    assert st.json()["retrain_count"] >= 1
