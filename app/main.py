"""FastAPI entrypoint for StreamGuard ML."""

from __future__ import annotations

from fastapi import FastAPI

from app.detector import OnlineAnomalyEngine
from app.production_middleware import install_production_middleware
from app.schemas import (
    DriftStatusResponse,
    EventRecord,
    IngestBatchRequest,
    IngestBatchResponse,
    PredictionOut,
    RetrainResponse,
)

app = FastAPI(
    title="StreamGuard ML",
    version="0.1.0",
    description="Real-time streaming anomaly detection and PSI/ADWIN concept drift engine.",
)
install_production_middleware(app, service_name="streamguard-ml")

_engine = OnlineAnomalyEngine()


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "backend": _engine.stream_backend,
        "model_version": _engine.model_version,
        "events_processed": _engine.events_processed,
    }


@app.post("/ingest", response_model=PredictionOut)
def ingest_event(event: EventRecord) -> PredictionOut:
    return _engine.score_event(event)


@app.post("/ingest/batch", response_model=IngestBatchResponse)
def ingest_batch(payload: IngestBatchRequest) -> IngestBatchResponse:
    preds = [_engine.score_event(ev) for ev in payload.events]
    retrained = False
    if _engine.evaluate_drift():
        retrained, _, _ = _engine.retrain_on_window()

    anomalies = sum(1 for p in preds if p.is_anomaly)
    avg_lat = round(sum(p.latency_ms for p in preds) / len(preds), 3)
    return IngestBatchResponse(
        processed=len(preds),
        anomalies_detected=anomalies,
        avg_latency_ms=avg_lat,
        drift_detected=_engine.drift_status()["drift_detected"],  # type: ignore[arg-type]
        retrained=retrained,
        model_version=_engine.model_version,
        predictions=preds,
    )


@app.get("/drift/status", response_model=DriftStatusResponse)
def drift_status() -> DriftStatusResponse:
    st = _engine.drift_status()
    return DriftStatusResponse(**st)  # type: ignore[arg-type]


@app.post("/retrain", response_model=RetrainResponse)
def retrain() -> RetrainResponse:
    ok, samples, lat_ms = _engine.retrain_on_window()
    return RetrainResponse(
        retrained=ok,
        model_version=_engine.model_version,
        samples_used=samples,
        retrain_latency_ms=lat_ms,
    )
