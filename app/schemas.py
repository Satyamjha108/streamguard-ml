"""Pydantic schemas for StreamGuard ML streaming anomaly & drift API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EventRecord(BaseModel):
    event_id: str = Field(..., min_length=1, max_length=120)
    features: list[float] = Field(..., min_length=4, max_length=32)
    label: int | None = Field(default=None, ge=0, le=1)


class IngestBatchRequest(BaseModel):
    events: list[EventRecord] = Field(..., min_length=1, max_length=500)


class PredictionOut(BaseModel):
    event_id: str
    is_anomaly: bool
    anomaly_score: float
    latency_ms: float
    model_version: int
    drift_detected: bool


class IngestBatchResponse(BaseModel):
    processed: int
    anomalies_detected: int
    avg_latency_ms: float
    drift_detected: bool
    retrained: bool
    model_version: int
    predictions: list[PredictionOut]


class DriftStatusResponse(BaseModel):
    window_size: int
    psi: float
    adwin_shift: float
    drift_detected: bool
    retrain_count: int
    model_version: int


class RetrainResponse(BaseModel):
    retrained: bool
    model_version: int
    samples_used: int
    retrain_latency_ms: float
