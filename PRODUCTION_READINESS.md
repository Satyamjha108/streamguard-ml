# Production Readiness

## Stack

- FastAPI + Uvicorn + Pydantic v2 backend (`app/main.py`)
- Online anomaly detection and PSI/ADWIN concept drift engine (`app/detector.py`, `app/drift.py`) with `numpy` and `scikit-learn`
- CI pipeline: `.github/workflows/ci.yml` (`ruff check .`, `pytest -v`)

## Implemented

- Zero-dependency pure ASGI hardening middleware (`app/production_middleware.py`)
- Security headers, `X-Request-ID` propagation, and structured JSON request logging
- Rolling latency window metrics (`p50`, `p95`, `p99`, `request_count`, `error_count`) at `GET /metrics`
- Sliding-window per-IP rate limiter (`RATE_LIMIT_MAX`, default 120 req/min) returning HTTP `429` + `Retry-After`
- `GZipMiddleware(minimum_size=1024)` for response compression
- Safe global exception handler hiding internal tracebacks
- Regression tests in `tests/test_production_readiness.py`

## Planned for Scale

- Move model retraining (`/retrain`) off the request path into an async worker queue with versioned model registry
- Back ingestion with Kafka/Redpanda and persist drift/model snapshots to object storage
- Replace in-memory rate limiter with Redis-backed distributed limiter
- Export Prometheus metrics for anomaly rate, PSI drift score, and retraining duration
