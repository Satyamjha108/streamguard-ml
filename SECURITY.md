# Security Policy

## Supported Versions

Only the latest commit on the `main` branch receives security fixes.

## Reporting a Vulnerability

Please report security vulnerabilities privately via GitHub Security Advisories for `Satyamjha108/streamguard-ml`. Include reproduction steps, affected endpoint/module, and expected impact.

## Implemented Controls

- Defensive HTTP response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`)
- Request correlation via `X-Request-ID` propagation/generation
- Sliding-window per-IP rate limiting (`RATE_LIMIT_MAX`, default 120 req/min) returning HTTP `429` with `Retry-After`
- Safe global exception handler returning `{error, request_id}` without leaking stack traces
- Pydantic schema validation on `/ingest` and `/ingest/batch`

## Operational Guidance

- Protect `/retrain` behind authentication and authorization before exposing the service publicly.
- Cap batch sizes on `/ingest/batch` at the API gateway or application layer to prevent memory/CPU spikes.
