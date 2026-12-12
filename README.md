# StreamGuard ML

A real-time **Streaming Anomaly Detection & Concept Drift Engine** that scores continuous event streams in **sub-10ms** latency, monitors feature/concept drift via **PSI (Population Stability Index)** and **ADWIN**, and triggers **automated model retraining**.

---

## Architecture

![Architecture Diagram](assets/architecture.svg)

```mermaid
flowchart LR
    A[Event Stream / FastAPI] --> B[StandardScaler + Online SGD]
    B --> C[Sub-10ms Anomaly Score]
    B --> D[Sliding Window Buffer]
    D --> E[PSI + ADWIN Drift Monitor]
    E -- Drift >= 0.25 --> F[Automated Retrain & Version Bump]
    F --> B
```

---

## Reproducible Benchmarks

![Benchmark Output](assets/demo_output.svg)

| Events | P50 Latency | P95 Latency | Drift Trigger | Retrains | Peak RAM |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 400 | **0.369 ms** | **0.394 ms** | Event #19 | 1 | 0.064 MB |

---

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload
python scripts/benchmark.py
ruff check . && pytest -v
```

---

Crafted by **Satyam Kumar** ([@Satyamjha108](https://github.com/Satyamjha108)) · Released under the MIT License.
