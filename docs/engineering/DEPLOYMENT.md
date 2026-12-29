# Deployment & Operations Guide

## Local Development (Without Docker)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dashboard,dev]"

# 1. Ingest real Amazon Reviews 2023 benchmark into DuckDB + Parquet
python -m pipelines.ingest --config configs/default.yaml

# 2. Train models, compare baselines, run ablations & save verified artifact bundle
python -m pipelines.train_pipeline --config configs/default.yaml

# 3. Verify artifacts and benchmark latency
python scripts/smoke_test.py
python -m pipelines.benchmark_inference

# 4. Run FastAPI server
uvicorn app.api.main:app --host 127.0.0.1 --port 8000

# 5. Run Streamlit analytical workbench
streamlit run app/dashboard/streamlit_app.py --server.port 8501
```

## Production Container Deployment (Docker Compose)

```bash
docker compose build
docker compose up -d
docker compose ps
```

### Key Hardening Controls
- Multi-stage build on `python:3.12-slim` with no build tools in the runtime image.
- Runs as non-root `appuser` (UID `10001`).
- Read-only root filesystem (`read_only: true`) with bounded `/tmp` tmpfs (`64m`).
- Artifact directory mounted read-only (`:ro`) with SHA-256 checksum verification (`RANKER_API_VERIFY_CHECKSUMS=true`).
- `RANKER_API_FAIL_FAST_ON_STARTUP=true` ensures orchestrators immediately detect broken/missing models.
- Separate `/health/live` (liveness) and `/health/ready` (503 when model absent/unverified) probes.

## Environment Variables (`RANKER_*`)

See [`.env.example`](../../.env.example) for the complete list of supported runtime variables.

## Observability

- Structured single-line JSON logs with `correlation_id`, `event`, `duration_ms`, `status_code`, `model_version`, and `error_type`.
- Every HTTP response includes `X-Correlation-ID` and `X-Process-Time-Ms`.
- `/health/ready` reports cumulative `requests_served`, `total_reviews_scored`, `last_latency_ms`, and active `model_version`.
