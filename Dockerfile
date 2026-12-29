# Multi-stage hardened production container (Python 3.12-slim, non-root)
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

# libgomp1 required by LightGBM runtime; gcc only in builder if any wheel compiles
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml LICENSE README.md ./
COPY src ./src
COPY app ./app
COPY pipelines ./pipelines

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install ".[dashboard]"


FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RANKER_ENVIRONMENT=production \
    RANKER_LOG_JSON=true \
    RANKER_ARTIFACTS_DIR=/app/artifacts \
    RANKER_DATA_DIR=/app/data/processed \
    RANKER_EXPERIMENTS_DIR=/app/experiments/runs

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --home-dir /app --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appgroup configs ./configs
COPY --chown=appuser:appgroup src ./src
COPY --chown=appuser:appgroup app ./app
COPY --chown=appuser:appgroup pipelines ./pipelines
COPY --chown=appuser:appgroup artifacts ./artifacts
COPY --chown=appuser:appgroup experiments ./experiments

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3)" || exit 1

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-server-header"]
