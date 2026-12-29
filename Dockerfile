# Multi-stage hardened production container (Python 3.12-slim, non-root)
# Targets:
#   runtime (default): lean API-only image (excludes streamlit/pillow/dev tools)
#   dashboard: analytical Streamlit workbench image
FROM python:3.12-slim AS api-builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml LICENSE README.md ./
COPY src ./src
COPY app ./app
COPY pipelines ./pipelines

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install "."


FROM api-builder AS dashboard-builder
RUN /opt/venv/bin/pip install ".[dashboard]"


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

COPY --from=api-builder /opt/venv /opt/venv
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


FROM runtime AS dashboard
USER root
COPY --from=dashboard-builder /opt/venv /opt/venv
USER appuser
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)" || exit 1
CMD ["streamlit", "run", "app/dashboard/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
