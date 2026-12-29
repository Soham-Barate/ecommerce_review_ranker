# Rehabilitation Progress Log

**Branch:** `engineering/complete-rehabilitation` (from `master` @ `d306a4e`)  
**Updated:** 2026-12-29

## Phase Status Summary

| Phase | Title | Status | Key Outcome |
|---|---|---|---|
| 0 | Repository Forensics | DONE | Audited 1,299 LOC, 3 notebooks, synthetic CSV, 3 unversioned binaries; wrote audit, debt register, baseline architecture |
| 1 | Data Foundation Rebuild | DONE | Ingested 24,689 real Amazon Reviews 2023 (`All_Beauty`) rows across 1,500 products into DuckDB + Parquet; SHA-256 lineage; 7/7 quality gates passed; isolated legacy synthetic data |
| 2 | ML & LTR Re-Engineering | DONE | Zero-leakage product-grouped splits; sparse CSR TF-IDF; 8 baselines + 5 models + 3 ablations + bootstrap 95% CIs; detected & eliminated age/exposure bias (`0.8521 → -0.0578`) |
| 3 | Data Engineering & Pipeline | DONE | Config-driven `pipelines/ingest.py`, `pipelines/train_pipeline.py`, `pipelines/benchmark_inference.py`; DuckDB views; versioned JSON experiment registry; SHA-256 `manifest.json` |
| 4 | Inference & API Rebuild | DONE | Hardened FastAPI v2.0 (`/health/live`, fail-closed `/health/ready`, `/v1/rank`); strict Pydantic v2 (`extra="forbid"`); product isolation; O(N) scoring (`p50=34.5ms` @ 10, `970/s` @ 100); TreeSHAP explanations |
| 5 | Testing, Security & CI | DONE | 20 passing pytest tests (unit, data, ml, integration, api) + Streamlit AppTest (6 tabs); Ruff 0 errors; Mypy 0 errors (40 files); Bandit 0 medium/high; `pip-audit` executed (4 advisories recorded); GitHub Actions CI |
| 6 | Streamlit Dashboard Upgrade | DONE | 6-tab analytical workbench with real DuckDB products, TreeSHAP explanations, baseline/CI charts, data-quality gates, experiment registry, API health probe, latency benchmarks |
| 7 | Docker, Deployment & Observability | DONE | Lean multi-stage non-root `runtime` API image (`1.08GB`, no `PIL`/`streamlit`/`pytest`, `pyarrow 26.0.1`) + separate `dashboard` target; verified live UID `10001`, read-only rootfs, `:ro` mount, `/health/live`, `/health/ready`, `/v1/rank`, graceful shutdown |
| 8 | Professional Documentation | DONE | `README.md`, `MODEL_CARD.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `LICENSE`, architecture, data dictionary, provenance, ML methodology, threat model, test strategy, deployment guide |
| 9 | Independent Final Audit & Hardening | DONE | 5-fold `GroupKFold` CV (`logistic_pairwise` promoted), length-bias study + `repetition_spam` guard, cross-domain `Appliances` eval, `pyarrow`/`pytest` CVE fixes + `requirements.lock`, chunked HTTP 413 guard, 25/25 pytest (incl. real Playwright Chromium E2E), live Docker verification |
