# Changelog

All notable changes to this project will be documented in this file.

## [2.0.0] - 2026-12-29 (Branch: `engineering/complete-rehabilitation`)

### Security
- Eliminated raw `pickle.load` for gibberish detection; migrated to pure JSON (`gibberish_detector.json`).
- Added SHA-256 `manifest.json` verification on model bundle load (`RANKER_API_VERIFY_CHECKSUMS=true`).
- Removed raw exception disclosure (`str(e)`) from HTTP 500 responses; replaced with safe `ErrorResponse` + `correlation_id`.
- Added strict Pydantic v2 validation (`extra="forbid"` rejects vote/target fields at inference, rating `[1,5]`, ISO date validation, duplicate ID rejection).
- Added request byte-size limit middleware (`HTTP 413`), batch-size limit (`HTTP 400`), security headers (`X-Content-Type-Options`, `X-Frame-Options`), and explicit CORS allowlist.
- Hardened `Dockerfile` (multi-stage `python:3.12-slim`, non-root `appuser`, `HEALTHCHECK`) and `docker-compose.yml` (`read_only: true`, `:ro` mounts, `no-new-privileges`).
- Added `.gitignore`, `.dockerignore`, `.env.example`, and removed 12 tracked `.pyc` files.

### Fixed
- **Target Leakage:** Removed `log_votes`, `helpful_ratio`, and batch-max target normalization from feature matrices. Enforced `assert_no_target_leakage()` guardrail.
- **Evaluation Leakage:** Split original reviews by `product_id` (`GroupShuffleSplit`) **before** fitting gibberish detector, TF-IDF vectorizer, or constructing pairs.
- **Gibberish Detector:** Replaced unreachable `-100.0` threshold with empirical lower-tail calibration on training corpus.
- **Preprocessing:** Removed import-time NLTK downloads and duplicate imports; standardized return schema via `PreprocessedReview` dataclass.
- **Index Misalignment:** Eliminated silent row misalignment from `pd.concat(..., axis=1)` on filtered DataFrames.
- **Performance:** Removed dense `.toarray()` TF-IDF conversions and O(N²) pure-Python inference pairs; switched to sparse CSR stats and O(N) scoring (O(N·K) bounded anchors for RF pairwise).
- **Product Isolation:** Enforced single-product ranking boundary (HTTP 400 on mixed products unless `group_by_product: true`).
- **NumPy 2.0 Compatibility:** Replaced removed `np.asfarray` in ranking evaluation.
- **API Readiness:** Separated `/health/live` and `/health/ready` (returns HTTP 503 when model bundle missing/unverified).
- **Portability:** Replaced hardcoded Windows path in `demo.py` and broken `sys.path` in `verify_pipeline.py` with `scripts/demo.py` and `scripts/smoke_test.py`.

### Added
- Real benchmark ingestion pipeline (`pipelines/ingest.py`) for McAuley Lab **Amazon Reviews 2023 (`All_Beauty`)** with DuckDB + Parquet storage and SHA-256 provenance tracking.
- Relocated legacy synthetic CSV to `data/synthetic/legacy_reviews.csv` and isolated fixture generator in `src/data/synthetic.py`.
- Data quality profiler (`src/validation/quality.py`) and fail-fast gates (`src/validation/gates.py`).
- Multi-model LTR suite (`Ridge`, `Logistic` pairwise exact O(N), `RandomForest` pairwise anchor-scored, `LightGBM Regressor`, `LightGBM LambdaMART`) with native TreeSHAP explanations.
- Complete IR evaluation suite (`NDCG@5/10`, `MAP@K`, `MRR`, `Precision@K`, `Recall@K`, `Pairwise Accuracy`, `Spearman rho`) with bootstrap 95% CIs, feature ablation, and bias/error slice analysis.
- Upgraded 6-tab Streamlit analytical workbench (`app/dashboard/streamlit_app.py`) using real DuckDB data, experiment registry JSON, and TreeSHAP explanations.
- Comprehensive `pytest` suite (`unit/`, `data/`, `ml/`, `integration/`, `api/`, `e2e/`), GitHub Actions CI workflow, `MODEL_CARD.md`, `CONTRIBUTING.md`, and `docs/` engineering library.

### Removed
- Removed unused heavy dependencies (`spacy`, `fasttext-wheel`, `symspellpy`, `mlflow`, `shap`, `nltk`, `textstat`, `textblob`).
- Removed obsolete unversioned binary artifacts (`models/*.pkl`, `models/*.joblib`) and legacy flat scripts.

## [1.0.0] - 2026-02-18
- Initial prototype commit (`b070034`) and basic Streamlit UI (`d306a4e`).
