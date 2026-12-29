# Independent Final Engineering Audit

**Repository:** `Soham-Barate/ecommerce_review_ranker`  
**Audited Branch:** `engineering/complete-rehabilitation` (from `master` @ `d306a4e`)  
**Audit Date:** 2026-12-29

This audit independently checks release criteria against execution evidence without concealing remaining gaps or limitations.

---

## 1. Release Criteria Matrix

| Criterion | Status | Evidence |
|---|---|---|
| Original `master` branch preserved untouched | **PASS** | `master` remains at `d306a4e`; all work committed on `engineering/complete-rehabilitation` |
| No target leakage in features or API | **PASS** | `FORBIDDEN_FEATURE_COLUMNS` blocked by `assert_no_target_leakage()`; API uses `extra="forbid"` (rejects `helpful_votes` with HTTP 422); verified by `tests/ml/test_leakage_and_metrics.py` and `tests/api/test_api_contracts.py` |
| No review or product leakage across splits | **PASS** | `GroupShuffleSplit` on `product_id` runs before gibberish fitting, TF-IDF fitting, and pair generation; `split.assert_disjoint()` enforced |
| Real public benchmark used (not synthetic) | **PASS** | 24,689 curated reviews across 1,500 products from McAuley Lab Amazon Reviews 2023 (`All_Beauty`, 701,528 raw rows scanned); SHA-256 recorded; legacy synthetic CSV relocated to `data/synthetic/legacy_reviews.csv` |
| Exposure / age bias identified & mitigated | **PASS** | Run 1 (`full_cold_start`) exposed `pred_vs_review_age_days = +0.8521`; production Run 2 (`text_plus_meta`) removed age features → **`-0.0578`** |
| Ranking evaluation rigor & baselines | **PASS** | 8 baselines (incl. random, recency, oldest-first, rating asc/desc, length, TF-IDF, oracle ref) + 5 ML models; NDCG@5/10, MAP@K, MRR, P@K, R@K, PairAcc, Spearman ρ + 500-resample bootstrap 95% CIs |
| Reproducible training & artifact integrity | **PASS** | Config-driven YAML pipeline, fixed seeds, deterministic LambdaMART test passes; 88 KB bundle verified via SHA-256 `manifest.json`; tamper test passes |
| Inference product isolation & O(N) scaling | **PASS** | Mixed-product requests rejected with HTTP 400 (explicit `group_by_product: true` supported); latency scales linearly (`p50=34.45ms` @ 10 → `218.88ms` @ 200; peak `970 reviews/s`) |
| Readiness fails closed when model missing | **PASS** | `/health/live` returns `200`, `/health/ready` and `/health` return **`503`** when artifacts missing or invalid; verified by pytest |
| Static analysis, typing & SAST | **PASS** | `ruff check`: 0 errors (down from 65); `mypy`: 0 errors across 40 files; `bandit -ll`: 0 medium/high issues |
| Automated test suite | **PASS** | `20 passed` (`unit`, `data`, `ml`, `integration`, `api`) in ~5.3s; 74% total coverage (91–100% on core `src/`, `app/api/`, `pipelines/train_pipeline.py`); `scripts/smoke_test.py` passed; `scripts/demo.py` passed; Streamlit `AppTest` passed across all 6 tabs (0 exceptions) |
| Repository hygiene | **PASS** | 12 tracked `.pyc` files removed; `.gitignore`, `.dockerignore`, `.env.example`, MIT `LICENSE` added; zero hardcoded Windows paths |
| Docker Compose schema validation | **PASS** | `docker compose config --quiet` passed |
| Full clean Docker runtime container execution | **PARTIAL** | Initial `docker build` pulled `python:3.12-slim` and built the entire venv + wheel (`ecommerce_review_ranker-2.0.0`) cleanly before a VM restart interrupted export; subsequent retry hit Docker Hub anonymous `429 Too Many Requests` rate limit. Verify full `docker build && docker run` in CI or authenticated registry. |
| Playwright browser E2E execution | **PARTIAL** | Genuine Playwright E2E test written at `tests/e2e/test_dashboard_e2e.py`, but `playwright` is installed in global Python rather than `.venv`; dashboard runtime verified via Streamlit `AppTest` (6 tabs, 15 dataframes, 15 metrics, 0 exceptions) and live HTTP `/_stcore/health` (`200 ok`). |
| Dependency CVE audit (`pip-audit`) | **OPEN (LOW/MED)** | 98 packages audited; 4 advisories reported: `lightgbm 4.7.0` (`CVE-2026-92786`), `pillow 13.0.0` (`CVE-2026-137940`, dashboard transitive), `pyarrow 19.0.1` (`PYSEC-2026-113`), `pytest 8.4.2` (`PYSEC-2026-1845`, dev-only). |

---

## 2. Remaining Defects & Engineering Recommendations

| Severity | Finding | Recommended Follow-Up |
|---|---|---|
| **Medium** | **Single-split val-vs-test variance:** `lightgbm_lambdamart` won validation (`0.5632`) on 225 products but trailed `logistic_pairwise` on test (`0.5418` vs `0.5616`, PairAcc `0.6959` vs `0.7311`). | Implement **5-fold `GroupKFold` CV** in `train_pipeline.py`; evaluate promoting `logistic_pairwise` if CV confirms tighter generalization. |
| **Medium** | **Strong length preference:** `pred_vs_word_count = +0.8108` on `text_plus_meta` (vs true `0.2469`). | Test length-regularized / residualized helpfulness targets or explicit conciseness/information-density ratios to reduce verbosity bias. |
| **Medium** | **4 `pip-audit` advisories** in current PyPI snapshots. | Split API image dependencies from dashboard extra (`pillow` unnecessary in API-only container), monitor/upgrade `lightgbm`, `pyarrow`, and `pytest` as patched releases land, and commit a hashed lockfile (`uv.lock` or `pip-compile`). |
| **Low** | **Docker Hub 429 prevented post-restart runtime container smoke test.** | Run full Docker build + `/health/ready` smoke test inside GitHub Actions CI or with authenticated registry mirror. |
| **Low** | **Playwright E2E not executed in `.venv`.** | Add Playwright browser install step to CI e2e job (currently `tests/e2e/test_dashboard_e2e.py` is committed and lint-clean). |
| **Low** | **Legacy Jupyter notebooks (`notebooks/01-03_*.ipynb`)** still reference removed v1 flat modules (`src.config`, `src.data_loader`). | Either archive under `notebooks/legacy/` or rewrite notebooks against v2 DuckDB/parquet + `src.inference` APIs. |
| **Low** | **Single-category domain scope** (`All_Beauty`). | Add a second Amazon Reviews 2023 category (e.g., `Appliances` or `Electronics`) to measure out-of-domain generalization. |
| **Low** | **Minor upstream deprecation warnings:** LightGBM (`eval_set` / `eval_at` warning) and FastAPI `TestClient` (`httpx2` warning). | Update when upstream APIs stabilize. |

---

## 3. Honest Final Maturity Verdict

**Status: Portfolio-Strong / Pre-Production Grade (Conditional Pass)**

The repository has been transformed from a leaky, synthetic-data prototype with zero tests and broken serving safety into a **scientifically defensible, reproducible, well-tested ML & Data Engineering system** backed by real Amazon Reviews 2023 data, DuckDB analytics, hard quality gates, checksum-verified artifacts, linear-scaling serving, TreeSHAP explanations, and transparent documentation.

Before deploying to high-traffic external production, resolve the **Medium** items above: 5-fold `GroupKFold` model selection (to close the val/test gap), dependency CVE patching + lockfile generation, authenticated CI Docker smoke test, and reverse-proxy rate limiting/TLS.
