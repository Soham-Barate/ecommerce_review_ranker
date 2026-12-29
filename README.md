# Ecommerce Review Ranker (v2.0)

[![CI Quality Gates](https://img.shields.io/badge/CI-ruff%20%7C%20mypy%20%7C%20bandit%20%7C%20pytest-2563eb)](#testing--quality-gates)
[![Python](https://img.shields.io/badge/Python-3.12-059669)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-475569)](LICENSE)

**A leakage-safe, reproducible Learning-to-Rank (LTR) system for cold-start ecommerce review helpfulness ranking — trained and audited on 24,689 real Amazon Reviews 2023 (`All_Beauty`) reviews across 1,500 products.**

> **Rehabilitation Note (v1.0 → v2.0):** This repository was completely re-engineered on branch `engineering/complete-rehabilitation` after a forensic audit uncovered target leakage (`log_votes` inside both target and features), pairwise train/test leakage, synthetic-only training data, an unreachable gibberish threshold (`-100.0`), dense TF-IDF materialization, O(N²) inference pairing, broken API readiness masking, and raw exception disclosure. See [`docs/engineering/REPOSITORY_AUDIT.md`](docs/engineering/REPOSITORY_AUDIT.md) and [`CHANGELOG.md`](CHANGELOG.md).

---

## Architecture

```mermaid
flowchart LR
    A["Amazon Reviews 2023<br/>(All_Beauty.jsonl.gz)"] --> B["pipelines/ingest.py<br/>SHA-256 · Dedup · Sample"]
    B --> C["DuckDB + Parquet<br/>(data/processed/)"]
    C --> D["src/validation/<br/>Quality Profiler + Hard Gates"]
    D --> E["GroupShuffleSplit<br/>(product_id disjoint)"]
    E --> F["Calibrated Markov<br/>+ Fast Lang/Profanity"]
    F --> G["Sparse FeatureTransformer<br/>(Fit on Train Only)"]
    G --> H["Model Suite & Baselines<br/>(Ridge · Logistic · RF · LGB · LambdaMART)"]
    H --> I["artifacts/<br/>manifest.json + SHA-256"]
    I --> J["src/inference/service.py<br/>O(N) · Product Isolation · TreeSHAP"]
    J --> K["FastAPI<br/>/health/live · /health/ready · /v1/rank"]
    J --> L["Streamlit<br/>6-Tab Analytical Workbench"]
```

See [`docs/architecture/ARCHITECTURE.md`](docs/architecture/ARCHITECTURE.md) for architectural decision records and trade-offs (including why DuckDB + Parquet was chosen over Spark/Kafka/Airflow).

---

## Problem Formulation & Scientific Integrity

- **Objective:** Rank reviews **within a single product** by predicted community helpfulness **at submission time (cold start)**, when community votes are **unknown**.
- **Strict Target Separation:** `helpful_votes` (and every derived target/ratio column) is prohibited from model features by [`assert_no_target_leakage()`](src/features/engineering.py) and rejected by the API (`extra="forbid"`).
- **Leakage-Safe Splitting:** Original review records are split by `product_id` (`70/15/15`, `GroupShuffleSplit`) **before** fitting the gibberish detector, fitting TF-IDF, or constructing training pairs — zero product or review overlap.
- **Exposure-Bias Discovery & Mitigation:** Our feature ablation revealed that including `review_age_days` produced a strong jump in offline NDCG@5 (`0.5616 → 0.6130`), **but** drove a `0.8521` Spearman correlation between predicted score and review age (first-mover advantage). Consequently, the shipped production model uses **`text_plus_meta`** (38 features, excluding **both votes and age**), cutting age correlation to **`-0.0578`** so newly posted, high-quality reviews compete fairly.

---

## Real Benchmark Results (Amazon Reviews 2023 — Unseen Products)

Evaluated on **225 held-out products (3,773 valid English reviews)** from `All_Beauty` (`701,528` raw rows scanned, `24,689` curated across `1,500` products). All metrics computed per product and macro-averaged with 500-sample bootstrap 95% confidence intervals.

### Run 1 — Exposure-Aware Ablation Reference (`full_cold_start`, 40 features incl. review age)

| Method | Type | Test NDCG@5 [95% CI] | Test NDCG@10 | MAP@5 | MRR | PairAcc | Spearman ρ |
|---|---|---:|---:|---:|---:|---:|---:|
| `helpful_votes` *(unavailable at cold-start)* | Oracle Ref | 1.0000 [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `logistic_pairwise` | ML (Winner) | **0.6130** [0.5726, 0.6577] | **0.6753** | **0.5683** | 0.6880 | **0.7754** | **0.3684** |
| `random_forest_pairwise` | ML | 0.5947 [0.5545, 0.6437] | 0.6656 | 0.5576 | **0.6941** | 0.7590 | 0.3473 |
| `ridge_pointwise` | ML | 0.5892 [0.5507, 0.6336] | 0.6566 | 0.5391 | 0.6704 | 0.7498 | 0.3344 |
| `lightgbm_regressor` | ML | 0.5793 [0.5383, 0.6218] | 0.6496 | 0.5248 | 0.6559 | 0.7508 | 0.3340 |
| `lightgbm_lambdamart` | ML | 0.5433 [0.5030, 0.5899] | 0.6232 | 0.4890 | 0.6397 | 0.7225 | 0.3004 |
| `oldest_first_exposure_check` | Baseline | 0.5373 [0.4983, 0.5811] | 0.6106 | 0.4877 | 0.6425 | 0.7238 | 0.2992 |
| `word_count_length_only` | Baseline | 0.5287 [0.4886, 0.5714] | 0.6093 | 0.4911 | 0.6370 | 0.7089 | 0.2782 |
| `tfidf_sum_richness` | Baseline | 0.4975 [0.4551, 0.5458] | 0.5830 | 0.4595 | 0.6000 | 0.6824 | 0.2441 |
| `rating_desc` | Baseline | 0.4278 [0.3818, 0.4725] | 0.5136 | 0.3923 | 0.5660 | 0.4815 | -0.0516 |
| `rating_asc_critical_first` | Baseline | 0.4114 [0.3726, 0.4602] | 0.5013 | 0.3692 | 0.5212 | 0.5185 | 0.0516 |
| `random_order` | Baseline | 0.3062 [0.2709, 0.3462] | 0.4262 | 0.2552 | 0.4332 | 0.5225 | 0.0188 |
| `recency_newest_first` | Baseline | 0.1089 [0.0855, 0.1314] | 0.2668 | 0.0863 | 0.2145 | 0.2762 | -0.2992 |

### Run 2 — Production Exposure-Unbiased Cold-Start (`text_plus_meta`, 38 features — NO votes, NO age)

Promoted via **5-fold `GroupKFold` CV** across 1,275 dev products (225 test products untouched):

| Model | 5-Fold CV NDCG@5 (Mean ± Std) | CV Rank (Wins) | Test NDCG@5 [95% CI] | Test NDCG@10 | Test PairAcc |
|---|---:|---:|---:|---:|---:|
| **`logistic_pairwise`** *(shipped)* | **`0.5629 ± 0.0183`** | **`1.40` (`3/5`)** | **`0.5616`** [0.5209, 0.6033] | `0.6274` | **`0.7311`** |
| `random_forest_pairwise` | `0.5584 ± 0.0242` | `2.40` (`2/5`) | `0.5561` [0.5171, 0.6011] | **`0.6324`** | `0.7251` |
| `ridge_pointwise` | `0.5539 ± 0.0198` | `2.80` (`0/5`) | `0.5547` [0.5125, 0.5986] | `0.6251` | `0.7217` |
| `lightgbm_lambdamart` | `0.5310 ± 0.0137` | `4.40` (`0/5`) | `0.5418` [0.4982, 0.5876] | `0.6131` | `0.6959` |
| `lightgbm_regressor` | `0.5306 ± 0.0120` | `4.00` (`0/5`) | `0.5538` [0.5101, 0.5956] | `0.6266` | `0.7286` |

### Cross-Domain Zero-Shot Transfer (`All_Beauty` → `Appliances`, 350 unseen products / 5,992 reviews)

| Method | NDCG@5 [95% CI] | NDCG@10 | MRR | PairAcc |
|---|---:|---:|---:|---:|
| **`logistic_pairwise`** *(zero-shot)* | **`0.6580`** [0.6233, 0.6941] | **`0.7142`** | **`0.7273`** | **`0.8032`** |
| `word_count_only` | `0.6254` | `0.6914` | `0.6898` | `0.7886` |
| `lightgbm_lambdamart` *(zero-shot)* | `0.6147` [0.5836, 0.6483] | `0.6720` | `0.6788` | `0.7688` |
| `rating_desc` | `0.3424` | `0.4380` | `0.4614` | `0.4227` |
| `random_order` | `0.2619` | `0.3824` | `0.3677` | `0.4919` |
| `recency_newest_first` | `0.1479` | `0.2861` | `0.2616` | `0.3574` |

> **Length-Bias Finding & Guard:** Longer reviews genuinely attract more votes (`101+` words avg `14.9×` more votes than `0–15` words), **but** counterfactuals exposed a repetitive-filler vulnerability. A `repetition_spam` guard (`>=25` alpha tokens and `<0.25` unique ratio) blocks stuffed filler (`0.004%` real-data flag rate). See [`experiments/length_bias_analysis.json`](experiments/length_bias_analysis.json) and [`FINAL_ENGINEERING_AUDIT.md`](docs/engineering/FINAL_ENGINEERING_AUDIT.md).

### Feature Ablation (`logistic_pairwise`, Test Set)

| Feature Set | Features | NDCG@5 | NDCG@10 | PairAcc | Spearman ρ |
|---|---:|---:|---:|---:|---:|
| `text_only` | 33 | 0.5320 | 0.6092 | 0.7151 | 0.2845 |
| `text_plus_meta` *(production)* | 38 | 0.5616 | 0.6274 | 0.7311 | 0.3072 |
| `full_cold_start` *(incl. age bias)* | 40 | 0.6130 | 0.6753 | 0.7754 | 0.3684 |

---

## Inference Performance

Measured via `python -m pipelines.benchmark_inference --iterations 15` against the shipped **`logistic_pairwise`** bundle:

| Batch Size | p50 Latency | p95 Latency | p99 Latency | Throughput |
|---:|---:|---:|---:|---:|
| 10 | 40.17 ms | 54.10 ms | 55.53 ms | 233.6 reviews/s |
| 50 | 79.17 ms | 136.93 ms | 197.66 ms | 543.3 reviews/s |
| 100 | 115.80 ms | 245.16 ms | 262.60 ms | 746.5 reviews/s |
| 200 | 180.16 ms | 232.82 ms | 236.20 ms | **1,054.4 reviews/s** |

20× batch growth incurs only 4.5× latency — confirming linear O(N) scaling with zero O(N²) inference pairing.

---

## Quickstart

```bash
git clone https://github.com/Soham-Barate/ecommerce_review_ranker.git
cd ecommerce_review_ranker
git checkout engineering/complete-rehabilitation

python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dashboard,dev]"

# 1. Ingest real Amazon Reviews 2023 (All_Beauty) into DuckDB + Parquet
python -m pipelines.ingest --config configs/default.yaml

# 2. Train, compare baselines, run ablations & save verified artifacts
python -m pipelines.train_pipeline --config configs/default.yaml

# 3. Verify artifacts & run portable API demo
python scripts/smoke_test.py
python scripts/demo.py

# 4. Serve API (FastAPI) & Analytical Dashboard (Streamlit)
uvicorn app.api.main:app --host 127.0.0.1 --port 8000
streamlit run app/dashboard/streamlit_app.py --server.port 8501
```

Or run both hardened non-root services via Docker Compose:

```bash
docker compose up --build
```

---

## API Reference

| Method | Path | Behavior |
|---|---|---|
| `GET` | `/health/live` | Liveness probe (`200 {"status": "alive"}`) |
| `GET` | `/health/ready` | Readiness probe (`200` if verified model loaded, **`503`** otherwise) |
| `GET` | `/health` | Backward-compatible alias of `/health/ready` |
| `POST` | `/v1/rank` | Strict single-product ranking (`400` on mixed products unless `group_by_product: true`, `413` oversized, `422` invalid/extra fields incl. `helpful_votes`) |

---

## Testing & Quality Gates

```bash
# Reproducible locked install (optional): pip install -r requirements.lock
ruff check src app pipelines scripts tests
mypy src app pipelines
bandit -r src app pipelines -ll
pytest -m "not e2e" -v --cov=src --cov=app --cov=pipelines

# Playwright real Chromium E2E test
pip install -e ".[dashboard,dev,e2e]"
playwright install chromium
pytest tests/e2e -v
```

---

## Documentation Index

- **ML & Data:** [`MODEL_CARD.md`](MODEL_CARD.md) · [`docs/ml/METHODOLOGY.md`](docs/ml/METHODOLOGY.md) · [`docs/data/DATA_DICTIONARY.md`](docs/data/DATA_DICTIONARY.md) · [`docs/data/DATA_PROVENANCE.md`](docs/data/DATA_PROVENANCE.md)
- **Architecture & Ops:** [`docs/architecture/ARCHITECTURE.md`](docs/architecture/ARCHITECTURE.md) · [`docs/engineering/DEPLOYMENT.md`](docs/engineering/DEPLOYMENT.md) · [`docs/engineering/TEST_STRATEGY.md`](docs/engineering/TEST_STRATEGY.md)
- **Security & Audits:** [`docs/security/THREAT_MODEL.md`](docs/security/THREAT_MODEL.md) · [`docs/engineering/REPOSITORY_AUDIT.md`](docs/engineering/REPOSITORY_AUDIT.md) · [`docs/engineering/TECHNICAL_DEBT_REGISTER.md`](docs/engineering/TECHNICAL_DEBT_REGISTER.md) · [`docs/engineering/FINAL_ENGINEERING_AUDIT.md`](docs/engineering/FINAL_ENGINEERING_AUDIT.md)
- **Contribution & History:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CHANGELOG.md`](CHANGELOG.md)

## License

MIT — see [`LICENSE`](LICENSE). Raw Amazon Reviews 2023 data is fetched independently under its academic research terms (McAuley Lab, UCSD).
