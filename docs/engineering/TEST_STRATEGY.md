# Test Strategy

Automated verification pyramid enforced in CI (`.github/workflows/ci.yml`) via `pytest`, `ruff`, `mypy`, and `bandit`.

## Test Layers

| Layer | Path | Marker | Focus |
|---|---|---|---|
| **Unit** | `tests/unit/` | `unit` | Markov gibberish calibration & JSON round-trip, uniform `PreprocessedReview` schema, readability formulas, VADER sentiment & balance |
| **Data** | `tests/data/` | `data` | Pydantic `ReviewRecord` contracts, DuckDB quality profiling, duplicate detection, fail-fast quality gates, deterministic sampling |
| **ML** | `tests/ml/` | `ml` | Zero target leakage guardrails, non-contiguous index safety (regression test), product-grouped split disjointness, analytical IR metric accuracy (NDCG, MAP, MRR, P@K, R@K, Pairwise Acc), bootstrap CIs, balanced pairwise builder, deterministic LambdaMART seed reproducibility |
| **Integration** | `tests/integration/` | `integration` | End-to-end training pipeline producing verified artifacts + experiment JSON, SHA-256 tamper rejection, inference edge cases (empty, single, all-invalid, mixed-product, grouped) |
| **API & Security** | `tests/api/` | `api` | Liveness vs readiness (`503` when model missing), correlation IDs, security headers (`nosniff`, `DENY`), extra-field rejection (forbids `helpful_votes`), duplicate IDs, batch limit (`400`), payload byte limit (`413`), safe non-leaking error envelopes |
| **End-to-End** | `tests/e2e/` | `e2e` | Real Playwright headless Chromium check verifying the Streamlit analytical workbench renders cleanly with zero console/page errors and navigates tabs |
| **Smoke** | `scripts/smoke_test.py` | CLI | Assertion-based artifact & inference verification against the shipped bundle |

## Execution Commands

```bash
# Full suite with coverage
pytest -v --cov=src --cov=app --cov=pipelines --cov-report=term-missing

# Fast subset (skip end-to-end browser)
pytest -m "not e2e" -v

# Playwright E2E dashboard verification
pytest tests/e2e -v

# Static analysis & security
ruff check src app pipelines scripts tests
mypy src app pipelines
bandit -r src app pipelines -ll
```

## Non-Negotiable Testing Policy

- Synthetic fixtures (`src/data/synthetic.py`) are used strictly for fast deterministic unit/integration tests.
- Every test uses explicit assertions — print-only "PASS" scripts are banned.
- Tests are never weakened to conceal defects.
