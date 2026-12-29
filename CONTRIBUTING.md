# Contributing Guide

Thank you for contributing to `ecommerce_review_ranker`.

## Development Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dashboard,dev]"
```

## Workflow & Engineering Standards

1. Branch from `master` using descriptive names (`feat/...`, `fix/...`, `ml/...`).
2. Keep changes focused and strictly scoped.
3. Preserve zero-leakage guarantees:
   - Never include vote or target columns (`helpful_votes`, `total_votes`, `helpful_ratio`, `log_votes`, etc.) in model features.
   - Always split original reviews by `product_id` **before** fitting preprocessors, vectorizers, or generating pairs.
   - Never use synthetic fixtures to substantiate real-world benchmark claims.
4. Before opening a pull request, run all local quality gates:

```bash
ruff check src app pipelines scripts tests
mypy src app pipelines
bandit -r src app pipelines -ll
pytest -v --cov=src --cov=app --cov=pipelines
```

5. Update documentation (`CHANGELOG.md`, `MODEL_CARD.md`, or `docs/`) whenever behavior, schemas, or benchmarks change.

## Adding a New Model or Feature

- **New Feature:** Add extraction in [`src/features/engineering.py`](src/features/engineering.py), register in `FEATURE_SETS`, verify `assert_no_target_leakage` passes, and document its cold-start availability and expected bias profile.
- **New Model:** Subclass `BaseRanker` in [`src/models/rankers.py`](src/models/rankers.py), wire into `build_ranker`, and evaluate on the exact same product-grouped split against all existing baselines. Model promotion is determined strictly by **validation NDCG@5**, never test-set tuning.
