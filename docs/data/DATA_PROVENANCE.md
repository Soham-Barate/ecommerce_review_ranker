# Data Provenance & Licensing

## Primary Benchmark Dataset

- **Dataset:** Amazon Reviews 2023 — `All_Beauty` category
- **Maintainer:** McAuley Lab, UC San Diego
- **Source URL:** `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz`
- **Archive Size:** 94,441,517 bytes (90.1 MB compressed)
- **Archive SHA-256:** `ee00e66835567c3f12fde6a482f8d7055c22cac2d0924f677263affdd8a0e349`
- **License / Terms:** Public academic research dataset published by McAuley Lab (UCSD). Raw archives are **not** redistributed inside this Git repository; they are fetched reproducibly via `python -m pipelines.ingest`.

## Curated Sample Summary

| Property | Value |
|---|---|
| Raw rows scanned | 701,528 |
| Curated rows | 24,689 |
| Unique products (`parent_asin`) | 1,500 |
| Unique reviewers (`user_id`) | 24,325 |
| Review date range | `2006-01-30` to `2023-09-02` |
| Snapshot reference date | `2023-10-01` |
| Reviews per product | Min 8, Median 12, Mean 16.46, Max 40 |
| Reviews with ≥1 helpful vote | 5,797 (23.48%) |
| Helpful votes distribution | Median 0, p95 3, p99 11, Max 249 |
| Duplicate `review_id` | 0 |
| Duplicate short `review_text` strings | 979 (3.97% — authentic short phrases like `"Love it!"`, `"Good"`) |
| Curated Parquet SHA-256 | `01c2d2c1674880af6be0fd37af08101ff10a8ce15051fe46a970e62591976b0e` |

## Sampling Protocol

1. Exact duplicates on `review_id` and `(product_id, user_id, review_text)` are removed.
2. Eligible products must have `>= 8` reviews and `>= 2` distinct `helpful_votes` values (required for non-degenerate ranking evaluation).
3. Deterministically sample `1,500` products (`seed = 42`), stratified so at least 50% contain `>= 2` positively voted reviews.
4. Cap products exceeding `40` reviews deterministically via per-product SHA-256 seeds so mega-ASINs do not dominate macro-averaged NDCG.
5. Persist curated output to Parquet (`data/processed/reviews.parquet`) and DuckDB (`data/processed/reviews.duckdb`) with `product_summary` and `rating_distribution` SQL views.

## Legacy Synthetic Data Separation

- The original repository's `data/raw/reviews.csv` (2,000 Faker-generated rows with heuristic `helpful_votes`) was relocated to `data/synthetic/legacy_reviews.csv` to preserve Git history.
- Unit and integration tests use [`src/data/synthetic.py`](../../src/data/synthetic.py) strictly as fast, deterministic offline fixtures.
- **Policy:** Synthetic data is **never** used for training shipped models or reporting real-world benchmark results.
