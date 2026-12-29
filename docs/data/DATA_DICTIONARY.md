# Data Dictionary

Canonical schema for curated ecommerce review records (`data/processed/reviews.parquet` and DuckDB `reviews` table).

## Core Review Fields

| Column | Type | Nullable | Constraints / Domain | Description | Cold-Start Feature Allowed? |
|---|---|---|---|---|---|
| `review_id` | `string` | No | Unique, 24-char SHA-256 hex | Deterministic ID derived from `parent_asin\|user_id\|timestamp\|text[:120]` | No (identifier) |
| `product_id` | `string` | No | Non-empty (`parent_asin`) | Product identifier defining ranking group boundary | Grouping key only |
| `user_id` | `string` | No | Non-empty | Reviewer identifier (hashed/anonymized by source dataset) | No (identifier) |
| `title` | `string` | No | May be empty `""` | Short review headline | Yes (text features) |
| `review_text` | `string` | No | Non-empty after trimming | Raw review body text | Yes (text features) |
| `rating` | `int64` | No | `[1, 5]` | Star rating submitted with the review | Yes (`text_plus_meta`, `full_cold_start`) |
| `helpful_votes` | `int64` | No | `>= 0` | Community "helpful" upvote count (Amazon Reviews 2023 omits downvotes/total votes) | **NO — TARGET ONLY** |
| `verified_purchase` | `bool` | No | `true` / `false` | Whether the platform verified a purchase | Yes (`text_plus_meta`, `full_cold_start`) |
| `has_images` | `bool` | No | `true` / `false` | Whether the reviewer attached image(s) | Yes (`text_plus_meta`, `full_cold_start`) |
| `review_timestamp_ms` | `int64` | No | Unix epoch ms `> 0` | Original submission timestamp | Yes (converted to `review_age_days` in `full_cold_start`) |
| `review_date` | `string` | No | ISO-8601 `YYYY-MM-DD` | UTC calendar date derived from `review_timestamp_ms` | Yes (relative to fixed `reference_date`) |
| `source` | `string` | No | e.g. `amazon_reviews_2023_all_beauty` | Source dataset tag (`synthetic_fixture` strictly reserved for tests) | No (lineage) |

## Derived Target Columns (Strictly Excluded From Features)

| Column | Formula / Mapping | Used For |
|---|---|---|
| `log_helpful_votes` | `log1p(helpful_votes)` | Pointwise regression, pairwise ordering, Spearman, `ndcg_log@K` |
| `relevance_grade` | `0` if 0 votes; `1` if 1 vote; `2` if 2–4 votes; `3` if ≥5 votes | LightGBM LambdaMART (`label_gain=[0,1,3,7]`), graded `NDCG@K` |
| `binary_relevant` | `1` if `helpful_votes >= 1` else `0` | `MAP@K`, `MRR`, `Precision@K`, `Recall@K` |

## Leakage Guardrail

All feature matrices are validated by [`assert_no_target_leakage`](../../src/features/engineering.py), which raises `ValueError` if any column in `FORBIDDEN_FEATURE_COLUMNS` (`helpful_votes`, `helpful_vote`, `total_votes`, `helpful_ratio`, `log_votes`, `log_helpful_votes`, `relevance_score`, `relevance_grade`, `binary_relevant`, `target`, `label`) is ever present.
