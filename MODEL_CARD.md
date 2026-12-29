# Model Card — Ecommerce Review Ranker (v2.0)

## Model Details

- **Active Artifact Bundle:** `v2.0.0-20261229163514-dfff47` (`artifacts/manifest.json`)
- **Model Family:** `lightgbm_lambdamart` (listwise/pairwise GBDT, `objective=lambdarank`, `label_gain=[0,1,3,7]`)
- **Feature Set:** `text_plus_meta` (38 cold-start features — **excludes community votes and review age**)
- **Selection Criterion:** Validation-set macro `NDCG@5` (zero test-set peeking)
- **Explainability:** Native exact TreeSHAP feature contributions (`pred_contrib=True`)
- **Dataset:** Amazon Reviews 2023 — `All_Beauty` (McAuley Lab, UCSD), 24,689 curated reviews across 1,500 products (`01c2d2c1674880af...`)
- **License:** MIT (code); public academic research dataset (data)

## Intended Use

- **Primary Use:** Cold-start ordering of newly submitted English-language ecommerce product reviews **within a single product** to surface detailed, specific, and balanced feedback ahead of low-effort praise or spam.
- **Out-of-Scope / Non-Intended Use:**
  - Cross-product quality comparison (comparing review scores across unrelated products).
  - Fake-review / fraud / bot detection or reviewer credit scoring.
  - Non-English review ranking without retraining language-specific features and corpora.
  - High-stakes automated moderation or content removal decisions without human review.

## Target Definition & Leakage Controls

- **Target:** Community `helpful_votes` count mapped to graded relevance (`0`: 0 votes, `1`: 1 vote, `2`: 2–4 votes, `3`: ≥5 votes) and continuous `log1p(helpful_votes)`.
- **Leakage Guardrails:** `helpful_votes`, `total_votes`, `helpful_ratio`, `log_votes`, and all target columns are blocked via `assert_no_target_leakage()` and rejected at API ingress (`extra="forbid"`).
- **Split Integrity:** `GroupShuffleSplit` strictly by `product_id` (`train=1,050`, `val=225`, `test=225` products) executed **prior** to fitting gibberish calibration, TF-IDF, or pairwise generation.

## Quantitative Performance (Held-Out Unseen Products)

| Metric | Production (`lightgbm_lambdamart`, `text_plus_meta`) | Strong Linear Ref (`logistic_pairwise`, `text_plus_meta`) | Length Baseline | Random Baseline |
|---|---:|---:|---:|---:|
| Validation NDCG@5 | **0.5632** | 0.5464 | — | — |
| Test NDCG@5 [95% CI] | 0.5418 [0.4982, 0.5876] | **0.5616** [0.5209, 0.6033] | 0.5287 | 0.3062 |
| Test NDCG@10 | 0.6131 | **0.6274** | 0.6093 | 0.4262 |
| Test Pairwise Accuracy | 0.6959 | **0.7311** | 0.7089 | 0.5225 |

## Bias & Diagnostic Profile

| Diagnostic | Overall Test Set | Model Top-5 | Correlation (Spearman ρ) |
|---|---:|---:|---:|
| Mean star rating | 4.0323 | 3.8116 | `pred vs rating = -0.1639` |
| Critical review share (≤ 2★) | 18.69% | 22.76% | Slightly surfaces helpful critical reviews |
| Mean word count | 34.71 | 60.87 | `pred vs word_count = +0.8108` *(length preference)* |
| Review age (days) | — | — | **`pred vs review_age_days = -0.0578`** *(exposure bias eliminated!)* |
| Verified purchase | — | — | `pred vs verified_purchase = -0.2014` |

**Top Feature Importances (Gain):** `word_count` (0.635), `has_images` (0.072), `product_cosine_sim` (0.044), `caps_ratio` (0.040), `sentiment_neu` (0.034), `digit_count` (0.030), `sentiment_abs_compound` (0.025), `rating_deviation_from_product` (0.024).

## Known Limitations & Recommendations

1. **Length Bias:** The model relies strongly on review length (`pred vs word_count = 0.8108`, echoing real voter behavior `true_votes vs word_count = 0.2469`). Verbose, low-signal filler text may rank above concise, insightful reviews.
2. **Validation-vs-Test Variance:** Single-split early-stopped `lightgbm_lambdamart` outperformed `logistic_pairwise` on validation (`0.5632` vs `0.5464`) but trailed on test (`0.5418` vs `0.5616`). Next iteration should adopt **5-fold `GroupKFold` cross-validation** and consider promoting `logistic_pairwise` if CV confirms lower variance.
3. **Single-Domain Corpus:** Trained exclusively on Amazon `All_Beauty`. Cross-category transfer (e.g., Electronics, Apparel, Books) requires domain evaluation and recalibration.
4. **No Downvote Signal:** Amazon Reviews 2023 exposes positive `helpful_vote` counts without total impressions or unhelpful downvotes, creating zero-inflation (76.5% zeros).
5. **English-Only Ranking:** Non-English and gibberish reviews are explicitly filtered and placed last with `exclusion_reason` rather than semantically ranked.
