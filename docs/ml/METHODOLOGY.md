# Machine Learning & Learning-to-Rank Methodology

## 1. Why v1.0 Was Invalid

The original repository (`master @ d306a4e`) suffered from four invalidating methodological flaws:
1. **Direct target leakage:** `log_votes` entered both `relevance_score` and the feature vector.
2. **Batch-dependent target scaling:** `log_votes / (log_votes.max() + 1)` shifted target semantics depending on batch contents.
3. **Pairwise split leakage:** All pairs were materialized across the entire dataset before random `train_test_split`, placing the same reviews and products in both train and test.
4. **Synthetic heuristic target:** Training on Faker-generated reviews where helpfulness was programmatically keyed to `len(text.split()) > 30`.

## 2. v2.0 Leakage-Safe Experimental Protocol

1. **Real Public Benchmark:** 24,689 reviews across 1,500 distinct products from McAuley Lab **Amazon Reviews 2023 (`All_Beauty`)**.
2. **Exact Group Splitting:** `GroupShuffleSplit` on `product_id` (1,050 train / 225 val / 225 test products) executed **first**. Automated `assert_disjoint()` confirms zero product and zero review overlap.
3. **Train-Only Fitting:** `MarkovGibberishDetector` (empirical threshold `-3.1577`), `TfidfVectorizer` (5,000 max unigrams+bigrams, `min_df=3`, sublinear TF), `SimpleImputer`, and `StandardScaler` are fitted strictly on training reviews.
4. **Target Formulation:**
   - Graded relevance for LambdaMART & graded NDCG: `0` (0 votes), `1` (1 vote), `2` (2–4 votes), `3` (≥5 votes).
   - Continuous target for regression/pairwise/Spearman: `log1p(helpful_votes)`.
   - Binary target for MAP@K, MRR, P@K, R@K: `helpful_votes >= 1`.
5. **Bounded Vectorized Pairwise Construction:** Within-product pairs (`max_pairs_per_product=120`) oriented randomly for exact ~50/50 antisymmetric class balance. For `LogisticPairwiseRanker` (`fit_intercept=False`), learned weights induce exact O(N) utility scoring `w^T x`. For `RandomForestPairwiseRanker`, inference scores against a deterministic bank of 24 anchor reviews (`O(N · K)`).
6. **Evaluation Rigor:** Every metric (`NDCG@5/10`, `ndcg_log@5/10`, `MAP@5/10`, `MRR`, `Precision@5/10`, `Recall@5/10`, `Pairwise Accuracy`, `Spearman ρ`) is computed **per product** and macro-averaged with 500-resample bootstrap 95% CIs.
7. **Model Selection Discipline:** Winning model is selected strictly by **validation `NDCG@5`**, never test set performance.

## 3. Key Scientific Findings

### Finding A — Recency Sorting Fails Severely for Helpfulness
`recency_newest_first` achieves only `NDCG@5 = 0.1089` (Spearman `ρ = -0.2992`), worse than random (`0.3062`), because newer reviews have had near-zero time to accumulate votes.

### Finding B — First-Mover Exposure Bias Quantified
Comparing `full_cold_start` (includes `review_age_days`) vs `text_plus_meta` (no age, no votes):
- Adding `review_age_days` boosted offline test `NDCG@5` from `0.5616 → 0.6130` (`+0.0514`), **but** raised `pred_vs_review_age_days` correlation from **`-0.0578` → `+0.8521`**.
- Shipping an age-dependent ranker would permanently suppress newly submitted, detailed reviews. Therefore `text_plus_meta` was selected as the production feature set.

### Finding C — Linear Pairwise LTR vs GBDT LambdaMART Under Sparsity
With 76.5% zero-vote sparsity and only 1,050 training product groups, `logistic_pairwise` showed lower validation-to-test variance (`0.5464 → 0.5616`) than single-split early-stopped `lightgbm_lambdamart` (`0.5632 → 0.5418`). Future work should adopt **5-fold `GroupKFold` CV** and evaluate calibrated hybrid ensembles.

## 4. Feature Groups

- **`text_only` (33):** Length/word/char/sentence stats, type-token diversity, long-word ratio, punctuation/caps, numeric specificity & domain cue counts, pure-Python Flesch Reading Ease & FK Grade, VADER sentiment/subjectivity/balance, first-person pronoun ratio, sparse CSR TF-IDF (`nnz`, `sum`, `mean_nonzero`, `max`), product TF-IDF centroid cosine similarity, noise flags.
- **`text_plus_meta` (38, production):** Adds `rating`, `rating_extremity`, `rating_deviation_from_product`, `verified_purchase`, `has_images`.
- **`full_cold_start` (40, ablation only):** Adds `review_age_days`, `log_review_age_days`.
