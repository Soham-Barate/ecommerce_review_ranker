# Model Card — Ecommerce Review Ranker (v2.0)

## Model Details

- **Active Artifact Bundle:** `v2.0.0-20261229170205-a1db23` (`artifacts/manifest.json`)
- **Model Family:** `logistic_pairwise` (L2-regularized antisymmetric linear pairwise LTR, `fit_intercept=False` → exact O(N) utility scoring `w^T x`)
- **Feature Set:** `text_plus_meta` (38 cold-start features — **excludes community votes and review age**)
- **Selection Criterion:** **5-fold `GroupKFold` CV** on 1,275 dev products (225 held-out test products untouched)
- **Explainability:** Exact additive linear feature contributions (`x_scaled * w`)
- **Training Domain:** Amazon Reviews 2023 — `All_Beauty` (24,689 curated reviews / 1,500 products)
- **Cross-Domain Validation:** Zero-shot evaluated on Amazon Reviews 2023 — `Appliances` (5,992 valid reviews / 350 products)

## Intended Use & Non-Use

- **Intended:** Cold-start ordering of English ecommerce product reviews **within a single product** to elevate detailed, specific, balanced feedback over low-effort praise, gibberish, or repetitive filler spam.
- **Not Intended:** Cross-product scoring, fraud/bot detection, non-English ranking without retraining, or automated moderation without human review.

## Performance Summary

| Evaluation Setting | `logistic_pairwise` *(shipped)* | `lightgbm_lambdamart` *(ablation ref)* | `word_count_only` | Random |
|---|---:|---:|---:|---:|
| **5-Fold `GroupKFold` CV** (1,275 dev products) | **`0.5629 ± 0.0183`** (wins `3/5`, rank `1.40`) | `0.5310 ± 0.0137` (wins `0/5`, rank `4.40`) | — | — |
| **Held-Out `All_Beauty` Test** (225 unseen products) | **`0.5616`** (`[0.5209, 0.6033]`, PairAcc `0.7311`) | `0.5418` (`PairAcc 0.6959`) | `0.5287` | `0.3062` |
| **Zero-Shot `Appliances`** (350 unseen products) | **`0.6580`** (`[0.6233, 0.6941]`, PairAcc `0.8032`) | `0.6147` (`PairAcc 0.7688`) | `0.6254` | `0.2619` |

## Bias, Safety & Known Limitations

1. **Exposure Bias Mitigated:** Excluding `review_age_days` eliminated historical first-mover confounding (`+0.8521 → -0.0578` on age-free `text_plus_meta`).
2. **Length Bias Diagnosed & Hardened:** Ground-truth voters strongly reward longer reviews (`101+` words average `14.9×` more helpful votes than `0–15` words). However, counterfactual tests exposed repetitive filler exploits; adding `is_repetition_spam` (`len >= 25` and `unique_ratio < 0.25`) blocks keyword-stuffed spam (`0.004%` real-data false positive rate). Non-repetitive irrelevant padding remains a residual limitation.
3. **Single-Domain Training:** Despite strong zero-shot transfer to `Appliances` (`+0.0326` over `word_count_only`), domain-specific calibration is recommended for markedly different categories (e.g., Digital Media, Books).
4. **No Downvote Signal:** Amazon Reviews 2023 provides nonnegative `helpful_vote` counts without impressions/downvotes (76.5% zeros in `All_Beauty`).
5. **Runtime Security:** Exact linear scoring removes LightGBM SHAP C++ execution from the serving path; SHA-256 `manifest.json` protects all artifacts.
