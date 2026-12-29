"""Deep length-bias investigation, bucket diagnostics, ablation, and counterfactual suite."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.evaluation.metrics import evaluate_predictions
from src.features.engineering import FEATURE_SETS, FeatureTransformer, compute_targets
from src.logging_utils import configure_logging
from src.models.artifacts import load_artifact_bundle
from src.models.rankers import build_ranker
from src.preprocessing.gibberish import MarkovGibberishDetector
from src.preprocessing.text import TextPreprocessor
from src.ranking.splitter import split_by_product
from src.settings import load_yaml_config

logger = logging.getLogger(__name__)

# Direct size/length features tested in ablation
LENGTH_FEATURES: frozenset[str] = frozenset(
    {
        "word_count",
        "log_word_count",
        "char_count",
        "sentence_count",
        "title_word_count",
    }
)
# Features indirectly correlated with length (counts that grow with length)
LENGTH_PROXY_FEATURES: frozenset[str] = frozenset(
    {
        "tfidf_nnz",
        "tfidf_sum",
        "digit_count",
        "specificity_cue_count",
        "exclamation_count",
        "question_count",
    }
)

LENGTH_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("short_1_15", 0, 15),
    ("medium_16_40", 16, 40),
    ("long_41_100", 41, 100),
    ("very_long_101_plus", 101, 1_000_000),
)


def _bucket_name(wc: int) -> str:
    for name, lo, hi in LENGTH_BUCKETS:
        if lo <= wc <= hi:
            return name
    return "very_long_101_plus"


def _prep_split(df: pd.DataFrame, prep: TextPreprocessor) -> pd.DataFrame:
    prepped = pd.DataFrame([r.to_dict() for r in prep.preprocess_batch(df["review_text"].astype(str).tolist())])
    out = pd.concat([df.reset_index(drop=True), prepped.reset_index(drop=True)], axis=1)
    out = out[out["is_valid_for_ranking"]].reset_index(drop=True)
    if "helpful_votes" in out.columns:
        tg = compute_targets(out)
        for col in tg.columns:
            out[col] = tg[col].to_numpy()
    return out


def _safe_rho(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return 0.0
    corr, _ = spearmanr(a, b)
    return round(float(0.0 if np.isnan(corr) else corr), 4)


def run_length_bias_study(
    config_path: Path = Path("configs/default.yaml"),
    artifacts_dir: Path = Path("artifacts"),
    output_path: Path = Path("experiments/length_bias_analysis.json"),
) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    df = pd.read_parquet(Path(cfg["paths"]["processed_dir"]) / "reviews.parquet")
    split = split_by_product(df, random_state=int(cfg["split"]["random_seed"]))
    split.assert_disjoint()

    gib = MarkovGibberishDetector().fit(
        split.train["review_text"].astype(str).tolist(),
        quantile=float(cfg["preprocessing"]["gibberish_quantile"]),
        floor=float(cfg["preprocessing"]["gibberish_floor"]),
    )
    prep = TextPreprocessor(
        gibberish_detector=gib,
        langdetect_seed=int(cfg["preprocessing"]["langdetect_seed"]),
    )
    train_df = _prep_split(split.train, prep)
    val_df = _prep_split(split.val, prep)
    test_df = _prep_split(split.test, prep)

    fe = FeatureTransformer(reference_date=str(cfg["data"]["reference_date"]))
    X_tr = fe.fit_transform(train_df)
    X_va = fe.transform(val_df)
    X_te = fe.transform(test_df)

    # 1. Ground-truth relationship between review length and helpfulness (TRAIN + TEST)
    bucket_stats: list[dict[str, Any]] = []
    te_wc = X_te["word_count"].to_numpy(dtype=int)
    te_buckets = np.array([_bucket_name(int(w)) for w in te_wc])
    prod_bundle = load_artifact_bundle(artifacts_dir)
    prod_scores = prod_bundle.ranker.score(X_te[prod_bundle.manifest.feature_names])

    for b_name, lo, hi in LENGTH_BUCKETS:
        mask = te_buckets == b_name
        sub_df = test_df.loc[mask].reset_index(drop=True)
        sub_scores = prod_scores[mask]
        if sub_df.empty:
            continue
        # Within-bucket ranking quality (tests whether model ranks well WHEN length is controlled!)
        sub_eval = evaluate_predictions(
            sub_df, sub_scores, k_values=(5,), n_bootstrap=100, seed=42
        )
        # Share of top-5 recommendations per product coming from this bucket
        sub_m: dict[str, Any] = sub_eval["metrics"]  # type: ignore[assignment]
        bucket_stats.append(
            {
                "bucket": b_name,
                "word_range": f"{lo}-{hi if hi < 9999 else '+'}",
                "n_reviews": int(mask.sum()),
                "share_of_reviews": round(float(mask.mean()), 4),
                "nonzero_helpful_rate": round(float((sub_df["helpful_votes"] > 0).mean()), 4),
                "mean_helpful_votes": round(float(sub_df["helpful_votes"].mean()), 4),
                "p95_helpful_votes": round(float(np.percentile(sub_df["helpful_votes"], 95)), 2),
                "mean_pred_score": round(float(sub_scores.mean()), 4),
                "within_bucket_ndcg@5": sub_m["ndcg@5"],
                "within_bucket_pairwise_acc": sub_m["pairwise_acc"],
                "within_bucket_rho": sub_m["spearman"],
                "within_bucket_products": sub_eval["products_evaluated"],
            }
        )

    # Top-5 composition vs overall dataset composition
    top5_buckets: list[str] = []
    short_vs_long_wins = 0
    short_vs_long_total = 0
    true_short_beats_long = 0
    true_short_long_total = 0

    for _, grp_idx in test_df.groupby("product_id").groups.items():
        idxs = np.asarray(list(grp_idx), dtype=int)
        if len(idxs) < 2:
            continue
        order = idxs[np.argsort(-prod_scores[idxs], kind="mergesort")]
        for i in order[: min(5, len(order))]:
            top5_buckets.append(str(te_buckets[i]))

        shorts = idxs[te_wc[idxs] <= 15]
        longs = idxs[te_wc[idxs] >= 41]
        for s in shorts:
            for lg in longs:
                short_vs_long_total += 1
                if prod_scores[s] > prod_scores[lg]:
                    short_vs_long_wins += 1
                if test_df.iloc[s]["helpful_votes"] != test_df.iloc[lg]["helpful_votes"]:
                    true_short_long_total += 1
                    if test_df.iloc[s]["helpful_votes"] > test_df.iloc[lg]["helpful_votes"]:
                        true_short_beats_long += 1

    top5_dist = pd.Series(top5_buckets).value_counts(normalize=True).to_dict()
    for row in bucket_stats:
        row["share_of_model_top5"] = round(float(top5_dist.get(row["bucket"], 0.0)), 4)

    # 2. Controlled Feature Ablation (testing raw length vs proxy counts vs rate-only features!)
    base_cols = list(FEATURE_SETS["text_plus_meta"])
    ablation_sets = {
        "full_text_plus_meta": base_cols,
        "no_direct_length": [c for c in base_cols if c not in LENGTH_FEATURES],
        "no_length_or_proxies": [
            c for c in base_cols if c not in LENGTH_FEATURES and c not in LENGTH_PROXY_FEATURES
        ],
        "word_count_only": ["word_count"],
        "rates_and_sentiment_only": [
            "unique_word_ratio", "long_word_ratio", "caps_ratio", "specificity_cue_ratio",
            "flesch_reading_ease", "flesch_kincaid_grade", "avg_word_length", "avg_sentence_length",
            "sentiment_compound", "sentiment_abs_compound", "sentiment_pos", "sentiment_neu",
            "sentiment_neg", "sentiment_subjectivity", "sentiment_balance", "first_person_ratio",
            "tfidf_mean_nonzero", "tfidf_max", "product_cosine_sim",
            "rating", "rating_extremity", "rating_deviation_from_product",
            "verified_purchase", "has_images",
        ],
    }

    ablation_results: list[dict[str, Any]] = []
    for model_name in ("lightgbm_lambdamart", "logistic_pairwise"):
        for set_name, cols in ablation_sets.items():
            m_cfg = dict(cfg["models"][model_name])
            ranker = build_ranker(model_name, m_cfg)
            ranker.fit(
                X_tr[cols], train_df["relevance_grade"], train_df["log_helpful_votes"], train_df["product_id"],
                X_val=X_va[cols], y_grade_val=val_df["relevance_grade"], y_cont_val=val_df["log_helpful_votes"],
                groups_val=val_df["product_id"],
            )
            preds = ranker.score(X_te[cols])
            ev = evaluate_predictions(test_df, preds, k_values=(5, 10), n_bootstrap=200, seed=42)
            ab_m: dict[str, Any] = ev["metrics"]  # type: ignore[assignment]
            ablation_results.append(
                {
                    "model": model_name,
                    "feature_set": set_name,
                    "n_features": len(cols),
                    "ndcg@5": ab_m["ndcg@5"],
                    "ndcg@10": ab_m["ndcg@10"],
                    "pairwise_acc": ab_m["pairwise_acc"],
                    "spearman_true": ab_m["spearman"],
                    "pred_vs_word_count": _safe_rho(preds, te_wc.astype(float)),
                }
            )

    # 3. Counterfactual probe: concise informative review vs padded repetitive filler review!
    cf_reviews = [
        {
            "review_id": "cf_concise_specific",
            "product_id": "P_CF",
            "title": "Solid serum",
            "review_text": (
                "Absorbs fast on sensitive skin with zero residue. Glass dropper never leaks. "
                "Pump lasted 6 months with daily use. Slight citrus scent fades in 2 minutes."
            ),
            "rating": 4,
            "verified_purchase": True,
            "has_images": False,
            "review_date": "2023-08-15",
        },
        {
            "review_id": "cf_filler_repeated",
            "product_id": "P_CF",
            "title": "Great",
            "review_text": (
                "Really great product and I really love it so much. " * 14
            ).strip(),
            "rating": 5,
            "verified_purchase": True,
            "has_images": False,
            "review_date": "2023-08-15",
        },
        {
            "review_id": "cf_short_generic",
            "product_id": "P_CF",
            "title": "Good",
            "review_text": "Works well, would buy again.",
            "rating": 5,
            "verified_purchase": True,
            "has_images": False,
            "review_date": "2023-08-15",
        },
        {
            "review_id": "cf_detailed_critical",
            "product_id": "P_CF",
            "title": "Cracked seal after 3 days",
            "review_text": (
                "Arrived without a tamper seal and leaked inside the shipping box. "
                "Pump cracked after three days of normal bathroom use. "
                "Texture felt sticky on dry skin and caused mild redness after 24 hours."
            ),
            "rating": 1,
            "verified_purchase": True,
            "has_images": False,
            "review_date": "2023-08-15",
        },
        {
            "review_id": "cf_concise_padded_with_neutral_tail",
            "product_id": "P_CF",
            "title": "Solid serum",
            "review_text": (
                "Absorbs fast on sensitive skin with zero residue. Glass dropper never leaks. "
                "Pump lasted 6 months with daily use. Slight citrus scent fades in 2 minutes. "
                "I ordered this on Tuesday and the box arrived in the mailbox on Friday afternoon. "
                "My cousin saw the box sitting on the counter and asked what I had purchased online that week. "
                "Anyway I put it away on the top shelf next to the towels before dinner."
            ),
            "rating": 4,
            "verified_purchase": True,
            "has_images": False,
            "review_date": "2023-08-15",
        },
    ]
    cf_df = _prep_split(pd.DataFrame(cf_reviews), prep)
    X_cf = prod_bundle.feature_transformer.transform(cf_df)
    cf_scores = prod_bundle.ranker.score(X_cf[prod_bundle.manifest.feature_names])
    counterfactuals = []
    for i, r in cf_df.iterrows():
        counterfactuals.append(
            {
                "review_id": r["review_id"],
                "word_count": int(X_cf.iloc[i]["word_count"]),
                "unique_word_ratio": round(float(X_cf.iloc[i]["unique_word_ratio"]), 4),
                "specificity_cue_count": int(X_cf.iloc[i]["specificity_cue_count"]),
                "raw_score": round(float(cf_scores[i]), 4),
            }
        )
    counterfactuals.sort(key=lambda x: -x["raw_score"])

    # Also evaluate LogisticPairwise trained on `rates_and_sentiment_only` on the exact same counterfactuals!
    rate_cols = ablation_sets["rates_and_sentiment_only"]
    lp_rate = build_ranker("logistic_pairwise", dict(cfg["models"]["logistic_pairwise"]))
    lp_rate.fit(X_tr[rate_cols], train_df["relevance_grade"], train_df["log_helpful_votes"], train_df["product_id"])
    cf_rate_scores = lp_rate.score(X_cf[rate_cols])
    counterfactuals_rates = sorted(
        [
            {
                "review_id": cf_df.iloc[i]["review_id"],
                "word_count": int(X_cf.iloc[i]["word_count"]),
                "raw_score": round(float(cf_rate_scores[i]), 4),
            }
            for i in range(len(cf_df))
        ],
        key=lambda x: -x["raw_score"],
    )

    report = {
        "dataset": "amazon_reviews_2023_all_beauty",
        "test_rows": len(test_df),
        "true_helpful_vs_word_count_rho": _safe_rho(
            test_df["log_helpful_votes"].to_numpy(dtype=float), te_wc.astype(float)
        ),
        "prod_model_vs_word_count_rho": _safe_rho(prod_scores, te_wc.astype(float)),
        "short_vs_long_rates": {
            "true_short_beats_long_rate": round(true_short_beats_long / max(1, true_short_long_total), 4),
            "true_short_vs_long_pairs": true_short_long_total,
            "model_short_ranks_above_long_rate": round(short_vs_long_wins / max(1, short_vs_long_total), 4),
            "model_short_vs_long_pairs": short_vs_long_total,
        },
        "length_buckets": bucket_stats,
        "ablation": ablation_results,
        "counterfactuals_production_lambdamart": counterfactuals,
        "counterfactuals_logistic_rates_only": counterfactuals_rates,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved length-bias study to %s", output_path)
    return report


if __name__ == "__main__":
    configure_logging(level="INFO", json_format=False)
    rep = run_length_bias_study()
    print(json.dumps(rep, indent=2))
