"""ML methodology tests: target leakage prevention, product splitting, metrics, reproducibility."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from src.data.contracts import FORBIDDEN_FEATURE_COLUMNS
from src.evaluation.metrics import (
    average_precision_at_k,
    evaluate_predictions,
    ndcg_at_k,
    pairwise_concordance,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.features.engineering import (
    FEATURE_SETS,
    FeatureTransformer,
    assert_no_target_leakage,
    compute_targets,
)
from src.models.rankers import build_ranker
from src.ranking.pairwise import build_balanced_pairs
from src.ranking.splitter import split_by_product

pytestmark = pytest.mark.ml


def test_no_forbidden_target_columns_in_any_feature_set() -> None:
    for name, cols in FEATURE_SETS.items():
        assert_no_target_leakage(cols)
        assert not (set(cols) & FORBIDDEN_FEATURE_COLUMNS), f"Leak in {name}"

    with pytest.raises(ValueError, match="Target leakage"):
        assert_no_target_leakage(["word_count", "log_votes"])
    with pytest.raises(ValueError, match="Target leakage"):
        assert_no_target_leakage(["helpful_votes", "rating"])


def test_feature_transformer_handles_non_contiguous_indices_without_nan(
    synthetic_df: pd.DataFrame,
) -> None:
    # Simulate filtering out rows so index has gaps (regression test for old pd.concat bug)
    filtered = synthetic_df.iloc[::2].copy()
    assert not filtered.index.is_monotonic_increasing or (filtered.index.to_numpy()[1] - filtered.index.to_numpy()[0] == 2)
    fe = FeatureTransformer(tfidf_max_features=100, tfidf_min_df=1)
    X = fe.fit_transform(filtered)
    assert list(X.index) == list(filtered.index)
    assert not X.isna().any().any()


def test_product_split_has_zero_product_and_review_overlap(synthetic_df: pd.DataFrame) -> None:
    split = split_by_product(synthetic_df, random_state=42)
    split.assert_disjoint()
    assert len(split.train) + len(split.val) + len(split.test) == len(synthetic_df)
    assert set(split.train["product_id"]).isdisjoint(set(split.val["product_id"]))
    assert set(split.train["product_id"]).isdisjoint(set(split.test["product_id"]))
    assert set(split.val["product_id"]).isdisjoint(set(split.test["product_id"]))


def test_ranking_metrics_match_analytical_values() -> None:
    # Perfect ordering yields NDCG=1, MRR=1, P@2=1, R@2=1, PairAcc=1
    assert ndcg_at_k(np.array([3, 2, 1, 0]), k=4) == pytest.approx(1.0)
    assert ndcg_at_k(np.array([0, 0, 0]), k=3) != ndcg_at_k(np.array([0, 0, 0]), k=3)  # NaN
    # Reversed ordering yields NDCG < 1
    assert ndcg_at_k(np.array([0, 1, 2, 3]), k=4) < 0.7

    binary = np.array([0, 1, 0, 1])
    assert reciprocal_rank(binary) == pytest.approx(0.5)
    assert precision_at_k(binary, 2) == pytest.approx(0.5)
    assert recall_at_k(binary, 2) == pytest.approx(0.5)
    assert average_precision_at_k(binary, 4) == pytest.approx((0.5 + 0.5) / 2.0)

    assert pairwise_concordance(np.array([3, 2, 1]), np.array([0.9, 0.5, 0.1])) == pytest.approx(1.0)
    assert pairwise_concordance(np.array([3, 2, 1]), np.array([0.1, 0.5, 0.9])) == pytest.approx(0.0)


def test_evaluate_predictions_returns_valid_cis(synthetic_df: pd.DataFrame) -> None:
    df = synthetic_df.copy()
    tg = compute_targets(df)
    for col in tg.columns:
        df[col] = tg[col].to_numpy()

    oracle = evaluate_predictions(
        df, df["helpful_votes"].to_numpy(dtype=float), k_values=(5, 10), n_bootstrap=100
    )
    assert oracle["metrics"]["ndcg@5"] == pytest.approx(1.0)
    assert oracle["metrics"]["pairwise_acc"] == pytest.approx(1.0)
    lo, hi = oracle["ci_95"]["ndcg@5"]
    assert lo <= oracle["metrics"]["ndcg@5"] <= hi


def test_pairwise_builder_is_balanced_and_bounded(synthetic_df: pd.DataFrame) -> None:
    fe = FeatureTransformer(tfidf_max_features=100, tfidf_min_df=1)
    X = fe.fit_transform(synthetic_df)[list(FEATURE_SETS["text_only"])]
    tg = compute_targets(synthetic_df)
    X_diff, y_pair, groups = build_balanced_pairs(
        X, tg["log_helpful_votes"], synthetic_df["product_id"], max_pairs_per_product=20, random_state=42
    )
    assert X_diff.shape[0] == len(y_pair) == len(groups)
    assert len(y_pair) > 0
    pos_rate = float(np.mean(y_pair))
    assert 0.35 <= pos_rate <= 0.65


def test_lambdamart_training_is_deterministic_with_fixed_seed(synthetic_df: pd.DataFrame) -> None:
    split = split_by_product(synthetic_df, random_state=42)
    fe = FeatureTransformer(tfidf_max_features=100, tfidf_min_df=1)
    X_tr = fe.fit_transform(split.train)[list(FEATURE_SETS["full_cold_start"])]
    X_te = fe.transform(split.test)[list(FEATURE_SETS["full_cold_start"])]
    tg_tr = compute_targets(split.train)

    r1 = build_ranker("lightgbm_lambdamart", {"n_estimators": 20, "min_child_samples": 5, "random_state": 42})
    r2 = build_ranker("lightgbm_lambdamart", {"n_estimators": 20, "min_child_samples": 5, "random_state": 42})
    r1.fit(X_tr, tg_tr["relevance_grade"], tg_tr["log_helpful_votes"], split.train["product_id"])
    r2.fit(X_tr, tg_tr["relevance_grade"], tg_tr["log_helpful_votes"], split.train["product_id"])

    s1 = r1.score(X_te)
    s2 = r2.score(X_te)
    np.testing.assert_allclose(s1, s2, rtol=1e-7, atol=1e-7)
