"""Counterfactual, anti-repetition-spam, and O(N) mathematical equivalence tests."""

from __future__ import annotations

import pandas as pd
import pytest
from src.features.engineering import FEATURE_SETS, FeatureTransformer, compute_targets
from src.inference.service import InferenceService
from src.models.rankers import build_ranker
from src.preprocessing.text import TextPreprocessor

pytestmark = pytest.mark.ml


def test_repetition_spam_is_flagged_while_concise_review_passes() -> None:
    prep = TextPreprocessor(enable_langdetect=False)
    filler = ("Really great product and I really love it so much. " * 14).strip()
    concise = (
        "Absorbs fast on sensitive skin with zero residue. Glass dropper never leaks. "
        "Pump lasted 6 months with daily use. Slight citrus scent fades in 2 minutes."
    )
    res_filler = prep.preprocess_review(filler)
    res_concise = prep.preprocess_review(concise)

    assert res_filler.is_repetition_spam is True
    assert res_filler.is_valid_for_ranking is False
    assert res_concise.is_repetition_spam is False
    assert res_concise.is_valid_for_ranking is True


def test_logistic_pairwise_exact_on_equivalence_to_full_pairwise(
    synthetic_df: pd.DataFrame,
) -> None:
    """Verify O(N) utility score w^T x induces the exact same ordering as full P(A > B)."""
    fe = FeatureTransformer(tfidf_max_features=100, tfidf_min_df=1)
    X = fe.fit_transform(synthetic_df)[list(FEATURE_SETS["text_plus_meta"])]
    tg = compute_targets(synthetic_df)
    lp = build_ranker("logistic_pairwise", {"C": 1.0, "max_pairs_per_product": 40, "random_state": 42})
    lp.fit(X, tg["relevance_grade"], tg["log_helpful_votes"], synthetic_df["product_id"])

    subset = X.iloc[:10]
    u = lp.score(subset)
    scaled = lp.scaler.transform(lp.imputer.transform(subset))
    # Verify antisymmetry: P(A > B) + P(B > A) == 1.0 exactly (fit_intercept=False)
    for i in range(len(subset)):
        for j in range(i + 1, len(subset)):
            p_ab = float(lp.clf.predict_proba((scaled[i] - scaled[j])[None, :])[0, 1])
            p_ba = float(lp.clf.predict_proba((scaled[j] - scaled[i])[None, :])[0, 1])
            assert p_ab + p_ba == pytest.approx(1.0, abs=1e-9)
            assert (p_ab > 0.5) == (u[i] > u[j]) or abs(u[i] - u[j]) < 1e-12


def test_inference_ranks_concise_specific_above_repetitive_filler(
    trained_test_artifacts,
) -> None:
    svc = InferenceService(artifacts_dir=trained_test_artifacts, verify_checksums=True, enable_langdetect=False)
    svc.load()
    out = svc.rank_product_reviews(
        [
            {
                "review_id": "filler",
                "product_id": "P_CF",
                "title": "Great",
                "review_text": ("Really great product and I really love it so much. " * 14).strip(),
                "rating": 5,
            },
            {
                "review_id": "concise",
                "product_id": "P_CF",
                "title": "Solid serum",
                "review_text": (
                    "Absorbs fast on sensitive skin with zero residue. Glass dropper never leaks. "
                    "Pump lasted 6 months with daily use. Slight citrus scent fades in 2 minutes."
                ),
                "rating": 4,
            },
        ]
    )
    ranked = out["ranked_reviews"]
    assert ranked[0]["review_id"] == "concise"
    assert ranked[1]["review_id"] == "filler"
    assert ranked[1]["exclusion_reason"] == "repetition_spam"
    assert ranked[1]["ranking_score"] == 0.0
