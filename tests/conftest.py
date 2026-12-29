"""Shared pytest fixtures using isolated synthetic data (never real benchmark claims)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from src.data.synthetic import make_synthetic_fixture
from src.features.engineering import FEATURE_SETS, FeatureTransformer, compute_targets
from src.models.artifacts import save_artifact_bundle
from src.models.rankers import build_ranker
from src.preprocessing.gibberish import MarkovGibberishDetector
from src.preprocessing.text import TextPreprocessor
from src.ranking.splitter import split_by_product


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return make_synthetic_fixture(n_products=18, reviews_per_product=12, seed=7)


@pytest.fixture(scope="session")
def trained_test_artifacts(tmp_path_factory: pytest.TempPathFactory, synthetic_df: pd.DataFrame) -> Path:
    """Train a tiny verified LightGBM LambdaMART bundle in a temp directory for API/service tests."""
    art_dir = tmp_path_factory.mktemp("test_artifacts")
    split = split_by_product(synthetic_df, random_state=7)

    gib = MarkovGibberishDetector().fit(split.train["review_text"].tolist())
    prep = TextPreprocessor(gibberish_detector=gib, enable_langdetect=False)

    def _prep(df: pd.DataFrame) -> pd.DataFrame:
        p = pd.DataFrame([r.to_dict() for r in prep.preprocess_batch(df["review_text"].tolist())])
        out = pd.concat([df.reset_index(drop=True), p.reset_index(drop=True)], axis=1)
        out = out[out["is_valid_for_ranking"]].reset_index(drop=True)
        tg = compute_targets(out)
        for col in tg.columns:
            out[col] = tg[col].to_numpy()
        return out

    train_df = _prep(split.train)
    val_df = _prep(split.val)

    fe = FeatureTransformer(tfidf_max_features=200, tfidf_min_df=1, reference_date="2023-10-01")
    X_tr = fe.fit_transform(train_df)
    X_va = fe.transform(val_df)
    cols = list(FEATURE_SETS["full_cold_start"])

    ranker = build_ranker(
        "lightgbm_lambdamart",
        {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5, "random_state": 7},
    )
    ranker.fit(
        X_tr[cols],
        train_df["relevance_grade"],
        train_df["log_helpful_votes"],
        train_df["product_id"],
        X_val=X_va[cols],
        y_grade_val=val_df["relevance_grade"],
        groups_val=val_df["product_id"],
    )

    save_artifact_bundle(
        art_dir,
        ranker=ranker,
        feature_transformer=fe,
        gibberish_detector=gib,
        model_version="test-v2",
        feature_set_name="full_cold_start",
        feature_names=cols,
        reference_date="2023-10-01",
        random_seed=7,
        dataset_name="synthetic_test_fixture",
        dataset_sha256="0" * 64,
        metrics_summary={"ndcg@5": 0.5},
    )
    return art_dir
