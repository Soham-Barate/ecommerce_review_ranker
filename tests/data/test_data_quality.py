"""Data contract, DuckDB quality profiling, and fail-fast quality gate tests."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError
from src.data.contracts import ReviewRecord
from src.data.ingestion import sample_product_groups
from src.validation.gates import DataQualityGateError, evaluate_quality_gates
from src.validation.quality import compute_quality_report

pytestmark = pytest.mark.data


def test_review_record_contract_validation() -> None:
    valid = ReviewRecord(
        review_id="r1",
        product_id="p1",
        review_text="Works great after one week of use.",
        rating=5,
        helpful_votes=3,
        total_votes=5,
        review_date="2023-07-01",
    )
    assert valid.rating == 5

    with pytest.raises(ValidationError):
        ReviewRecord(review_id="r2", product_id="p1", review_text="bad", rating=6)
    with pytest.raises(ValidationError):
        ReviewRecord(review_id="r3", product_id="p1", review_text="bad", helpful_votes=-1)
    with pytest.raises(ValidationError):
        ReviewRecord(
            review_id="r4",
            product_id="p1",
            review_text="bad",
            helpful_votes=10,
            total_votes=5,
        )
    with pytest.raises(ValidationError):
        ReviewRecord(review_id="r5", product_id="p1", review_text="bad", review_date="not-a-date")


def test_quality_report_detects_duplicates_and_gates_fail_fast(synthetic_df: pd.DataFrame) -> None:
    df_bad = pd.concat([synthetic_df, synthetic_df.iloc[:2]], ignore_index=True)
    report = compute_quality_report(df_bad, is_english_col=None, is_gibberish_col=None)
    assert report["duplicate_review_ids"] == 2
    assert report["row_count"] == len(synthetic_df) + 2

    with pytest.raises(DataQualityGateError):
        evaluate_quality_gates(
            report,
            {"min_rows": 10, "min_products": 2, "max_duplicate_id_ratio": 0.0},
            raise_on_failure=True,
        )


def test_sampling_is_deterministic_and_deduplicates(synthetic_df: pd.DataFrame) -> None:
    s1 = sample_product_groups(
        synthetic_df,
        min_reviews_per_product=5,
        max_products=8,
        max_reviews_per_product=10,
        seed=99,
    )
    s2 = sample_product_groups(
        synthetic_df,
        min_reviews_per_product=5,
        max_products=8,
        max_reviews_per_product=10,
        seed=99,
    )
    pd.testing.assert_frame_equal(s1, s2)
    assert s1["product_id"].nunique() <= 8
    assert s1["review_id"].is_unique
    assert int(s1.groupby("product_id").size().max()) <= 10
