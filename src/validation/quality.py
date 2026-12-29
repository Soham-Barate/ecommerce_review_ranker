"""DuckDB-backed data quality profiling and anomaly detection."""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "review_id",
        "product_id",
        "review_text",
        "rating",
        "helpful_votes",
    }
)


def compute_quality_report(
    df: pd.DataFrame,
    *,
    is_english_col: str | None = "is_english",
    is_gibberish_col: str | None = "is_gibberish",
) -> dict[str, Any]:
    """Compute comprehensive schema, missingness, duplicate, outlier, and distribution report."""
    missing_cols = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    n_rows = len(df)
    if n_rows == 0:
        return {
            "row_count": 0,
            "unique_products": 0,
            "null_counts": {},
            "duplicate_review_ids": 0,
            "duplicate_review_id_ratio": 0.0,
            "duplicate_texts": 0,
            "invalid_ratings": 0,
            "negative_helpful_votes": 0,
            "outliers": {},
        }

    con = duckdb.connect(":memory:")
    try:
        con.register("reviews_df", df)
        summary = con.execute(
            """
            SELECT
                COUNT(*) AS row_count,
                COUNT(DISTINCT product_id) AS unique_products,
                COUNT(DISTINCT review_id) AS unique_review_ids,
                SUM(CASE WHEN review_text IS NULL OR TRIM(CAST(review_text AS VARCHAR)) = '' THEN 1 ELSE 0 END) AS empty_text_count,
                SUM(CASE WHEN rating IS NULL OR rating < 1 OR rating > 5 THEN 1 ELSE 0 END) AS invalid_rating_count,
                SUM(CASE WHEN helpful_votes IS NULL OR helpful_votes < 0 THEN 1 ELSE 0 END) AS negative_votes_count,
                SUM(CASE WHEN helpful_votes > 0 THEN 1 ELSE 0 END) AS nonzero_helpful_count,
                AVG(helpful_votes) AS helpful_mean,
                MEDIAN(helpful_votes) AS helpful_median,
                MAX(helpful_votes) AS helpful_max,
                QUANTILE_CONT(helpful_votes, 0.95) AS helpful_p95,
                QUANTILE_CONT(helpful_votes, 0.99) AS helpful_p99,
                AVG(LENGTH(CAST(review_text AS VARCHAR))) AS char_len_mean,
                MEDIAN(LENGTH(CAST(review_text AS VARCHAR))) AS char_len_median,
                QUANTILE_CONT(LENGTH(CAST(review_text AS VARCHAR)), 0.99) AS char_len_p99,
                MAX(LENGTH(CAST(review_text AS VARCHAR))) AS char_len_max
            FROM reviews_df
            """
        ).fetchone()
        prod_dist = con.execute(
            """
            SELECT
                MIN(cnt), MEDIAN(cnt), AVG(cnt), MAX(cnt)
            FROM (
                SELECT product_id, COUNT(*) AS cnt FROM reviews_df GROUP BY product_id
            )
            """
        ).fetchone()
        rating_rows = con.execute(
            """
            SELECT CAST(rating AS VARCHAR), COUNT(*)
            FROM reviews_df
            GROUP BY rating
            ORDER BY rating
            """
        ).fetchall()
    finally:
        con.close()

    assert summary is not None and prod_dist is not None

    dup_ids = int(n_rows - summary[2])
    dup_texts = int(df["review_text"].astype(str).str.strip().duplicated().sum())

    # IQR outlier count on review character length
    char_lens = df["review_text"].fillna("").astype(str).str.len().to_numpy(dtype=float)
    q1, q3 = np.percentile(char_lens, [25, 75])
    iqr = q3 - q1
    len_upper_fence = float(q3 + 3.0 * iqr)
    len_outliers = int(np.sum(char_lens > len_upper_fence))

    # Helpful votes heavy-tail count (> p99)
    votes = df["helpful_votes"].fillna(0).to_numpy(dtype=float)
    p99_votes = float(summary[11] or 0.0)
    vote_outliers = int(np.sum(votes > p99_votes)) if p99_votes > 0 else 0

    null_counts = {col: int(df[col].isna().sum()) for col in df.columns}

    report: dict[str, Any] = {
        "row_count": int(summary[0]),
        "unique_products": int(summary[1]),
        "unique_review_ids": int(summary[2]),
        "null_counts": null_counts,
        "empty_text_count": int(summary[3]),
        "null_text_ratio": round(float(summary[3]) / n_rows, 6),
        "duplicate_review_ids": dup_ids,
        "duplicate_review_id_ratio": round(float(dup_ids) / n_rows, 6),
        "duplicate_texts": dup_texts,
        "duplicate_text_ratio": round(float(dup_texts) / n_rows, 6),
        "invalid_ratings": int(summary[4]),
        "negative_helpful_votes": int(summary[5]),
        "nonzero_helpful_count": int(summary[6]),
        "nonzero_helpful_ratio": round(float(summary[6]) / n_rows, 6),
        "helpful_votes_stats": {
            "mean": round(float(summary[7] or 0.0), 4),
            "median": float(summary[8] or 0.0),
            "p95": round(float(summary[10] or 0.0), 2),
            "p99": round(p99_votes, 2),
            "max": int(summary[9] or 0),
        },
        "char_length_stats": {
            "mean": round(float(summary[12] or 0.0), 2),
            "median": float(summary[13] or 0.0),
            "p99": round(float(summary[14] or 0.0), 2),
            "max": int(summary[15] or 0),
        },
        "product_review_count_stats": {
            "min": int(prod_dist[0]),
            "median": float(prod_dist[1]),
            "mean": round(float(prod_dist[2]), 2),
            "max": int(prod_dist[3]),
        },
        "rating_distribution": {str(k): int(v) for k, v in rating_rows},
        "outliers": {
            "extreme_length_fence": round(len_upper_fence, 1),
            "extreme_length_count": len_outliers,
            "helpful_votes_above_p99": vote_outliers,
        },
    }

    if is_english_col and is_english_col in df.columns:
        eng_ratio = float(df[is_english_col].astype(bool).mean())
        report["english_ratio"] = round(eng_ratio, 6)
    if is_gibberish_col and is_gibberish_col in df.columns:
        gib_ratio = float(df[is_gibberish_col].astype(bool).mean())
        report["gibberish_ratio"] = round(gib_ratio, 6)

    return report
