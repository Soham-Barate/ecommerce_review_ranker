"""Bias diagnostics and error slice analysis for review ranking."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.evaluation.metrics import ndcg_at_k, pairwise_concordance


def compute_bias_and_error_report(
    test_df: pd.DataFrame,
    features_df: pd.DataFrame,
    scores: np.ndarray,
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Quantify rating bias, length bias, age/popularity bias, and error slices."""
    work = test_df[
        ["product_id", "rating", "helpful_votes", "relevance_grade", "log_helpful_votes"]
    ].copy()
    work["pred_score"] = np.asarray(scores, dtype=float)
    work["word_count"] = features_df["word_count"].to_numpy(dtype=float)
    work["review_age_days"] = features_df["review_age_days"].to_numpy(dtype=float)
    work["verified_purchase"] = features_df["verified_purchase"].to_numpy(dtype=float)

    def _safe_spearman(a: str, b: str) -> float:
        x = work[a].to_numpy(dtype=float)
        y = work[b].to_numpy(dtype=float)
        if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
            return 0.0
        corr, _ = spearmanr(x, y)
        return round(float(0.0 if np.isnan(corr) else corr), 4)

    # Top-k vs overall rating distribution (rating bias check)
    top_rows = []
    prod_errors: list[dict[str, Any]] = []
    for pid, grp in work.groupby("product_id", sort=True):
        if len(grp) < 2:
            continue
        order = np.argsort(-grp["pred_score"].to_numpy(), kind="mergesort")
        top_k = grp.iloc[order[: min(k, len(grp))]]
        top_rows.append(top_k)
        ndcg = ndcg_at_k(grp["relevance_grade"].to_numpy()[order], k, exponential=True)
        pair_acc = pairwise_concordance(
            grp["log_helpful_votes"].to_numpy()[order],
            grp["pred_score"].to_numpy()[order],
        )
        prod_errors.append(
            {
                "product_id": str(pid),
                "n_reviews": len(grp),
                "nonzero_votes": int((grp["helpful_votes"] > 0).sum()),
                "ndcg@5": None if np.isnan(ndcg) else round(float(ndcg), 4),
                "pairwise_acc": None if np.isnan(pair_acc) else round(float(pair_acc), 4),
            }
        )

    top_df = pd.concat(top_rows, ignore_index=True) if top_rows else work

    # Age slice: newer half vs older half
    median_age = float(work["review_age_days"].median())
    newer = work[work["review_age_days"] <= median_age]
    older = work[work["review_age_days"] > median_age]

    valid_prod_errs = [p for p in prod_errors if p["ndcg@5"] is not None]
    worst_products = sorted(valid_prod_errs, key=lambda x: float(x["ndcg@5"]))[:5]
    best_products = sorted(valid_prod_errs, key=lambda x: -float(x["ndcg@5"]))[:5]

    return {
        "score_correlations": {
            "pred_vs_word_count": _safe_spearman("pred_score", "word_count"),
            "pred_vs_rating": _safe_spearman("pred_score", "rating"),
            "pred_vs_review_age_days": _safe_spearman("pred_score", "review_age_days"),
            "pred_vs_verified_purchase": _safe_spearman("pred_score", "verified_purchase"),
            "true_votes_vs_word_count": _safe_spearman("log_helpful_votes", "word_count"),
            "true_votes_vs_rating": _safe_spearman("log_helpful_votes", "rating"),
            "true_votes_vs_review_age_days": _safe_spearman("log_helpful_votes", "review_age_days"),
        },
        "rating_bias": {
            "overall_mean_rating": round(float(work["rating"].mean()), 4),
            "top_k_mean_rating": round(float(top_df["rating"].mean()), 4),
            "overall_critical_share_le2": round(float((work["rating"] <= 2).mean()), 4),
            "top_k_critical_share_le2": round(float((top_df["rating"] <= 2).mean()), 4),
        },
        "length_bias": {
            "overall_mean_words": round(float(work["word_count"].mean()), 2),
            "top_k_mean_words": round(float(top_df["word_count"].mean()), 2),
        },
        "cold_start_age_slices": {
            "median_age_days": round(median_age, 1),
            "newer_half_count": len(newer),
            "newer_half_mean_votes": round(float(newer["helpful_votes"].mean()), 3) if len(newer) else 0.0,
            "newer_half_mean_pred": round(float(newer["pred_score"].mean()), 4) if len(newer) else 0.0,
            "older_half_count": len(older),
            "older_half_mean_votes": round(float(older["helpful_votes"].mean()), 3) if len(older) else 0.0,
            "older_half_mean_pred": round(float(older["pred_score"].mean()), 4) if len(older) else 0.0,
        },
        "worst_5_products": worst_products,
        "best_5_products": best_products,
    }
