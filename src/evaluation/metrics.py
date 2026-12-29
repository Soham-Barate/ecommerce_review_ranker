"""Rigorous per-product ranking metrics (NumPy 2.0 compatible) with bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def dcg_at_k(relevances: np.ndarray, k: int, *, exponential: bool = True) -> float:
    """Compute Discounted Cumulative Gain at cutoff k."""
    rel = np.asarray(relevances, dtype=np.float64)[:k]
    if rel.size == 0:
        return 0.0
    gains = np.expm1(rel * np.log(2.0)) if exponential else rel
    discounts = np.log2(np.arange(2, rel.size + 2, dtype=np.float64))
    return float(np.sum(gains / discounts))


def ndcg_at_k(relevances: np.ndarray, k: int, *, exponential: bool = True) -> float:
    """Compute Normalized DCG at cutoff k. Returns NaN when ideal DCG is zero."""
    rel = np.asarray(relevances, dtype=np.float64)
    if rel.size == 0:
        return float("nan")
    ideal = dcg_at_k(np.sort(rel)[::-1], k, exponential=exponential)
    if ideal <= 0.0:
        return float("nan")
    actual = dcg_at_k(rel, k, exponential=exponential)
    return float(actual / ideal)


def average_precision_at_k(binary_rel: np.ndarray, k: int) -> float:
    """Compute Average Precision at cutoff k for binary relevance labels."""
    rel = np.asarray(binary_rel, dtype=np.float64)
    total_rel = float(np.sum(rel))
    if total_rel <= 0.0:
        return float("nan")
    top = rel[:k]
    hits = np.cumsum(top)
    ranks = np.arange(1, len(top) + 1, dtype=np.float64)
    precisions = hits / ranks
    return float(np.sum(precisions * top) / min(total_rel, float(k)))


def reciprocal_rank(binary_rel: np.ndarray) -> float:
    """Compute Reciprocal Rank for binary relevance labels."""
    rel = np.asarray(binary_rel, dtype=np.float64)
    if float(np.sum(rel)) <= 0.0:
        return float("nan")
    hits = np.flatnonzero(rel > 0)
    return float(1.0 / (hits[0] + 1)) if hits.size else 0.0


def precision_at_k(binary_rel: np.ndarray, k: int) -> float:
    rel = np.asarray(binary_rel, dtype=np.float64)
    top = rel[:k]
    return float(np.sum(top) / max(1, len(top)))


def recall_at_k(binary_rel: np.ndarray, k: int) -> float:
    rel = np.asarray(binary_rel, dtype=np.float64)
    total_rel = float(np.sum(rel))
    if total_rel <= 0.0:
        return float("nan")
    return float(np.sum(rel[:k]) / total_rel)


def pairwise_concordance(true_rel: np.ndarray, pred_scores: np.ndarray) -> float:
    """Exact fraction of non-tied pairs ordered correctly (ties count as 0.5)."""
    t = np.asarray(true_rel, dtype=np.float64)
    p = np.asarray(pred_scores, dtype=np.float64)
    if t.size < 2:
        return float("nan")
    i, j = np.triu_indices(t.size, k=1)
    t_diff = t[i] - t[j]
    valid = t_diff != 0
    if not np.any(valid):
        return float("nan")
    p_diff = p[i[valid]] - p[j[valid]]
    sign_prod = t_diff[valid] * p_diff
    correct = float(np.sum(sign_prod > 0)) + 0.5 * float(np.sum(sign_prod == 0))
    return float(correct / np.sum(valid))


def _bootstrap_ci(
    values: np.ndarray,
    *,
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    clean = values[~np.isnan(values)]
    if clean.size == 0:
        return float("nan"), float("nan")
    if clean.size == 1 or n_bootstrap <= 0:
        val = float(clean[0])
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, clean.size, size=(n_bootstrap, clean.size))
    means = clean[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def evaluate_predictions(
    df: pd.DataFrame,
    scores: np.ndarray,
    *,
    product_col: str = "product_id",
    grade_col: str = "relevance_grade",
    cont_col: str = "log_helpful_votes",
    binary_col: str = "binary_relevant",
    k_values: tuple[int, ...] = (5, 10),
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, object]:
    """Evaluate ranking scores per product and aggregate with bootstrap 95% CIs."""
    work = df[[product_col, grade_col, cont_col, binary_col]].copy()
    work["_score"] = np.asarray(scores, dtype=np.float64)

    per_product: dict[str, list[float]] = {
        "mrr": [],
        "pairwise_acc": [],
        "spearman": [],
    }
    for k in k_values:
        per_product[f"ndcg@{k}"] = []
        per_product[f"ndcg_log@{k}"] = []
        per_product[f"map@{k}"] = []
        per_product[f"precision@{k}"] = []
        per_product[f"recall@{k}"] = []

    products_evaluated = 0
    for _, grp in work.groupby(product_col, sort=True):
        if len(grp) < 2:
            continue
        # Stable tie-break avoids order bias on identical predicted scores
        order = np.argsort(-grp["_score"].to_numpy(dtype=np.float64), kind="mergesort")
        grades = grp[grade_col].to_numpy(dtype=np.float64)[order]
        cont = grp[cont_col].to_numpy(dtype=np.float64)[order]
        binary = grp[binary_col].to_numpy(dtype=np.float64)[order]
        preds = grp["_score"].to_numpy(dtype=np.float64)[order]

        products_evaluated += 1
        per_product["mrr"].append(reciprocal_rank(binary))
        per_product["pairwise_acc"].append(pairwise_concordance(cont, preds))

        if np.std(cont) > 0 and np.std(preds) > 0:
            corr, _ = spearmanr(cont, preds)
            per_product["spearman"].append(float(corr) if not np.isnan(corr) else float("nan"))
        else:
            per_product["spearman"].append(float("nan"))

        for k in k_values:
            per_product[f"ndcg@{k}"].append(ndcg_at_k(grades, k, exponential=True))
            per_product[f"ndcg_log@{k}"].append(ndcg_at_k(cont, k, exponential=False))
            per_product[f"map@{k}"].append(average_precision_at_k(binary, k))
            per_product[f"precision@{k}"].append(precision_at_k(binary, k))
            per_product[f"recall@{k}"].append(recall_at_k(binary, k))

    metrics: dict[str, float] = {}
    ci_95: dict[str, list[float]] = {}
    for metric_name, vals in per_product.items():
        arr = np.asarray(vals, dtype=np.float64)
        valid = arr[~np.isnan(arr)]
        metrics[metric_name] = round(float(valid.mean()), 6) if valid.size else 0.0
        lo, hi = _bootstrap_ci(
            arr, n_bootstrap=n_bootstrap, confidence=confidence, seed=seed
        )
        ci_95[metric_name] = [round(lo, 6), round(hi, 6)] if not np.isnan(lo) else [0.0, 0.0]

    return {
        "products_evaluated": products_evaluated,
        "metrics": metrics,
        "ci_95": ci_95,
    }
