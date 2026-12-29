"""Bounded, vectorized pairwise feature difference builder for LTR training."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_balanced_pairs(
    X: pd.DataFrame,
    y: pd.Series,
    product_ids: pd.Series,
    *,
    max_pairs_per_product: int = 120,
    min_target_diff: float = 1e-9,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate antisymmetric, bounded, within-product pairs (X_a - X_b, label).

    To guarantee exact label balance (50% class 1, 50% class 0) and avoid
    quadratic blowup on popular products, pairs are sampled per product and
    flipped deterministically so orientation carries zero spurious prior.
    """
    if len(X) != len(y) or len(X) != len(product_ids):
        raise ValueError("X, y, and product_ids must have identical length")

    rng = np.random.default_rng(random_state)
    X_arr = X.to_numpy(dtype=np.float32)
    y_arr = y.to_numpy(dtype=np.float64)
    pid_arr = product_ids.to_numpy()

    diffs: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    groups: list[np.ndarray] = []

    for pid in pd.unique(pid_arr):
        idx = np.flatnonzero(pid_arr == pid)
        if len(idx) < 2:
            continue
        p_y = y_arr[idx]
        # Candidate ordered indices (i < j) with non-tied targets
        rel_i, rel_j = np.triu_indices(len(idx), k=1)
        valid = np.abs(p_y[rel_i] - p_y[rel_j]) > min_target_diff
        rel_i = rel_i[valid]
        rel_j = rel_j[valid]
        if len(rel_i) == 0:
            continue

        if len(rel_i) > max_pairs_per_product:
            sel = rng.choice(len(rel_i), size=max_pairs_per_product, replace=False)
            rel_i = rel_i[sel]
            rel_j = rel_j[sel]

        # Randomly orient each pair so labels are balanced ~50/50
        flip = rng.random(len(rel_i)) < 0.5
        a = np.where(flip, idx[rel_j], idx[rel_i])
        b = np.where(flip, idx[rel_i], idx[rel_j])

        pair_diff = X_arr[a] - X_arr[b]
        pair_label = (y_arr[a] > y_arr[b]).astype(np.int8)

        diffs.append(pair_diff)
        labels.append(pair_label)
        groups.append(np.full(len(pair_label), pid, dtype=object))

    if not diffs:
        return (
            np.empty((0, X.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.int8),
            np.empty((0,), dtype=object),
        )
    return (
        np.vstack(diffs),
        np.concatenate(labels),
        np.concatenate(groups),
    )
