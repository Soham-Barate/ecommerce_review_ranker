"""Leakage-safe product-aware train/val/test splitting."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


@dataclass(frozen=True)
class ProductSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def assert_disjoint(self, group_col: str = "product_id", id_col: str = "review_id") -> None:
        """Fail immediately if any product or review crosses split boundaries."""
        splits = {"train": self.train, "val": self.val, "test": self.test}
        names = list(splits.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a_name, b_name = names[i], names[j]
                prod_overlap = set(splits[a_name][group_col]) & set(splits[b_name][group_col])
                if prod_overlap:
                    raise AssertionError(
                        f"Product leakage between {a_name} and {b_name}: {len(prod_overlap)} products"
                    )
                if id_col in splits[a_name].columns and id_col in splits[b_name].columns:
                    rev_overlap = set(splits[a_name][id_col]) & set(splits[b_name][id_col])
                    if rev_overlap:
                        raise AssertionError(
                            f"Review leakage between {a_name} and {b_name}: {len(rev_overlap)} reviews"
                        )


def split_by_product(
    df: pd.DataFrame,
    *,
    group_col: str = "product_id",
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> ProductSplit:
    """Split review records strictly by product_id BEFORE any fitting or pairing."""
    total = train_size + val_size + test_size
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0, got {total}")
    if df[group_col].nunique() < 3:
        raise ValueError(f"Need at least 3 distinct {group_col} values for 3-way split")

    groups = df[group_col]
    holdout_frac = val_size + test_size
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=holdout_frac, random_state=random_state)
    train_idx, holdout_idx = next(gss_outer.split(df, groups=groups))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    holdout_df = df.iloc[holdout_idx].reset_index(drop=True)

    rel_test = test_size / holdout_frac
    gss_inner = GroupShuffleSplit(
        n_splits=1, test_size=rel_test, random_state=random_state + 1
    )
    val_idx, test_idx = next(gss_inner.split(holdout_df, groups=holdout_df[group_col]))

    val_df = holdout_df.iloc[val_idx].reset_index(drop=True)
    test_df = holdout_df.iloc[test_idx].reset_index(drop=True)

    split = ProductSplit(train=train_df, val=val_df, test=test_df)
    split.assert_disjoint(group_col=group_col)
    return split
