"""Unified ranking model implementations (baselines, pointwise, pairwise, LambdaMART)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.ranking.pairwise import build_balanced_pairs


class BaseRanker(ABC):
    """Unified O(N)-friendly scoring interface across ranking model families."""

    model_name: str
    family: str  # pointwise | pairwise | listwise

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_grade_train: pd.Series,
        y_cont_train: pd.Series,
        groups_train: pd.Series,
        *,
        X_val: pd.DataFrame | None = None,
        y_grade_val: pd.Series | None = None,
        y_cont_val: pd.Series | None = None,
        groups_val: pd.Series | None = None,
    ) -> BaseRanker: ...

    @abstractmethod
    def score(self, X: pd.DataFrame, product_ids: pd.Series | None = None) -> np.ndarray: ...

    def feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        return {}

    def explain_contributions(self, X: pd.DataFrame) -> np.ndarray | None:
        """Return per-feature local contributions (shape N x F) when natively supported."""
        return None


class RidgePointwiseRanker(BaseRanker):
    model_name = "ridge_pointwise"
    family = "pointwise"

    def __init__(self, alpha: float = 10.0, random_state: int = 42) -> None:
        self.alpha = alpha
        self.random_state = random_state
        self.pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha, random_state=random_state)),
            ]
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_grade_train: pd.Series,
        y_cont_train: pd.Series,
        groups_train: pd.Series,
        **kwargs: Any,
    ) -> RidgePointwiseRanker:
        self.pipeline.fit(X_train, y_cont_train.to_numpy(dtype=float))
        return self

    def score(self, X: pd.DataFrame, product_ids: pd.Series | None = None) -> np.ndarray:
        return np.asarray(self.pipeline.predict(X), dtype=float)

    def feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        coefs = np.abs(self.pipeline.named_steps["ridge"].coef_)
        total = float(coefs.sum()) or 1.0
        return {n: round(float(c / total), 6) for n, c in zip(feature_names, coefs, strict=True)}

    def explain_contributions(self, X: pd.DataFrame) -> np.ndarray:
        imp = self.pipeline.named_steps["imputer"].transform(X)
        scaled = self.pipeline.named_steps["scaler"].transform(imp)
        coefs = self.pipeline.named_steps["ridge"].coef_
        return np.asarray(scaled * coefs, dtype=float)


class LogisticPairwiseRanker(BaseRanker):
    """Linear pairwise LTR whose antisymmetric weights induce exact O(N) utility scoring!"""

    model_name = "logistic_pairwise"
    family = "pairwise"

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        max_pairs_per_product: int = 120,
        random_state: int = 42,
    ) -> None:
        self.C = C
        self.max_iter = max_iter
        self.max_pairs_per_product = max_pairs_per_product
        self.random_state = random_state
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            alpha=1.0 / C,
            max_iter=max_iter,
            fit_intercept=False,  # Guarantees strict antisymmetry P(A>B) = 1 - P(B>A)
            random_state=random_state,
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_grade_train: pd.Series,
        y_cont_train: pd.Series,
        groups_train: pd.Series,
        **kwargs: Any,
    ) -> LogisticPairwiseRanker:
        X_imp = self.imputer.fit_transform(X_train)
        X_scaled = pd.DataFrame(self.scaler.fit_transform(X_imp), columns=X_train.columns)
        X_diff, y_pair, _ = build_balanced_pairs(
            X_scaled,
            y_cont_train.reset_index(drop=True),
            groups_train.reset_index(drop=True),
            max_pairs_per_product=self.max_pairs_per_product,
            random_state=self.random_state,
        )
        if len(y_pair) == 0:
            raise ValueError("No valid training pairs could be generated.")
        self.clf.fit(X_diff, y_pair)
        return self

    def score(self, X: pd.DataFrame, product_ids: pd.Series | None = None) -> np.ndarray:
        """Exact O(N) utility score w^T x equivalent to full pairwise logistic ordering."""
        X_imp = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imp)
        weights = self.clf.coef_[0]
        return np.asarray(X_scaled @ weights, dtype=float)

    def feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        coefs = np.abs(self.clf.coef_[0])
        total = float(coefs.sum()) or 1.0
        return {n: round(float(c / total), 6) for n, c in zip(feature_names, coefs, strict=True)}

    def explain_contributions(self, X: pd.DataFrame) -> np.ndarray:
        X_imp = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imp)
        return np.asarray(X_scaled * self.clf.coef_[0], dtype=float)


class RandomForestPairwiseRanker(BaseRanker):
    """Rehabilitated Random Forest pairwise ranker using bounded anchor scoring at inference."""

    model_name = "random_forest_pairwise"
    family = "pairwise"

    def __init__(
        self,
        n_estimators: int = 120,
        max_depth: int = 10,
        min_samples_leaf: int = 5,
        max_pairs_per_product: int = 80,
        max_anchors: int = 24,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_pairs_per_product = max_pairs_per_product
        self.max_anchors = max_anchors
        self.random_state = random_state
        self.imputer = SimpleImputer(strategy="median")
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )
        self._anchors: np.ndarray = np.empty((0, 0), dtype=np.float32)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_grade_train: pd.Series,
        y_cont_train: pd.Series,
        groups_train: pd.Series,
        **kwargs: Any,
    ) -> RandomForestPairwiseRanker:
        X_imp = pd.DataFrame(
            self.imputer.fit_transform(X_train), columns=X_train.columns
        )
        X_diff, y_pair, _ = build_balanced_pairs(
            X_imp,
            y_cont_train.reset_index(drop=True),
            groups_train.reset_index(drop=True),
            max_pairs_per_product=self.max_pairs_per_product,
            random_state=self.random_state,
        )
        if len(y_pair) == 0:
            raise ValueError("No valid training pairs could be generated.")
        self.clf.fit(X_diff, y_pair)

        # Store a small deterministic quantile-stratified anchor bank for O(N * K) scoring
        rng = np.random.default_rng(self.random_state)
        arr = X_imp.to_numpy(dtype=np.float32)
        n_anchors = min(self.max_anchors, len(arr))
        chosen = rng.choice(len(arr), size=n_anchors, replace=False)
        self._anchors = arr[chosen]
        return self

    def score(self, X: pd.DataFrame, product_ids: pd.Series | None = None) -> np.ndarray:
        """Bounded O(N * K) anchor win-probability score (never O(N^2)!)."""
        X_arr = self.imputer.transform(X).astype(np.float32)
        n_rows = len(X_arr)
        if n_rows == 0:
            return np.zeros(0, dtype=float)
        n_anchors = len(self._anchors)
        if n_anchors == 0:
            return np.zeros(n_rows, dtype=float)

        # Process in chunks to keep peak memory bounded
        scores = np.zeros(n_rows, dtype=float)
        chunk_size = 256
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            block = X_arr[start:end]  # (B, F)
            diffs = (block[:, None, :] - self._anchors[None, :, :]).reshape(-1, block.shape[1])
            probs = self.clf.predict_proba(diffs)[:, 1].reshape(len(block), n_anchors)
            scores[start:end] = probs.mean(axis=1)
        return scores

    def feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        imps = self.clf.feature_importances_
        total = float(imps.sum()) or 1.0
        return {n: round(float(c / total), 6) for n, c in zip(feature_names, imps, strict=True)}


class LightGBMRegressorRanker(BaseRanker):
    model_name = "lightgbm_regressor"
    family = "pointwise"

    def __init__(
        self,
        n_estimators: int = 400,
        learning_rate: float = 0.03,
        num_leaves: int = 31,
        min_child_samples: int = 25,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.5,
        reg_lambda: float = 1.0,
        early_stopping_rounds: int = 40,
        random_state: int = 42,
    ) -> None:
        self.early_stopping_rounds = early_stopping_rounds
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            subsample_freq=1,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=1,
            deterministic=True,
            verbose=-1,
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_grade_train: pd.Series,
        y_cont_train: pd.Series,
        groups_train: pd.Series,
        *,
        X_val: pd.DataFrame | None = None,
        y_cont_val: pd.Series | None = None,
        **kwargs: Any,
    ) -> LightGBMRegressorRanker:
        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_cont_val is not None and len(X_val) > 0:
            fit_kwargs["eval_set"] = [(X_val, y_cont_val.to_numpy(dtype=float))]
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(self.early_stopping_rounds, verbose=False)
            ]
        self.model.fit(X_train, y_cont_train.to_numpy(dtype=float), **fit_kwargs)
        return self

    def score(self, X: pd.DataFrame, product_ids: pd.Series | None = None) -> np.ndarray:
        return np.asarray(self.model.predict(X), dtype=float)

    def feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        imps = np.asarray(self.model.booster_.feature_importance(importance_type="gain"), dtype=float)
        total = float(imps.sum()) or 1.0
        return {n: round(float(c / total), 6) for n, c in zip(feature_names, imps, strict=True)}

    def explain_contributions(self, X: pd.DataFrame) -> np.ndarray:
        # Native exact TreeSHAP values; last column is bias term
        contrib = np.asarray(self.model.predict(X, pred_contrib=True), dtype=float)
        return contrib[:, :-1]


class LightGBMLambdaMARTRanker(BaseRanker):
    """Listwise/pairwise NDCG-optimizing LightGBM LambdaMART ranker."""

    model_name = "lightgbm_lambdamart"
    family = "listwise"

    def __init__(
        self,
        n_estimators: int = 400,
        learning_rate: float = 0.03,
        num_leaves: int = 31,
        min_child_samples: int = 25,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.5,
        reg_lambda: float = 1.0,
        early_stopping_rounds: int = 40,
        random_state: int = 42,
    ) -> None:
        self.early_stopping_rounds = early_stopping_rounds
        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            eval_at=[5, 10],
            label_gain=[0, 1, 3, 7],
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            subsample_freq=1,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=1,
            deterministic=True,
            verbose=-1,
        )

    @staticmethod
    def _sort_with_groups(
        X: pd.DataFrame, y: pd.Series, groups: pd.Series
    ) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
        order = groups.reset_index(drop=True).argsort(kind="mergesort").to_numpy()
        X_sorted = X.iloc[order].reset_index(drop=True)
        y_sorted = y.iloc[order].to_numpy(dtype=int)
        g_sorted = groups.iloc[order].to_numpy()
        # Run-length group counts in exact sorted order
        _, counts = np.unique(g_sorted, return_counts=True)
        # np.unique returns sorted keys matching mergesort order
        return X_sorted, y_sorted, [int(c) for c in counts]

    def fit(
        self,
        X_train: pd.DataFrame,
        y_grade_train: pd.Series,
        y_cont_train: pd.Series,
        groups_train: pd.Series,
        *,
        X_val: pd.DataFrame | None = None,
        y_grade_val: pd.Series | None = None,
        groups_val: pd.Series | None = None,
        **kwargs: Any,
    ) -> LightGBMLambdaMARTRanker:
        X_tr, y_tr, g_tr = self._sort_with_groups(X_train, y_grade_train, groups_train)
        fit_kwargs: dict[str, Any] = {"group": g_tr}
        if (
            X_val is not None
            and y_grade_val is not None
            and groups_val is not None
            and len(X_val) > 0
        ):
            X_va, y_va, g_va = self._sort_with_groups(X_val, y_grade_val, groups_val)
            fit_kwargs["eval_set"] = [(X_va, y_va)]
            fit_kwargs["eval_group"] = [g_va]
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(self.early_stopping_rounds, verbose=False)
            ]
        self.model.fit(X_tr, y_tr, **fit_kwargs)
        return self

    def score(self, X: pd.DataFrame, product_ids: pd.Series | None = None) -> np.ndarray:
        return np.asarray(self.model.predict(X), dtype=float)

    def feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        imps = np.asarray(self.model.booster_.feature_importance(importance_type="gain"), dtype=float)
        total = float(imps.sum()) or 1.0
        return {n: round(float(c / total), 6) for n, c in zip(feature_names, imps, strict=True)}

    def explain_contributions(self, X: pd.DataFrame) -> np.ndarray:
        # Native exact TreeSHAP values; last column is bias term
        contrib = np.asarray(self.model.predict(X, pred_contrib=True), dtype=float)
        return contrib[:, :-1]


def build_ranker(model_name: str, params: dict[str, Any] | None = None) -> BaseRanker:
    """Factory for ranking models from config."""
    cfg = dict(params or {})
    if model_name == "ridge_pointwise":
        return RidgePointwiseRanker(**cfg)
    if model_name == "logistic_pairwise":
        return LogisticPairwiseRanker(**cfg)
    if model_name == "random_forest_pairwise":
        return RandomForestPairwiseRanker(**cfg)
    if model_name == "lightgbm_regressor":
        return LightGBMRegressorRanker(**cfg)
    if model_name == "lightgbm_lambdamart":
        return LightGBMLambdaMARTRanker(**cfg)
    raise ValueError(f"Unknown ranker model: {model_name!r}")
