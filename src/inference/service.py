"""Thread-safe inference service with product isolation, O(N) scoring, and explanations."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.artifacts import LoadedBundle, load_artifact_bundle
from src.preprocessing.text import TextPreprocessor

logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is attempted before a verified model bundle is loaded."""


class MixedProductError(ValueError):
    """Raised when reviews from multiple products are submitted to single-product ranking."""


def _sigmoid_normalize(scores: np.ndarray) -> np.ndarray:
    """Map arbitrary real ranking scores deterministically into (0, 1) within a product.

    Uses robust relative z-scaling so displayed UI scores stay intuitive while
    strictly preserving exact monotonic rank order.
    """
    if scores.size == 0:
        return scores
    if scores.size == 1:
        return np.array([1.0], dtype=float)
    std = float(np.std(scores))
    if std <= 1e-12:
        return np.full(scores.size, 0.5, dtype=float)
    z = np.clip((scores - float(np.mean(scores))) / std, -6.0, 6.0)
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=float)


class InferenceService:
    """Loads a checksum-verified model bundle and ranks product reviews safely."""

    def __init__(
        self,
        artifacts_dir: Path,
        *,
        verify_checksums: bool = True,
        enable_langdetect: bool = True,
        max_text_chars: int = 10_000,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.verify_checksums = verify_checksums
        self.enable_langdetect = enable_langdetect
        self.max_text_chars = max_text_chars
        self._lock = threading.RLock()
        self._bundle: LoadedBundle | None = None
        self._preprocessor: TextPreprocessor | None = None
        self._last_error: str | None = None
        self._requests_served: int = 0
        self._total_reviews_scored: int = 0
        self._last_latency_ms: float = 0.0

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._bundle is not None

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def model_version(self) -> str | None:
        with self._lock:
            return self._bundle.manifest.model_version if self._bundle else None

    @property
    def model_name(self) -> str | None:
        with self._lock:
            return self._bundle.manifest.model_name if self._bundle else None

    def health_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model_loaded": self._bundle is not None,
                "model_version": self._bundle.manifest.model_version if self._bundle else None,
                "model_name": self._bundle.manifest.model_name if self._bundle else None,
                "model_family": self._bundle.manifest.model_family if self._bundle else None,
                "feature_set": self._bundle.manifest.feature_set_name if self._bundle else None,
                "requests_served": self._requests_served,
                "total_reviews_scored": self._total_reviews_scored,
                "last_latency_ms": round(self._last_latency_ms, 3),
                "last_error": self._last_error,
            }

    def load(self) -> None:
        """Load and verify model bundle atomically under lock."""
        with self._lock:
            try:
                bundle = load_artifact_bundle(
                    self.artifacts_dir,
                    verify_checksums=self.verify_checksums,
                )
                preprocessor = TextPreprocessor(
                    gibberish_detector=bundle.gibberish_detector,
                    enable_langdetect=self.enable_langdetect,
                    max_text_chars=self.max_text_chars,
                )
                self._bundle = bundle
                self._preprocessor = preprocessor
                self._last_error = None
                logger.info(
                    "Model bundle loaded and verified: %s (%s)",
                    bundle.manifest.model_name,
                    bundle.manifest.model_version,
                    extra={
                        "event": "model_loaded",
                        "model_version": bundle.manifest.model_version,
                    },
                )
            except Exception as exc:
                self._bundle = None
                self._preprocessor = None
                self._last_error = type(exc).__name__
                logger.exception(
                    "Failed to load model bundle from %s",
                    self.artifacts_dir,
                    extra={"event": "model_load_failed", "error_type": type(exc).__name__},
                )
                raise

    def _require_loaded(self) -> tuple[LoadedBundle, TextPreprocessor]:
        with self._lock:
            if self._bundle is None or self._preprocessor is None:
                raise ModelNotLoadedError("Model bundle is not loaded or failed verification.")
            return self._bundle, self._preprocessor

    def rank_product_reviews(
        self,
        reviews: list[dict[str, Any]],
        *,
        expected_product_id: str | None = None,
        include_explanations: bool = False,
        reference_date: str | None = None,
    ) -> dict[str, Any]:
        """Rank reviews strictly belonging to a single product in O(N) time."""
        t0 = time.perf_counter()
        if not reviews:
            return {
                "product_id": expected_product_id or "",
                "model_version": self.model_version or "unloaded",
                "model_name": self.model_name or "unloaded",
                "total_reviews": 0,
                "valid_reviews": 0,
                "filtered_reviews": 0,
                "latency_ms": 0.0,
                "ranked_reviews": [],
            }

        bundle, preprocessor = self._require_loaded()

        product_ids = {str(r.get("product_id") or "").strip() for r in reviews}
        if "" in product_ids:
            raise ValueError("Every review must include a non-empty product_id.")
        if len(product_ids) > 1:
            raise MixedProductError(
                f"Mixed-product batch rejected: found {len(product_ids)} distinct product_ids "
                f"({sorted(product_ids)[:5]}). Use single-product batches or group_by_product mode."
            )
        product_id = next(iter(product_ids))
        if expected_product_id is not None and product_id != expected_product_id:
            raise MixedProductError(
                f"Product mismatch: expected {expected_product_id!r}, got {product_id!r}"
            )

        # Build aligned DataFrame (clean 0..N-1 index guarantees zero concat misalignment!)
        raw_df = pd.DataFrame(reviews).reset_index(drop=True)
        prep_results = preprocessor.preprocess_batch(
            raw_df["review_text"].astype(str).tolist()
        )
        prep_df = pd.DataFrame([p.to_dict() for p in prep_results], index=raw_df.index)
        work_df = pd.concat([raw_df, prep_df], axis=1)

        valid_mask = work_df["is_valid_for_ranking"].astype(bool)
        valid_df = work_df.loc[valid_mask].copy().reset_index(drop=True)
        invalid_df = work_df.loc[~valid_mask].copy().reset_index(drop=True)

        ranked_records: list[dict[str, Any]] = []
        feature_names = bundle.manifest.feature_names

        if not valid_df.empty:
            ref_dt = reference_date or bundle.manifest.reference_date
            feats = bundle.feature_transformer.transform(valid_df, reference_date=ref_dt)
            X = feats[feature_names]
            raw_scores = bundle.ranker.score(X, product_ids=valid_df["product_id"])
            norm_scores = _sigmoid_normalize(raw_scores)

            explanations: np.ndarray | None = None
            if include_explanations:
                explanations = bundle.ranker.explain_contributions(X)

            order = np.argsort(-raw_scores, kind="mergesort")
            for rank_pos, idx in enumerate(order, start=1):
                rec = valid_df.iloc[idx]
                item: dict[str, Any] = {
                    "rank": rank_pos,
                    "review_id": str(rec["review_id"]),
                    "product_id": str(rec["product_id"]),
                    "title": str(rec.get("title") or ""),
                    "review_text": str(rec["review_text"]),
                    "rating": int(rec["rating"]) if pd.notna(rec.get("rating")) else None,
                    "verified_purchase": bool(rec.get("verified_purchase", False)),
                    "has_images": bool(rec.get("has_images", False)),
                    "review_date": (
                        str(rec["review_date"]) if pd.notna(rec.get("review_date")) else None
                    ),
                    "raw_score": round(float(raw_scores[idx]), 6),
                    "ranking_score": round(float(norm_scores[idx]), 6),
                    "is_english": bool(rec["is_english"]),
                    "detected_lang": str(rec["detected_lang"]),
                    "is_gibberish": bool(rec["is_gibberish"]),
                    "has_profanity": bool(rec["has_profanity"]),
                    "is_valid_for_ranking": True,
                    "exclusion_reason": None,
                }
                if include_explanations and explanations is not None:
                    contrib_row = explanations[idx]
                    pairs = sorted(
                        zip(feature_names, contrib_row.tolist(), strict=True),
                        key=lambda kv: -abs(kv[1]),
                    )
                    pos_drivers = [
                        {"feature": k, "contribution": round(v, 4), "value": round(float(X.iloc[idx][k]), 4)}
                        for k, v in pairs
                        if v > 0
                    ][:4]
                    neg_drivers = [
                        {"feature": k, "contribution": round(v, 4), "value": round(float(X.iloc[idx][k]), 4)}
                        for k, v in pairs
                        if v < 0
                    ][:4]
                    item["explanation"] = {
                        "top_positive": pos_drivers,
                        "top_negative": neg_drivers,
                    }
                ranked_records.append(item)

        # Append filtered reviews strictly after valid reviews with explicit reason
        start_rank = len(ranked_records) + 1
        for offset, (_, rec) in enumerate(invalid_df.iterrows()):
            if bool(rec["is_empty"]):
                reason = "empty_text"
            elif bool(rec["is_gibberish"]):
                reason = "gibberish_detected"
            elif bool(rec.get("is_repetition_spam", False)):
                reason = "repetition_spam"
            elif not bool(rec["is_english"]):
                reason = f"non_english:{rec['detected_lang']}"
            else:
                reason = "invalid_content"
            ranked_records.append(
                {
                    "rank": start_rank + offset,
                    "review_id": str(rec["review_id"]),
                    "product_id": str(rec["product_id"]),
                    "title": str(rec.get("title") or ""),
                    "review_text": str(rec["review_text"]),
                    "rating": int(rec["rating"]) if pd.notna(rec.get("rating")) else None,
                    "verified_purchase": bool(rec.get("verified_purchase", False)),
                    "has_images": bool(rec.get("has_images", False)),
                    "review_date": (
                        str(rec["review_date"]) if pd.notna(rec.get("review_date")) else None
                    ),
                    "raw_score": -1e6,
                    "ranking_score": 0.0,
                    "is_english": bool(rec["is_english"]),
                    "detected_lang": str(rec["detected_lang"]),
                    "is_gibberish": bool(rec["is_gibberish"]),
                    "has_profanity": bool(rec["has_profanity"]),
                    "is_valid_for_ranking": False,
                    "exclusion_reason": reason,
                }
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._requests_served += 1
            self._total_reviews_scored += len(reviews)
            self._last_latency_ms = latency_ms

        return {
            "product_id": product_id,
            "model_version": bundle.manifest.model_version,
            "model_name": bundle.manifest.model_name,
            "total_reviews": len(reviews),
            "valid_reviews": len(valid_df),
            "filtered_reviews": len(invalid_df),
            "latency_ms": round(latency_ms, 3),
            "ranked_reviews": ranked_records,
        }

    def rank_grouped_by_product(
        self,
        reviews: list[dict[str, Any]],
        *,
        include_explanations: bool = False,
        reference_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Explicitly partition mixed-product reviews and rank each product separately."""
        grouped: dict[str, list[dict[str, Any]]] = {}
        for rev in reviews:
            pid = str(rev.get("product_id") or "").strip()
            if not pid:
                raise ValueError("Every review must include a non-empty product_id.")
            grouped.setdefault(pid, []).append(rev)
        return [
            self.rank_product_reviews(
                group,
                expected_product_id=pid,
                include_explanations=include_explanations,
                reference_date=reference_date,
            )
            for pid, group in sorted(grouped.items())
        ]
