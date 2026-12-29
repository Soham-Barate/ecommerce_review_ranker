"""Leakage-free feature transformer with sparse CSR TF-IDF statistics."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.contracts import FORBIDDEN_FEATURE_COLUMNS
from src.preprocessing.readability import (
    count_sentences,
    flesch_kincaid_grade,
    flesch_reading_ease,
)
from src.preprocessing.sentiment import SentimentAnalyzer, pronoun_ratio

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SPECIFICITY_CUES = frozenset(
    {
        "day", "days", "week", "weeks", "month", "months", "year", "years",
        "hour", "hours", "size", "fit", "fits", "smell", "scent", "texture",
        "color", "skin", "hair", "dry", "oily", "sensitive", "price", "value",
        "quality", "package", "packaging", "shipping", "bottle", "container",
        "compared", "before", "after", "however", "although", "pro", "pros",
        "con", "cons", "issue", "problem", "recommend", "lasting", "lasted",
    }
)

TEXT_ONLY_FEATURES: tuple[str, ...] = (
    "word_count",
    "log_word_count",
    "char_count",
    "sentence_count",
    "avg_word_length",
    "avg_sentence_length",
    "title_word_count",
    "unique_word_ratio",
    "long_word_ratio",
    "caps_ratio",
    "exclamation_count",
    "question_count",
    "digit_count",
    "has_numbers",
    "specificity_cue_count",
    "specificity_cue_ratio",
    "flesch_reading_ease",
    "flesch_kincaid_grade",
    "sentiment_compound",
    "sentiment_abs_compound",
    "sentiment_pos",
    "sentiment_neu",
    "sentiment_neg",
    "sentiment_subjectivity",
    "sentiment_balance",
    "first_person_ratio",
    "tfidf_nnz",
    "tfidf_sum",
    "tfidf_mean_nonzero",
    "tfidf_max",
    "product_cosine_sim",
    "has_profanity",
    "is_gibberish",
)

METADATA_FEATURES: tuple[str, ...] = (
    "rating",
    "rating_extremity",
    "rating_deviation_from_product",
    "verified_purchase",
    "has_images",
)

AGE_FEATURES: tuple[str, ...] = (
    "review_age_days",
    "log_review_age_days",
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "text_only": TEXT_ONLY_FEATURES,
    "text_plus_meta": TEXT_ONLY_FEATURES + METADATA_FEATURES,
    "full_cold_start": TEXT_ONLY_FEATURES + METADATA_FEATURES + AGE_FEATURES,
}


def assert_no_target_leakage(feature_names: list[str] | tuple[str, ...]) -> None:
    """Raise ValueError immediately if any target/vote column enters features."""
    leaked = sorted(set(feature_names) & FORBIDDEN_FEATURE_COLUMNS)
    if leaked:
        raise ValueError(f"Target leakage detected! Forbidden columns in features: {leaked}")


def compute_targets(
    df: pd.DataFrame,
    *,
    grade_thresholds: tuple[int, ...] = (0, 1, 2, 5),
    binary_min_votes: int = 1,
) -> pd.DataFrame:
    """Attach explicit target columns (never used as features!).

    Grades (default thresholds [0, 1, 2, 5]):
        0 -> 0 helpful votes
        1 -> 1 helpful vote
        2 -> 2-4 helpful votes
        3 -> >= 5 helpful votes
    """
    votes = df["helpful_votes"].fillna(0).astype(int).clip(lower=0)
    out = pd.DataFrame(index=df.index)
    out["log_helpful_votes"] = np.log1p(votes.to_numpy(dtype=float))

    grades = np.zeros(len(votes), dtype=int)
    vote_arr = votes.to_numpy(dtype=int)
    for grade, thr in enumerate(grade_thresholds):
        if grade == 0:
            continue
        grades[vote_arr >= thr] = grade
    out["relevance_grade"] = grades
    out["binary_relevant"] = (vote_arr >= binary_min_votes).astype(int)
    return out


def _sparse_row_stats(matrix: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-row (nnz, sum, mean_nonzero, max) strictly in sparse CSR space."""
    mat = matrix.tocsr()
    n_rows = mat.shape[0]
    nnz = np.diff(mat.indptr).astype(float)
    row_sum = np.asarray(mat.sum(axis=1)).ravel().astype(float)
    mean_nz = np.divide(row_sum, nnz, out=np.zeros(n_rows, dtype=float), where=nnz > 0)
    if n_rows == 0:
        row_max = np.zeros(0, dtype=float)
    else:
        row_max = np.asarray(mat.max(axis=1).toarray()).ravel().astype(float)
    return nnz, row_sum, mean_nz, row_max


def _product_centroid_cosine(
    matrix: sparse.csr_matrix, product_ids: pd.Series
) -> np.ndarray:
    """Compute each review's cosine similarity to its own product TF-IDF centroid.

    Uses only the product's own review texts (no target labels, no cross-product leak).
    For single-review products, returns 1.0.
    """
    mat = matrix.tocsr()
    n_rows = mat.shape[0]
    sims = np.zeros(n_rows, dtype=float)
    pids = product_ids.to_numpy()
    unique_pids = pd.unique(pids)

    for pid in unique_pids:
        mask = np.flatnonzero(pids == pid)
        if len(mask) == 1:
            sims[mask[0]] = 1.0
            continue
        sub = mat[mask]
        centroid = np.asarray(sub.mean(axis=0)).ravel()
        c_norm = float(np.linalg.norm(centroid))
        if c_norm <= 1e-12:
            sims[mask] = 0.0
            continue
        # sub rows are already L2-normalized by TfidfVectorizer
        dots = sub @ centroid
        sims[mask] = np.clip(np.asarray(dots).ravel() / c_norm, 0.0, 1.0)
    return sims


class FeatureTransformer:
    """Fit-on-train, transform-anywhere feature extractor for ecommerce reviews."""

    def __init__(
        self,
        *,
        tfidf_max_features: int = 5000,
        tfidf_ngram_range: tuple[int, int] = (1, 2),
        tfidf_min_df: int = 3,
        tfidf_sublinear_tf: bool = True,
        reference_date: str = "2023-10-01",
    ) -> None:
        self.tfidf = TfidfVectorizer(
            max_features=tfidf_max_features,
            ngram_range=tfidf_ngram_range,
            min_df=tfidf_min_df,
            sublinear_tf=tfidf_sublinear_tf,
            stop_words="english",
            dtype=np.float64,
        )
        self.reference_date = reference_date
        self.global_rating_mean: float = 3.0
        self.is_fitted: bool = False
        self._sentiment = SentimentAnalyzer()

    def _combine_text(self, df: pd.DataFrame) -> pd.Series:
        texts = df["review_text"].fillna("").astype(str)
        if "title" in df.columns:
            titles = df["title"].fillna("").astype(str)
            return (titles + " " + texts).str.strip()
        return texts

    def fit(self, train_df: pd.DataFrame) -> FeatureTransformer:
        """Fit TF-IDF vocabulary and fallback rating mean strictly on training reviews."""
        if train_df.empty:
            raise ValueError("Cannot fit FeatureTransformer on empty DataFrame")
        combined = self._combine_text(train_df)
        self.tfidf.fit(combined.tolist())
        if "rating" in train_df.columns and train_df["rating"].notna().any():
            self.global_rating_mean = float(train_df["rating"].dropna().astype(float).mean())
        self.is_fitted = True
        return self

    def transform(
        self,
        df: pd.DataFrame,
        *,
        reference_date: str | None = None,
    ) -> pd.DataFrame:
        """Extract all cold-start features cleanly preserving input index alignment."""
        if not self.is_fitted:
            raise RuntimeError("FeatureTransformer must be fitted before calling transform().")

        n_rows = len(df)
        if n_rows == 0:
            return pd.DataFrame(columns=list(FEATURE_SETS["full_cold_start"]))

        texts = df["review_text"].fillna("").astype(str).tolist()
        titles = (
            df["title"].fillna("").astype(str).tolist()
            if "title" in df.columns
            else [""] * n_rows
        )
        combined = [f"{ti} {tx}".strip() for ti, tx in zip(titles, texts, strict=True)]

        # 1. Text structural, specificity & readability features
        word_count = np.zeros(n_rows, dtype=float)
        char_count = np.zeros(n_rows, dtype=float)
        sentence_count = np.zeros(n_rows, dtype=float)
        avg_word_length = np.zeros(n_rows, dtype=float)
        avg_sentence_length = np.zeros(n_rows, dtype=float)
        title_word_count = np.zeros(n_rows, dtype=float)
        unique_word_ratio = np.zeros(n_rows, dtype=float)
        long_word_ratio = np.zeros(n_rows, dtype=float)
        caps_ratio = np.zeros(n_rows, dtype=float)
        exclamation_count = np.zeros(n_rows, dtype=float)
        question_count = np.zeros(n_rows, dtype=float)
        digit_count = np.zeros(n_rows, dtype=float)
        has_numbers = np.zeros(n_rows, dtype=float)
        spec_count = np.zeros(n_rows, dtype=float)
        spec_ratio = np.zeros(n_rows, dtype=float)
        fre_arr = np.zeros(n_rows, dtype=float)
        fkg_arr = np.zeros(n_rows, dtype=float)
        fp_ratio = np.zeros(n_rows, dtype=float)

        for idx, (text, title) in enumerate(zip(texts, titles, strict=True)):
            words = _WORD_RE.findall(text)
            nw = len(words)
            nc = len(text)
            ns = max(1, count_sentences(text)) if text.strip() else 1
            word_count[idx] = nw
            char_count[idx] = nc
            sentence_count[idx] = count_sentences(text)
            avg_word_length[idx] = sum(len(w) for w in words) / max(1, nw)
            avg_sentence_length[idx] = nw / ns
            title_word_count[idx] = len(_WORD_RE.findall(title))
            if nw > 0:
                low_words = [w.lower() for w in words]
                unique_word_ratio[idx] = len(set(low_words)) / nw
                long_word_ratio[idx] = sum(1 for w in low_words if len(w) >= 7) / nw
                sc = sum(1 for w in low_words if w in _SPECIFICITY_CUES)
                spec_count[idx] = sc
                spec_ratio[idx] = sc / nw
            if nc > 0:
                caps_ratio[idx] = sum(1 for c in text if c.isupper()) / nc
            exclamation_count[idx] = text.count("!")
            question_count[idx] = text.count("?")
            dc = sum(1 for c in text if c.isdigit())
            digit_count[idx] = dc
            has_numbers[idx] = 1.0 if dc > 0 else 0.0
            fre_arr[idx] = flesch_reading_ease(text)
            fkg_arr[idx] = flesch_kincaid_grade(text)
            fp_ratio[idx] = pronoun_ratio(text)

        # 2. Sentiment features (explicitly aligned via dict-of-arrays, NO concat misalignment)
        sent_rows = self._sentiment.analyze_batch(texts)

        # 3. Sparse CSR TF-IDF statistics (no dense conversion!)
        tfidf_matrix = self.tfidf.transform(combined).tocsr()
        tfidf_nnz, tfidf_sum, tfidf_mean_nz, tfidf_max = _sparse_row_stats(tfidf_matrix)

        if "product_id" in df.columns:
            prod_series = df["product_id"].fillna("unknown").astype(str)
        else:
            prod_series = pd.Series(["unknown"] * n_rows, index=df.index)
        prod_sim = _product_centroid_cosine(tfidf_matrix, prod_series)

        # 4. Flags
        has_prof = (
            df["has_profanity"].fillna(False).astype(float).to_numpy()
            if "has_profanity" in df.columns
            else np.zeros(n_rows, dtype=float)
        )
        is_gib = (
            df["is_gibberish"].fillna(False).astype(float).to_numpy()
            if "is_gibberish" in df.columns
            else np.zeros(n_rows, dtype=float)
        )

        # 5. Metadata (no votes!)
        if "rating" in df.columns:
            ratings = pd.to_numeric(df["rating"], errors="coerce").fillna(self.global_rating_mean)
            rating_arr = ratings.to_numpy(dtype=float)
        else:
            rating_arr = np.full(n_rows, self.global_rating_mean, dtype=float)

        rating_extremity = np.abs(rating_arr - 3.0)
        tmp_prod = pd.DataFrame({"pid": prod_series.to_numpy(), "r": rating_arr})
        prod_mean = tmp_prod.groupby("pid")["r"].transform("mean").to_numpy(dtype=float)
        rating_dev = rating_arr - prod_mean

        verified = (
            df["verified_purchase"].map(lambda x: False if pd.isna(x) else bool(x)).to_numpy(dtype=float)
            if "verified_purchase" in df.columns
            else np.zeros(n_rows, dtype=float)
        )
        has_img = (
            df["has_images"].map(lambda x: False if pd.isna(x) else bool(x)).to_numpy(dtype=float)
            if "has_images" in df.columns
            else np.zeros(n_rows, dtype=float)
        )

        # 6. Review age relative to fixed snapshot reference date (prevents wall-clock drift)
        ref_str = reference_date or self.reference_date
        ref_dt = date.fromisoformat(ref_str)
        age_days = np.zeros(n_rows, dtype=float)
        if "review_date" in df.columns:
            parsed = pd.to_datetime(df["review_date"], errors="coerce", utc=True)
            ref_ts = pd.Timestamp(ref_dt, tz="UTC")
            diffs = (ref_ts - parsed).dt.total_seconds() / 86400.0
            age_days = np.clip(diffs.fillna(0.0).to_numpy(dtype=float), 0.0, 10_000.0)

        features = pd.DataFrame(
            {
                "word_count": word_count,
                "log_word_count": np.log1p(word_count),
                "char_count": char_count,
                "sentence_count": sentence_count,
                "avg_word_length": avg_word_length,
                "avg_sentence_length": avg_sentence_length,
                "title_word_count": title_word_count,
                "unique_word_ratio": unique_word_ratio,
                "long_word_ratio": long_word_ratio,
                "caps_ratio": caps_ratio,
                "exclamation_count": exclamation_count,
                "question_count": question_count,
                "digit_count": digit_count,
                "has_numbers": has_numbers,
                "specificity_cue_count": spec_count,
                "specificity_cue_ratio": spec_ratio,
                "flesch_reading_ease": fre_arr,
                "flesch_kincaid_grade": fkg_arr,
                "sentiment_compound": [r["sentiment_compound"] for r in sent_rows],
                "sentiment_abs_compound": [r["sentiment_abs_compound"] for r in sent_rows],
                "sentiment_pos": [r["sentiment_pos"] for r in sent_rows],
                "sentiment_neu": [r["sentiment_neu"] for r in sent_rows],
                "sentiment_neg": [r["sentiment_neg"] for r in sent_rows],
                "sentiment_subjectivity": [r["sentiment_subjectivity"] for r in sent_rows],
                "sentiment_balance": [r["sentiment_balance"] for r in sent_rows],
                "first_person_ratio": fp_ratio,
                "tfidf_nnz": tfidf_nnz,
                "tfidf_sum": tfidf_sum,
                "tfidf_mean_nonzero": tfidf_mean_nz,
                "tfidf_max": tfidf_max,
                "product_cosine_sim": prod_sim,
                "has_profanity": has_prof,
                "is_gibberish": is_gib,
                "rating": rating_arr,
                "rating_extremity": rating_extremity,
                "rating_deviation_from_product": rating_dev,
                "verified_purchase": verified,
                "has_images": has_img,
                "review_age_days": age_days,
                "log_review_age_days": np.log1p(age_days),
            },
            index=df.index,
        )

        assert_no_target_leakage(list(features.columns))
        return features

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        self.fit(train_df)
        return self.transform(train_df)

    def get_state_dict(self) -> dict[str, Any]:
        """Return lightweight metadata for artifact inspection."""
        return {
            "vocabulary_size": len(self.tfidf.vocabulary_) if self.is_fitted else 0,
            "reference_date": self.reference_date,
            "global_rating_mean": round(self.global_rating_mean, 4),
            "is_fitted": self.is_fitted,
        }

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # Don't serialize VADER instance (re-created cleanly on unpickle)
        state.pop("_sentiment", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._sentiment = SentimentAnalyzer()
