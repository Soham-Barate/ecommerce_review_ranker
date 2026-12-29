"""Calibrated, JSON-serializable Markov character bigram gibberish detector."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


class MarkovGibberishDetector:
    """Character-bigram Markov chain detector with empirical threshold calibration.

    Serialized safely as JSON (never raw pickle) to eliminate arbitrary code
    execution risks during model artifact loading.
    """

    ACCEPTED_CHARS = "abcdefghijklmnopqrstuvwxyz "
    UNSEEN_BIGRAM_LOG_PROB = -6.5

    def __init__(self, threshold: float = -3.8) -> None:
        self.threshold: float = threshold
        self.log_probs: dict[str, float] = {}
        self.is_fitted: bool = False

    def _normalize(self, text: str) -> str:
        allowed = set(self.ACCEPTED_CHARS)
        lowered = text.lower()
        return "".join(ch for ch in lowered if ch in allowed)

    def fit(
        self,
        corpus: list[str],
        *,
        quantile: float = 0.01,
        floor: float = -4.5,
    ) -> MarkovGibberishDetector:
        """Fit character bigram log-probabilities and calibrate decision threshold."""
        bigram_counts: dict[str, int] = defaultdict(int)
        unigram_counts: dict[str, int] = defaultdict(int)
        vocab_size = len(self.ACCEPTED_CHARS)

        valid_docs: list[str] = []
        for raw in corpus:
            if not isinstance(raw, str):
                continue
            norm = self._normalize(raw)
            if len(norm) < 10:
                continue
            valid_docs.append(norm)
            for idx in range(len(norm) - 1):
                bg = norm[idx : idx + 2]
                bigram_counts[bg] += 1
                unigram_counts[norm[idx]] += 1

        if not valid_docs or not bigram_counts:
            raise ValueError("Cannot fit MarkovGibberishDetector on empty valid corpus")

        self.log_probs = {}
        for bg, count in bigram_counts.items():
            total = unigram_counts[bg[0]]
            prob = (count + 1.0) / (total + vocab_size)
            self.log_probs[bg] = math.log(prob)

        self.is_fitted = True

        # Empirically calibrate threshold from lower tail of valid corpus scores
        scores = np.array([self.score(doc) for doc in valid_docs], dtype=float)
        empirical_cutoff = float(np.quantile(scores, quantile)) - 0.35
        self.threshold = round(max(floor, empirical_cutoff), 4)
        return self

    def score(self, text: str) -> float:
        """Return mean character-bigram log probability (lower => more likely gibberish)."""
        if not isinstance(text, str):
            return self.UNSEEN_BIGRAM_LOG_PROB
        norm = self._normalize(text)
        if len(norm) < 4:
            # Very short strings (e.g. "ok", "10/10") are not gibberish by Markov score
            return 0.0

        log_sum = 0.0
        n_bigrams = len(norm) - 1
        for idx in range(n_bigrams):
            bg = norm[idx : idx + 2]
            log_sum += self.log_probs.get(bg, self.UNSEEN_BIGRAM_LOG_PROB)
        return log_sum / n_bigrams

    def is_gibberish(self, text: str, threshold: float | None = None) -> bool:
        """Flag text as gibberish if bigram score falls below calibrated threshold."""
        if not isinstance(text, str) or not text.strip():
            return False
        norm = self._normalize(text)
        if len(norm.strip()) < 8:
            return False
        cutoff = self.threshold if threshold is None else threshold
        return self.score(norm) < cutoff

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 2,
            "accepted_chars": self.ACCEPTED_CHARS,
            "unseen_bigram_log_prob": self.UNSEEN_BIGRAM_LOG_PROB,
            "threshold": self.threshold,
            "is_fitted": self.is_fitted,
            "log_probs": self.log_probs,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MarkovGibberishDetector:
        detector = cls(threshold=float(payload["threshold"]))
        detector.log_probs = {str(k): float(v) for k, v in payload["log_probs"].items()}
        detector.is_fitted = bool(payload.get("is_fitted", True))
        return detector

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), sort_keys=True), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> MarkovGibberishDetector:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)
