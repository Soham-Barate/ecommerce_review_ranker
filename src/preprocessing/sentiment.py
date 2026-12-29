"""Self-contained sentiment analysis using VADER (bundled lexicon, no downloads)."""

from __future__ import annotations

import re

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_TOKEN_RE = re.compile(r"[a-zA-Z']+")


class SentimentAnalyzer:
    """Deterministic lexicon sentiment analyzer.

    Computes VADER polarity intensities plus a transparent subjectivity proxy
    defined as the share of non-neutral sentiment mass (`1 - neu`).
    """

    def __init__(self) -> None:
        self._vader = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> dict[str, float]:
        if not isinstance(text, str) or not text.strip():
            return {
                "sentiment_compound": 0.0,
                "sentiment_pos": 0.0,
                "sentiment_neu": 1.0,
                "sentiment_neg": 0.0,
                "sentiment_abs_compound": 0.0,
                "sentiment_subjectivity": 0.0,
                "sentiment_balance": 0.0,
            }

        scores = self._vader.polarity_scores(text)
        compound = float(scores["compound"])
        pos = float(scores["pos"])
        neu = float(scores["neu"])
        neg = float(scores["neg"])

        # Balanced reviews express both positive and negative observations
        balance = float(2.0 * min(pos, neg) / (pos + neg + 1e-6))
        subjectivity = float(max(0.0, min(1.0, 1.0 - neu)))

        return {
            "sentiment_compound": compound,
            "sentiment_pos": pos,
            "sentiment_neu": neu,
            "sentiment_neg": neg,
            "sentiment_abs_compound": abs(compound),
            "sentiment_subjectivity": subjectivity,
            "sentiment_balance": balance,
        }

    def analyze_batch(self, texts: list[str]) -> list[dict[str, float]]:
        return [self.analyze(t) for t in texts]


def pronoun_ratio(text: str) -> float:
    """First-person pronoun ratio (proxy for first-hand usage experience)."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return 0.0
    first_person = {"i", "me", "my", "mine", "myself", "we", "our", "ours"}
    hits = sum(1 for tok in tokens if tok in first_person)
    return hits / len(tokens)
