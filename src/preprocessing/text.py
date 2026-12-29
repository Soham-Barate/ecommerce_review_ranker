"""Strict-schema text preprocessing without import-time network side effects."""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass

from better_profanity import profanity
from langdetect import DetectorFactory, LangDetectException, detect
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.preprocessing.gibberish import MarkovGibberishDetector

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_ALPHA_TOKEN_RE = re.compile(r"[a-z]+")

_FAST_EN_MARKERS: frozenset[str] = frozenset(
    {
        "the", "and", "is", "it", "this", "that", "for", "was", "with", "have",
        "but", "not", "you", "are", "very", "good", "great", "love", "product",
        "from", "my", "on", "in", "of", "to", "as", "would", "will", "had",
        "they", "its", "just", "really", "works", "used", "using", "after",
    }
)

_PROFANITY_SET: frozenset[str] | None = None


def _get_profanity_set() -> frozenset[str]:
    """Load bundled better-profanity lexicon once into an O(1) lookup frozenset."""
    global _PROFANITY_SET
    if _PROFANITY_SET is None:
        profanity.load_censor_words()
        # Extract base lowercase words from better_profanity's bundled wordlist file
        words: set[str] = set()
        for entry in profanity.CENSOR_WORDSET:
            txt = str(entry).strip().lower()
            if txt:
                words.add(txt)
        _PROFANITY_SET = frozenset(words)
    return _PROFANITY_SET


def _contains_profanity_fast(text: str) -> bool:
    bad = _get_profanity_set()
    return any(tok in bad for tok in _ALPHA_TOKEN_RE.findall(text.lower()))


@dataclass(frozen=True)
class PreprocessedReview:
    """Guaranteed uniform output schema for every preprocessed review."""

    cleaned_text: str
    normalized_text: str
    detected_lang: str
    is_english: bool
    is_gibberish: bool
    gibberish_score: float
    is_repetition_spam: bool
    has_profanity: bool
    is_empty: bool
    is_valid_for_ranking: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class TextPreprocessor:
    """Deterministic review cleaner, language validator, and noise flagger."""

    def __init__(
        self,
        gibberish_detector: MarkovGibberishDetector | None = None,
        *,
        langdetect_seed: int = 0,
        enable_langdetect: bool = True,
        min_chars_for_langdetect: int = 20,
        max_text_chars: int = 10_000,
    ) -> None:
        self.gibberish_detector = gibberish_detector
        self.enable_langdetect = enable_langdetect
        self.min_chars_for_langdetect = min_chars_for_langdetect
        self.max_text_chars = max_text_chars
        self._stop_words = ENGLISH_STOP_WORDS
        DetectorFactory.seed = langdetect_seed
        _get_profanity_set()

    def normalize_raw(self, text: str) -> str:
        """Unescape HTML, strip tags/URLs, normalize whitespace (preserves punctuation)."""
        if not isinstance(text, str):
            return ""
        clipped = text[: self.max_text_chars]
        cleaned = html.unescape(clipped)
        cleaned = _HTML_TAG_RE.sub(" ", cleaned)
        cleaned = _URL_RE.sub(" ", cleaned)
        return _WHITESPACE_RE.sub(" ", cleaned).strip()

    def clean_text(self, text: str) -> str:
        """Lowercase alphabetic tokens with English stopwords removed."""
        normalized = self.normalize_raw(text).lower()
        alpha_only = _NON_ALPHA_RE.sub(" ", normalized)
        tokens = [tok for tok in alpha_only.split() if len(tok) > 1 and tok not in self._stop_words]
        return " ".join(tokens)

    def detect_language(self, text: str) -> tuple[str, bool]:
        """Fast two-stage deterministic language detection.

        High-confidence ASCII English reviews bypass slow `langdetect` sampling;
        ambiguous or non-ASCII reviews fall through to seeded `langdetect`.
        """
        if not self.enable_langdetect:
            return "en", True
        ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(1, len(text))
        if len(text) < self.min_chars_for_langdetect:
            is_en = ascii_ratio >= 0.85
            return ("en" if is_en else "unknown"), is_en

        # Fast path: overwhelmingly ASCII with multiple core English function words
        if ascii_ratio >= 0.96:
            tokens = _ALPHA_TOKEN_RE.findall(text.lower())
            if tokens:
                hits = sum(1 for t in tokens if t in _FAST_EN_MARKERS)
                if hits >= 2 or (len(tokens) >= 4 and hits / len(tokens) >= 0.25):
                    return "en", True

        try:
            lang = str(detect(text))
        except LangDetectException:
            return "unknown", False
        else:
            return lang, lang == "en"

    def preprocess_review(self, text: str | None) -> PreprocessedReview:
        """Process a single review and always return the complete PreprocessedReview schema."""
        if not isinstance(text, str):
            return PreprocessedReview(
                cleaned_text="",
                normalized_text="",
                detected_lang="unknown",
                is_english=False,
                is_gibberish=False,
                gibberish_score=0.0,
                is_repetition_spam=False,
                has_profanity=False,
                is_empty=True,
                is_valid_for_ranking=False,
            )

        normalized = self.normalize_raw(text)
        if not normalized:
            return PreprocessedReview(
                cleaned_text="",
                normalized_text="",
                detected_lang="unknown",
                is_english=False,
                is_gibberish=False,
                gibberish_score=0.0,
                is_repetition_spam=False,
                has_profanity=False,
                is_empty=True,
                is_valid_for_ranking=False,
            )

        lang, is_english = self.detect_language(normalized)
        gib_score = 0.0
        is_gibberish = False
        if self.gibberish_detector is not None:
            ascii_ratio = sum(1 for c in normalized if ord(c) < 128) / max(1, len(normalized))
            if is_english or ascii_ratio >= 0.90:
                gib_score = float(self.gibberish_detector.score(normalized))
                is_gibberish = bool(self.gibberish_detector.is_gibberish(normalized))

        alpha_tokens = _ALPHA_TOKEN_RE.findall(normalized.lower())
        is_repetition_spam = (
            len(alpha_tokens) >= 25
            and (len(set(alpha_tokens)) / len(alpha_tokens)) < 0.25
        )
        has_profanity = _contains_profanity_fast(normalized)
        cleaned = self.clean_text(normalized)

        return PreprocessedReview(
            cleaned_text=cleaned,
            normalized_text=normalized,
            detected_lang=lang,
            is_english=is_english,
            is_gibberish=is_gibberish,
            gibberish_score=round(gib_score, 4),
            is_repetition_spam=is_repetition_spam,
            has_profanity=has_profanity,
            is_empty=False,
            is_valid_for_ranking=bool(is_english and not is_gibberish and not is_repetition_spam),
        )

    def preprocess_batch(self, texts: list[str | None]) -> list[PreprocessedReview]:
        return [self.preprocess_review(t) for t in texts]
