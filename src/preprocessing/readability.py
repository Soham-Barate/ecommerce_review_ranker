"""Pure-Python deterministic readability metrics (zero external corpus downloads)."""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-z']+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")


def count_syllables(word: str) -> int:
    """Estimate English syllable count for a single word."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    # Strip common silent trailing 'e'
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")):
        w = w[:-1]
    groups = _VOWEL_GROUP_RE.findall(w)
    return max(1, len(groups))


def count_sentences(text: str) -> int:
    """Count sentences using terminal punctuation boundaries."""
    if not text or not text.strip():
        return 0
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    return max(1, len(parts))


def flesch_reading_ease(text: str) -> float:
    """Compute Flesch Reading Ease score (higher = easier to read)."""
    words = _WORD_RE.findall(text)
    n_words = len(words)
    if n_words == 0:
        return 0.0
    n_sentences = count_sentences(text)
    n_syllables = sum(count_syllables(w) for w in words)
    score = 206.835 - 1.015 * (n_words / n_sentences) - 84.6 * (n_syllables / n_words)
    return float(max(-100.0, min(121.22, score)))


def flesch_kincaid_grade(text: str) -> float:
    """Compute Flesch-Kincaid Grade Level (approximate US grade level)."""
    words = _WORD_RE.findall(text)
    n_words = len(words)
    if n_words == 0:
        return 0.0
    n_sentences = count_sentences(text)
    n_syllables = sum(count_syllables(w) for w in words)
    grade = 0.39 * (n_words / n_sentences) + 11.8 * (n_syllables / n_words) - 15.59
    return float(max(0.0, min(20.0, grade)))
