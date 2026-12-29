"""Unit tests for preprocessing, gibberish detection, readability, and sentiment."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.preprocessing.gibberish import MarkovGibberishDetector
from src.preprocessing.readability import (
    count_sentences,
    count_syllables,
    flesch_kincaid_grade,
    flesch_reading_ease,
)
from src.preprocessing.sentiment import SentimentAnalyzer, pronoun_ratio
from src.preprocessing.text import PreprocessedReview, TextPreprocessor

pytestmark = pytest.mark.unit


def test_gibberish_detector_calibrates_and_separates_noise(tmp_path: Path) -> None:
    english_corpus = [
        "This moisturizer absorbs quickly and leaves my skin feeling soft all day.",
        "Great packaging and fast shipping. The bottle dropper works without leaking.",
        "Unfortunately the pump broke after two weeks of normal bathroom use.",
        "Texture is lightweight and fragrance free, ideal for sensitive skin types.",
        "Good value for money compared to more expensive department store brands.",
        "Arrived well sealed and matches the product photos and description accurately.",
        "Not worth the price since the scent fades within ten minutes of applying.",
        "I have repurchased this conditioner three times and my hair feels healthier.",
    ] * 10
    det = MarkovGibberishDetector().fit(english_corpus)

    assert det.is_fitted
    assert -4.5 <= det.threshold < -1.5, f"Unexpected calibrated threshold: {det.threshold}"
    assert det.is_gibberish("asdf jkl qoieurop zxcvbnm qwert") is True
    assert det.is_gibberish("qxzjkwp vbnmfdg hjkltqr") is True
    assert det.is_gibberish("This product works really well for daily skin care.") is False

    # JSON round-trip preserves exact threshold and predictions
    out = tmp_path / "gib.json"
    det.save_json(out)
    loaded = MarkovGibberishDetector.load_json(out)
    assert loaded.threshold == det.threshold
    assert loaded.is_gibberish("asdf jkl qoieurop zxcvbnm qwert") is True
    assert loaded.is_gibberish("This product works really well for daily skin care.") is False


def test_preprocessor_returns_uniform_schema_for_all_inputs() -> None:
    det = MarkovGibberishDetector().fit(
        ["This product works wonderfully and matches the description closely."] * 20
    )
    prep = TextPreprocessor(gibberish_detector=det, enable_langdetect=True)
    expected_fields = set(PreprocessedReview.__dataclass_fields__.keys())

    inputs: list[str | None] = [
        None,
        "",
        "   ",
        "<b>Great!</b> Visit https://example.com for more details.",
        "Este producto es excelente y llegó muy rápido a mi casa ayer por la tarde.",
        "asdf jkl qoieurop zxcvbnm qwert",
        "Short ok",
    ]
    for raw in inputs:
        res = prep.preprocess_review(raw)
        assert isinstance(res, PreprocessedReview)
        d = res.to_dict()
        assert set(d.keys()) == expected_fields
        assert "cleaned_text" in d

    assert prep.preprocess_review(None).is_empty is True
    assert prep.preprocess_review("").is_valid_for_ranking is False
    cleaned_html = prep.preprocess_review("<b>Great!</b> Visit https://example.com")
    assert "<b>" not in cleaned_html.normalized_text
    assert "https://" not in cleaned_html.normalized_text
    assert prep.preprocess_review(
        "Este producto es excelente y llegó muy rápido a mi casa ayer por la tarde."
    ).is_english is False


def test_readability_and_sentiment_behaviors() -> None:
    assert count_syllables("product") == 2
    assert count_syllables("quality") >= 2
    assert count_sentences("One. Two! Three?") == 3
    easy = flesch_reading_ease("It is good. I like it. It works well.")
    hard = flesch_reading_ease(
        "Electroencephalographically characterized dermatological formulations necessitate comprehensive evaluation."
    )
    assert easy > hard
    assert flesch_kincaid_grade("It is good. I like it.") < flesch_kincaid_grade(
        "Comprehensive dermatological formulations necessitate methodical evaluation."
    )

    sa = SentimentAnalyzer()
    pos = sa.analyze("Absolutely amazing quality, I love this product!")
    neg = sa.analyze("Terrible quality, completely broken and awful waste of money.")
    bal = sa.analyze("Great packaging and scent, however it broke terribly after two days.")
    assert pos["sentiment_compound"] > 0.5
    assert neg["sentiment_compound"] < -0.5
    assert bal["sentiment_balance"] > pos["sentiment_balance"]
    assert pronoun_ratio("I bought this for my sister and we love it") > 0.2
