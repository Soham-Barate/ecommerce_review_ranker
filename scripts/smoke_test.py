"""Assertion-based smoke test verifying loaded artifact bundle and ranking invariants."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.inference.service import InferenceService, MixedProductError
from src.settings import get_settings


def run_smoke_test(artifacts_dir: Path) -> None:
    svc = InferenceService(artifacts_dir=artifacts_dir, verify_checksums=True)
    svc.load()
    assert svc.is_loaded, "Inference service failed to report loaded state"

    sample = [
        {
            "review_id": "s1",
            "product_id": "P_SMOKE",
            "title": "Detailed test review",
            "review_text": (
                "I tested this product every morning for two weeks. "
                "The container seals tightly, texture is smooth, and there is no harsh scent."
            ),
            "rating": 5,
            "verified_purchase": True,
            "has_images": True,
            "review_date": "2023-08-01",
        },
        {
            "review_id": "s2",
            "product_id": "P_SMOKE",
            "title": "Short",
            "review_text": "Good.",
            "rating": 5,
            "verified_purchase": False,
            "review_date": "2023-09-25",
        },
        {
            "review_id": "s3",
            "product_id": "P_SMOKE",
            "title": "noise",
            "review_text": "asdf jkl qoieurop zxcvbnm qwert",
            "rating": 1,
            "verified_purchase": False,
            "review_date": "2023-09-26",
        },
    ]

    result = svc.rank_product_reviews(sample, include_explanations=True)
    assert result["total_reviews"] == 3
    ranked = result["ranked_reviews"]
    assert [r["rank"] for r in ranked] == [1, 2, 3]
    # Gibberish review must be flagged invalid and placed at the bottom
    assert ranked[-1]["review_id"] == "s3"
    assert ranked[-1]["is_valid_for_ranking"] is False
    assert ranked[-1]["exclusion_reason"] == "gibberish_detected"
    assert ranked[0]["ranking_score"] >= ranked[1]["ranking_score"]
    assert ranked[0]["explanation"] is not None

    # Mixed-product safety check
    mixed = [dict(sample[0]), {**sample[1], "product_id": "P_OTHER"}]
    try:
        svc.rank_product_reviews(mixed)
    except MixedProductError:
        pass
    else:
        raise AssertionError("Expected MixedProductError on mixed-product batch")

    print(
        f"SMOKE TEST PASSED | model={svc.model_name} | version={svc.model_version} "
        f"| latency_ms={result['latency_ms']:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", type=Path, default=get_settings().artifacts_dir)
    args = parser.parse_args()
    run_smoke_test(args.artifacts_dir)


if __name__ == "__main__":
    main()
