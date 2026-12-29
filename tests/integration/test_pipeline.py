"""Integration tests for end-to-end training pipeline and artifact tamper detection."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from pipelines.train_pipeline import run_training_pipeline
from src.inference.service import InferenceService, MixedProductError
from src.models.artifacts import load_artifact_bundle

pytestmark = pytest.mark.integration


def test_tampered_artifact_fails_checksum_verification(
    trained_test_artifacts: Path, tmp_path: Path
) -> None:
    copy_dir = tmp_path / "tampered"
    shutil.copytree(trained_test_artifacts, copy_dir)
    gib_file = copy_dir / "gibberish_detector.json"
    gib_file.write_text(gib_file.read_text(encoding="utf-8") + " ", encoding="utf-8")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_artifact_bundle(copy_dir, verify_checksums=True)


def test_inference_service_edge_cases(trained_test_artifacts: Path) -> None:
    svc = InferenceService(artifacts_dir=trained_test_artifacts, verify_checksums=True)
    svc.load()

    # Empty batch
    empty = svc.rank_product_reviews([])
    assert empty["total_reviews"] == 0
    assert empty["ranked_reviews"] == []

    # Single valid review
    single = svc.rank_product_reviews(
        [
            {
                "review_id": "only1",
                "product_id": "P1",
                "review_text": "Works really well and packaging was very sturdy.",
                "rating": 5,
            }
        ]
    )
    assert single["ranked_reviews"][0]["ranking_score"] == pytest.approx(1.0)
    assert single["ranked_reviews"][0]["rank"] == 1

    # All invalid reviews still return ranking_score=0.0 and explicit reasons
    all_bad = svc.rank_product_reviews(
        [
            {"review_id": "b1", "product_id": "P1", "review_text": ""},
            {"review_id": "b2", "product_id": "P1", "review_text": "asdf jkl qoieurop zxcvbnm"},
        ]
    )
    assert all_bad["valid_reviews"] == 0
    assert all_bad["filtered_reviews"] == 2
    assert all(r["ranking_score"] == 0.0 for r in all_bad["ranked_reviews"])
    assert all(r["exclusion_reason"] is not None for r in all_bad["ranked_reviews"])

    # Mixed product rejected
    with pytest.raises(MixedProductError):
        svc.rank_product_reviews(
            [
                {"review_id": "a", "product_id": "P1", "review_text": "Good item overall."},
                {"review_id": "b", "product_id": "P2", "review_text": "Great item overall."},
            ]
        )

    # Grouped mode ranks products independently
    grouped = svc.rank_grouped_by_product(
        [
            {"review_id": "a", "product_id": "P1", "review_text": "Good item overall."},
            {"review_id": "b", "product_id": "P2", "review_text": "Great item overall."},
        ]
    )
    assert len(grouped) == 2
    assert {g["product_id"] for g in grouped} == {"P1", "P2"}


def test_training_pipeline_end_to_end_fast(synthetic_df: pd.DataFrame, tmp_path: Path) -> None:
    parquet_path = tmp_path / "reviews.parquet"
    synthetic_df.to_parquet(parquet_path, index=False)

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"""
paths:
  processed_dir: {tmp_path}
  artifacts_dir: {tmp_path / "artifacts"}
  experiments_dir: {tmp_path / "runs"}
data:
  source_name: synthetic_integration
  reference_date: "2023-10-01"
quality_gates:
  min_rows: 20
  min_products: 5
  max_null_text_ratio: 0.05
  max_duplicate_id_ratio: 0.0
  min_english_ratio: 0.5
  max_gibberish_ratio: 0.5
  min_nonzero_helpful_ratio: 0.1
preprocessing:
  gibberish_quantile: 0.01
  gibberish_floor: -4.5
  langdetect_seed: 0
  max_text_chars: 10000
split:
  train_size: 0.65
  val_size: 0.15
  test_size: 0.20
  random_seed: 7
features:
  tfidf_max_features: 200
  tfidf_ngram_range: [1, 2]
  tfidf_min_df: 1
  tfidf_sublinear_tf: true
  default_feature_set: full_cold_start
target:
  grade_thresholds: [0, 1, 2, 5]
  binary_relevant_min_votes: 1
pairwise:
  max_pairs_per_product: 30
evaluation:
  k_values: [5, 10]
  bootstrap_samples: 20
  confidence_level: 0.95
  random_seed: 7
models:
  lightgbm_lambdamart:
    n_estimators: 20
    min_child_samples: 5
    random_state: 7
  lightgbm_regressor:
    n_estimators: 20
    min_child_samples: 5
    random_state: 7
  random_forest_pairwise:
    n_estimators: 20
    max_depth: 5
    min_samples_leaf: 2
    random_state: 7
  logistic_pairwise:
    C: 1.0
    max_iter: 200
    random_state: 7
  ridge_pointwise:
    alpha: 5.0
    random_state: 7
""",
        encoding="utf-8",
    )

    run = run_training_pipeline(
        cfg_path,
        data_path=parquet_path,
        artifacts_dir=tmp_path / "artifacts",
        experiments_dir=tmp_path / "runs",
        fast=True,
    )
    assert run["selected_model"] in run["models"]
    assert (tmp_path / "artifacts" / "manifest.json").exists()
    manifest = json.loads((tmp_path / "artifacts" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_version"] == run["model_version"]
    assert "ranker.joblib" in manifest["files_sha256"]
