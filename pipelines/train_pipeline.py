"""Reproducible end-to-end ML training, baseline comparison, ablation, and artifact pipeline.

Stages:
    INGEST/LOAD -> PREPROCESS -> QUALITY GATES -> PRODUCT-AWARE SPLIT ->
    FIT TRAIN-ONLY TRANSFORMS -> BASELINES & MODELS -> FEATURE ABLATION ->
    EVALUATION WITH BOOTSTRAP CIs -> BIAS/ERROR ANALYSIS -> ARTIFACT BUNDLE & REGISTRY
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from src.data.ingestion import sha256_file
from src.evaluation.analysis import compute_bias_and_error_report
from src.evaluation.metrics import evaluate_predictions
from src.features.engineering import (
    FEATURE_SETS,
    FeatureTransformer,
    assert_no_target_leakage,
    compute_targets,
)
from src.logging_utils import configure_logging
from src.models.artifacts import current_git_commit, save_artifact_bundle
from src.models.rankers import BaseRanker, build_ranker
from src.preprocessing.gibberish import MarkovGibberishDetector
from src.preprocessing.text import TextPreprocessor
from src.ranking.splitter import split_by_product
from src.settings import load_yaml_config
from src.validation.gates import evaluate_quality_gates
from src.validation.quality import compute_quality_report

logger = logging.getLogger(__name__)


def _config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _evaluate_heuristic_baselines(
    test_df: pd.DataFrame,
    test_features: pd.DataFrame,
    eval_cfg: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compute honest non-ML and oracle reference baselines on exact test split."""
    k_values = tuple(int(k) for k in eval_cfg["k_values"])
    n_boot = int(eval_cfg["bootstrap_samples"])
    conf = float(eval_cfg["confidence_level"])
    seed = int(eval_cfg["random_seed"])
    rng = np.random.default_rng(seed)

    baselines: dict[str, np.ndarray] = {
        "random_order": rng.random(len(test_df)),
        "rating_desc": test_df["rating"].to_numpy(dtype=float),
        "rating_asc_critical_first": -test_df["rating"].to_numpy(dtype=float),
        "recency_newest_first": test_df["review_timestamp_ms"].to_numpy(dtype=float),
        "oldest_first_exposure_check": -test_df["review_timestamp_ms"].to_numpy(dtype=float),
        "word_count_length_only": test_features["word_count"].to_numpy(dtype=float),
        "tfidf_sum_richness": test_features["tfidf_sum"].to_numpy(dtype=float),
        "helpful_votes_oracle_unavailable_at_cold_start": test_df["helpful_votes"].to_numpy(
            dtype=float
        ),
    }

    results: dict[str, dict[str, Any]] = {}
    for name, scores in baselines.items():
        results[name] = evaluate_predictions(
            test_df,
            scores,
            k_values=k_values,
            n_bootstrap=n_boot,
            confidence=conf,
            seed=seed,
        )
    return results


def run_training_pipeline(
    config_path: Path,
    *,
    data_path: Path | None = None,
    artifacts_dir: Path | None = None,
    experiments_dir: Path | None = None,
    fast: bool = False,
) -> dict[str, Any]:
    """Execute full leakage-safe training and evaluation pipeline."""
    t_start = time.perf_counter()
    cfg = load_yaml_config(config_path)
    seed = int(cfg["split"]["random_seed"])
    ref_date = str(cfg["data"]["reference_date"])

    processed_dir = Path(cfg["paths"]["processed_dir"])
    parquet_path = data_path or (processed_dir / "reviews.parquet")
    out_artifacts = artifacts_dir or Path(cfg["paths"]["artifacts_dir"])
    out_experiments = experiments_dir or Path(cfg["paths"]["experiments_dir"])
    out_experiments.mkdir(parents=True, exist_ok=True)

    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Curated dataset not found at {parquet_path}. Run `python -m pipelines.ingest` first."
        )

    dataset_sha = sha256_file(parquet_path)
    prov_path = parquet_path.parent / "provenance.json"
    dataset_name = cfg["data"]["source_name"]
    if prov_path.exists():
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        dataset_name = str(prov.get("dataset_name", dataset_name))

    logger.info("Stage 1/6: Loading curated dataset from %s", parquet_path)
    df = pd.read_parquet(parquet_path)

    # 2. Split FIRST by product BEFORE fitting gibberish detector or TF-IDF!
    logger.info("Stage 2/6: Product-aware GroupShuffleSplit (zero product/review overlap)")
    split = split_by_product(
        df,
        group_col="product_id",
        train_size=float(cfg["split"]["train_size"]),
        val_size=float(cfg["split"]["val_size"]),
        test_size=float(cfg["split"]["test_size"]),
        random_state=seed,
    )
    split.assert_disjoint()

    # 3. Fit gibberish detector STRICTLY on training texts, preprocess all splits consistently
    logger.info("Stage 3/6: Fitting Markov gibberish detector on train only & preprocessing")
    gib_cfg = cfg["preprocessing"]
    gib_detector = MarkovGibberishDetector().fit(
        split.train["review_text"].astype(str).tolist(),
        quantile=float(gib_cfg["gibberish_quantile"]),
        floor=float(gib_cfg["gibberish_floor"]),
    )
    preprocessor = TextPreprocessor(
        gibberish_detector=gib_detector,
        langdetect_seed=int(gib_cfg["langdetect_seed"]),
        enable_langdetect=True,
        max_text_chars=int(gib_cfg["max_text_chars"]),
    )

    def _preprocess_split(part: pd.DataFrame) -> pd.DataFrame:
        prepped = preprocessor.preprocess_batch(part["review_text"].astype(str).tolist())
        prep_df = pd.DataFrame([p.to_dict() for p in prepped], index=part.index)
        return pd.concat([part.reset_index(drop=True), prep_df.reset_index(drop=True)], axis=1)

    train_all = _preprocess_split(split.train)
    val_all = _preprocess_split(split.val)
    test_all = _preprocess_split(split.test)

    # Run DuckDB data quality profiling + hard gates on combined preprocessed records
    combined_report = compute_quality_report(
        pd.concat([train_all, val_all, test_all], ignore_index=True)
    )
    gate_checks = evaluate_quality_gates(
        combined_report, cfg["quality_gates"], raise_on_failure=True
    )
    quality_path = processed_dir / "data_quality_preprocessed.json"
    quality_path.parent.mkdir(parents=True, exist_ok=True)
    quality_path.write_text(
        json.dumps(
            {
                "quality_report": combined_report,
                "gibberish_threshold_calibrated": gib_detector.threshold,
                "gate_checks": [c.__dict__ for c in gate_checks],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Filter non-English / gibberish from modeling splits
    train_df = train_all[train_all["is_valid_for_ranking"]].reset_index(drop=True)
    val_df = val_all[val_all["is_valid_for_ranking"]].reset_index(drop=True)
    test_df = test_all[test_all["is_valid_for_ranking"]].reset_index(drop=True)

    # Attach targets cleanly (strictly separated from feature matrices!)
    tgt_cfg = cfg["target"]
    grade_thr = tuple(int(x) for x in tgt_cfg["grade_thresholds"])
    bin_min = int(tgt_cfg["binary_relevant_min_votes"])

    for part in (train_df, val_df, test_df):
        targets = compute_targets(part, grade_thresholds=grade_thr, binary_min_votes=bin_min)
        for col in targets.columns:
            part[col] = targets[col].to_numpy()

    # 4. Fit FeatureTransformer STRICTLY on train_df
    logger.info("Stage 4/6: Fitting sparse FeatureTransformer on train split only")
    feat_cfg = cfg["features"]
    fe = FeatureTransformer(
        tfidf_max_features=int(feat_cfg["tfidf_max_features"]),
        tfidf_ngram_range=(int(feat_cfg["tfidf_ngram_range"][0]), int(feat_cfg["tfidf_ngram_range"][1])),
        tfidf_min_df=int(feat_cfg["tfidf_min_df"]),
        tfidf_sublinear_tf=bool(feat_cfg["tfidf_sublinear_tf"]),
        reference_date=ref_date,
    )
    X_train_all = fe.fit_transform(train_df)
    X_val_all = fe.transform(val_df)
    X_test_all = fe.transform(test_df)

    # Double-check zero leakage on every feature set
    for fs_cols in FEATURE_SETS.values():
        assert_no_target_leakage(fs_cols)

    eval_cfg = dict(cfg["evaluation"])
    if fast:
        eval_cfg["bootstrap_samples"] = 50
    k_values = tuple(int(k) for k in eval_cfg["k_values"])
    n_boot = int(eval_cfg["bootstrap_samples"])
    conf = float(eval_cfg["confidence_level"])

    # 5. Baselines + Multi-Model Comparison on default feature set
    logger.info("Stage 5/6: Evaluating baselines, model suite, and feature ablations")
    baseline_results = _evaluate_heuristic_baselines(test_df, X_test_all, eval_cfg)

    default_fs_name = str(feat_cfg["default_feature_set"])
    default_cols = list(FEATURE_SETS[default_fs_name])

    model_results: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, BaseRanker] = {}
    model_names = [
        "ridge_pointwise",
        "logistic_pairwise",
        "random_forest_pairwise",
        "lightgbm_regressor",
        "lightgbm_lambdamart",
    ]
    for m_name in model_names:
        m_params = dict(cfg["models"].get(m_name, {}))
        if fast and "n_estimators" in m_params:
            m_params["n_estimators"] = min(int(m_params["n_estimators"]), 60)
        if m_name in ("logistic_pairwise", "random_forest_pairwise"):
            m_params.setdefault(
                "max_pairs_per_product",
                int(cfg["pairwise"]["max_pairs_per_product"]),
            )
        ranker = build_ranker(m_name, m_params)
        t0 = time.perf_counter()
        ranker.fit(
            X_train_all[default_cols],
            train_df["relevance_grade"],
            train_df["log_helpful_votes"],
            train_df["product_id"],
            X_val=X_val_all[default_cols],
            y_grade_val=val_df["relevance_grade"],
            y_cont_val=val_df["log_helpful_votes"],
            groups_val=val_df["product_id"],
        )
        train_sec = round(time.perf_counter() - t0, 3)

        val_scores = ranker.score(X_val_all[default_cols], product_ids=val_df["product_id"])
        test_scores = ranker.score(X_test_all[default_cols], product_ids=test_df["product_id"])

        val_eval = evaluate_predictions(
            val_df, val_scores, k_values=k_values, n_bootstrap=n_boot, confidence=conf, seed=seed
        )
        test_eval = evaluate_predictions(
            test_df, test_scores, k_values=k_values, n_bootstrap=n_boot, confidence=conf, seed=seed
        )
        model_results[m_name] = {
            "family": ranker.family,
            "train_seconds": train_sec,
            "val": val_eval,
            "test": test_eval,
            "feature_importance": ranker.feature_importance(default_cols),
        }
        trained_models[m_name] = ranker
        val_metrics: dict[str, Any] = val_eval["metrics"]  # type: ignore[assignment]
        test_metrics: dict[str, Any] = test_eval["metrics"]  # type: ignore[assignment]
        logger.info(
            "Model %s | val NDCG@5=%.4f | test NDCG@5=%.4f | test NDCG@10=%.4f | test PairAcc=%.4f",
            m_name,
            val_metrics["ndcg@5"],
            test_metrics["ndcg@5"],
            test_metrics["ndcg@10"],
            test_metrics["pairwise_acc"],
        )

    # Select winner strictly by 5-fold GroupKFold CV promotion (if configured) or val NDCG@5 (never test set!)
    promoted = eval_cfg.get("promoted_model")
    if promoted and str(promoted) in trained_models:
        best_model_name = str(promoted)
        selection_criterion = "5fold_groupkfold_cv_ndcg@5"
    else:
        best_model_name = max(
            model_results.keys(),
            key=lambda m: float(model_results[m]["val"]["metrics"]["ndcg@5"]),
        )
        selection_criterion = "validation_ndcg@5"
    best_ranker = trained_models[best_model_name]

    # Feature ablation using winner's model family
    ablation_results: dict[str, dict[str, Any]] = {}
    for fs_name, fs_cols_tuple in FEATURE_SETS.items():
        ab_cols = list(fs_cols_tuple)
        ab_params = dict(cfg["models"].get(best_model_name, {}))
        if fast and "n_estimators" in ab_params:
            ab_params["n_estimators"] = min(int(ab_params["n_estimators"]), 60)
        ab_ranker = build_ranker(best_model_name, ab_params)
        ab_ranker.fit(
            X_train_all[ab_cols],
            train_df["relevance_grade"],
            train_df["log_helpful_votes"],
            train_df["product_id"],
            X_val=X_val_all[ab_cols],
            y_grade_val=val_df["relevance_grade"],
            y_cont_val=val_df["log_helpful_votes"],
            groups_val=val_df["product_id"],
        )
        t_scores = ab_ranker.score(X_test_all[ab_cols], product_ids=test_df["product_id"])
        ablation_results[fs_name] = {
            "n_features": len(ab_cols),
            "test": evaluate_predictions(
                test_df, t_scores, k_values=k_values, n_bootstrap=n_boot, confidence=conf, seed=seed
            ),
        }

    # Bias & error analysis on best model test predictions
    best_test_scores = best_ranker.score(
        X_test_all[default_cols], product_ids=test_df["product_id"]
    )
    bias_report = compute_bias_and_error_report(test_df, X_test_all, best_test_scores, k=5)

    # 6. Persist verified model bundle & experiment registry record
    logger.info("Stage 6/6: Saving verified artifact bundle (%s) & experiment run", best_model_name)
    model_version = f"v2.0.0-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{_config_hash(cfg)[:6]}"
    summary_metrics = dict(model_results[best_model_name]["test"]["metrics"])

    manifest = save_artifact_bundle(
        out_artifacts,
        ranker=best_ranker,
        feature_transformer=fe,
        gibberish_detector=gib_detector,
        model_version=model_version,
        feature_set_name=default_fs_name,
        feature_names=default_cols,
        reference_date=ref_date,
        random_seed=seed,
        dataset_name=dataset_name,
        dataset_sha256=dataset_sha,
        metrics_summary=summary_metrics,
    )

    run_record: dict[str, Any] = {
        "model_version": model_version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "duration_seconds": round(time.perf_counter() - t_start, 2),
        "git_commit": current_git_commit(),
        "config_hash": _config_hash(cfg),
        "random_seed": seed,
        "dataset": {
            "name": dataset_name,
            "sha256": dataset_sha,
            "total_rows_raw": len(df),
            "train_rows_valid": len(train_df),
            "val_rows_valid": len(val_df),
            "test_rows_valid": len(test_df),
            "train_products": int(train_df["product_id"].nunique()),
            "val_products": int(val_df["product_id"].nunique()),
            "test_products": int(test_df["product_id"].nunique()),
        },
        "environment": manifest.environment | {"platform": platform.platform()},
        "selected_model": best_model_name,
        "selection_criterion": selection_criterion,
        "feature_set": default_fs_name,
        "n_features": len(default_cols),
        "gibberish_threshold": gib_detector.threshold,
        "baselines": baseline_results,
        "models": model_results,
        "feature_ablation": ablation_results,
        "bias_and_error_analysis": bias_report,
        "data_quality_summary": {
            "english_ratio": combined_report.get("english_ratio"),
            "gibberish_ratio": combined_report.get("gibberish_ratio"),
            "nonzero_helpful_ratio": combined_report.get("nonzero_helpful_ratio"),
            "duplicate_review_ids": combined_report.get("duplicate_review_ids"),
        },
    }

    run_file = out_experiments / f"{model_version}.json"
    run_file.write_text(json.dumps(run_record, indent=2), encoding="utf-8")
    latest_file = out_experiments.parent / "latest_run.json"
    latest_file.write_text(json.dumps(run_record, indent=2), encoding="utf-8")
    logger.info(
        "Training pipeline COMPLETE in %.1fs | winner=%s | test NDCG@5=%.4f",
        run_record["duration_seconds"],
        best_model_name,
        summary_metrics["ndcg@5"],
    )
    return run_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full leakage-safe training pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--log-json", action="store_true")
    args = parser.parse_args()

    configure_logging(level="INFO", json_format=args.log_json)
    run_training_pipeline(
        args.config,
        data_path=args.data_path,
        artifacts_dir=args.artifacts_dir,
        fast=args.fast,
    )


if __name__ == "__main__":
    main()
