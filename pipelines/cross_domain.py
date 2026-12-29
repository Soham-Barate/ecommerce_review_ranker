"""Cross-domain generalization evaluation on an unseen Amazon Reviews 2023 category."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.data.ingestion import (
    download_dataset,
    parse_amazon_jsonl_gz,
    sample_product_groups,
    sha256_file,
)
from src.evaluation.metrics import evaluate_predictions
from src.features.engineering import FeatureTransformer, compute_targets
from src.logging_utils import configure_logging
from src.models.artifacts import load_artifact_bundle
from src.models.rankers import build_ranker
from src.preprocessing.gibberish import MarkovGibberishDetector
from src.preprocessing.text import TextPreprocessor
from src.ranking.splitter import split_by_product
from src.settings import load_yaml_config

logger = logging.getLogger(__name__)

TARGET_CATEGORY = "Appliances"
TARGET_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
    "review_categories/Appliances.jsonl.gz"
)


def _prep(df: pd.DataFrame, prep: TextPreprocessor) -> pd.DataFrame:
    p = pd.DataFrame([r.to_dict() for r in prep.preprocess_batch(df["review_text"].astype(str).tolist())])
    out = pd.concat([df.reset_index(drop=True), p.reset_index(drop=True)], axis=1)
    out = out[out["is_valid_for_ranking"]].reset_index(drop=True)
    tg = compute_targets(out)
    for col in tg.columns:
        out[col] = tg[col].to_numpy()
    return out


def run_cross_domain_eval(
    config_path: Path = Path("configs/default.yaml"),
    artifacts_dir: Path = Path("artifacts"),
    output_path: Path = Path("experiments/cross_domain_appliances.json"),
    *,
    max_products: int = 350,
    max_raw_rows: int = 250_000,
) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    raw_dir = Path(cfg["paths"]["raw_dir"])
    archive = raw_dir / f"amazon_reviews_2023_{TARGET_CATEGORY.lower()}.jsonl.gz"

    download_dataset(TARGET_URL, archive, force=False)
    archive_sha = sha256_file(archive)

    raw_df, rows_scanned = parse_amazon_jsonl_gz(
        archive, source_name=f"amazon_reviews_2023_{TARGET_CATEGORY.lower()}", max_raw_rows=max_raw_rows
    )
    sampled = sample_product_groups(
        raw_df,
        min_reviews_per_product=8,
        max_products=max_products,
        max_reviews_per_product=40,
        min_helpful_signal_products_ratio=0.5,
        seed=42,
    )

    bundle = load_artifact_bundle(artifacts_dir)
    prep = TextPreprocessor(
        gibberish_detector=bundle.gibberish_detector,
        langdetect_seed=int(cfg["preprocessing"]["langdetect_seed"]),
    )
    ext_df = _prep(sampled, prep)
    X_ext = bundle.feature_transformer.transform(ext_df)
    cols = bundle.manifest.feature_names

    # 1. Zero-shot transfer evaluation: All_Beauty-trained shipped model -> Appliances
    zs_scores = bundle.ranker.score(X_ext[cols])
    zs_eval = evaluate_predictions(ext_df, zs_scores, k_values=(5, 10), n_bootstrap=300, seed=42)
    wc_arr = X_ext["word_count"].to_numpy(dtype=float)
    zs_wc_rho, _ = spearmanr(zs_scores, wc_arr)

    # 2. Zero-shot baselines on Appliances
    rng = np.random.default_rng(42)
    baselines = {
        "random_order": evaluate_predictions(ext_df, rng.random(len(ext_df)), k_values=(5, 10), n_bootstrap=200, seed=42)["metrics"],
        "word_count_only": evaluate_predictions(ext_df, wc_arr, k_values=(5, 10), n_bootstrap=200, seed=42)["metrics"],
        "rating_desc": evaluate_predictions(ext_df, ext_df["rating"].to_numpy(dtype=float), k_values=(5, 10), n_bootstrap=200, seed=42)["metrics"],
        "recency_newest_first": evaluate_predictions(ext_df, ext_df["review_timestamp_ms"].to_numpy(dtype=float), k_values=(5, 10), n_bootstrap=200, seed=42)["metrics"],
    }

    # 3. Also evaluate zero-shot LogisticPairwise trained on All_Beauty dev split!
    ab_df = pd.read_parquet(Path(cfg["paths"]["processed_dir"]) / "reviews.parquet")
    ab_split = split_by_product(ab_df, random_state=42)
    ab_gib = MarkovGibberishDetector().fit(ab_split.train["review_text"].astype(str).tolist())
    ab_prep = TextPreprocessor(gibberish_detector=ab_gib, langdetect_seed=0)
    ab_tr = _prep(ab_split.train, ab_prep)
    ab_fe = FeatureTransformer(reference_date=str(cfg["data"]["reference_date"]))
    X_ab_tr = ab_fe.fit_transform(ab_tr)
    lp = build_ranker("logistic_pairwise", dict(cfg["models"]["logistic_pairwise"]))
    lp.fit(X_ab_tr[cols], ab_tr["relevance_grade"], ab_tr["log_helpful_votes"], ab_tr["product_id"])
    X_ext_ab = ab_fe.transform(ext_df)
    lp_scores = lp.score(X_ext_ab[cols])
    lp_eval = evaluate_predictions(ext_df, lp_scores, k_values=(5, 10), n_bootstrap=300, seed=42)
    lp_wc_rho, _ = spearmanr(lp_scores, X_ext_ab["word_count"].to_numpy(dtype=float))

    # Distribution comparison: All_Beauty vs Appliances
    true_wc_rho, _ = spearmanr(ext_df["log_helpful_votes"].to_numpy(dtype=float), wc_arr)
    report = {
        "source_domain": "amazon_reviews_2023_all_beauty",
        "target_domain": f"amazon_reviews_2023_{TARGET_CATEGORY.lower()}",
        "target_url": TARGET_URL,
        "archive_sha256": archive_sha,
        "license": "Public academic research dataset (McAuley Lab, UCSD — Amazon Reviews 2023)",
        "raw_rows_scanned": rows_scanned,
        "sampled_rows_valid": len(ext_df),
        "unique_products": int(ext_df["product_id"].nunique()),
        "distribution_shift": {
            "all_beauty_mean_rating": round(float(ab_df["rating"].mean()), 3),
            "appliances_mean_rating": round(float(ext_df["rating"].mean()), 3),
            "all_beauty_nonzero_helpful_rate": round(float((ab_df["helpful_votes"] > 0).mean()), 4),
            "appliances_nonzero_helpful_rate": round(float((ext_df["helpful_votes"] > 0).mean()), 4),
            "appliances_mean_words": round(float(wc_arr.mean()), 2),
            "appliances_true_helpful_vs_wc_rho": round(float(true_wc_rho), 4),
        },
        "zero_shot_shipped_model": {
            "model_name": bundle.manifest.model_name,
            "model_version": bundle.manifest.model_version,
            "feature_set": bundle.manifest.feature_set_name,
            "pred_vs_word_count_rho": round(float(zs_wc_rho), 4),
            **zs_eval,
        },
        "zero_shot_logistic_pairwise": {
            "feature_set": bundle.manifest.feature_set_name,
            "pred_vs_word_count_rho": round(float(lp_wc_rho), 4),
            **lp_eval,
        },
        "target_domain_baselines": baselines,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Cross-domain eval complete -> %s", output_path)
    return report


if __name__ == "__main__":
    configure_logging(level="INFO", json_format=False)
    rep = run_cross_domain_eval()
    print(json.dumps(rep, indent=2))
