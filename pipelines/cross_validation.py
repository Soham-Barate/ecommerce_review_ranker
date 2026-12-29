"""5-fold GroupKFold cross-validation strictly on development products (test set untouched!)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import t as student_t
from sklearn.model_selection import GroupKFold
from src.evaluation.metrics import evaluate_predictions
from src.features.engineering import FEATURE_SETS, FeatureTransformer, compute_targets
from src.logging_utils import configure_logging
from src.models.rankers import build_ranker
from src.preprocessing.gibberish import MarkovGibberishDetector
from src.preprocessing.text import TextPreprocessor
from src.ranking.splitter import split_by_product
from src.settings import load_yaml_config

logger = logging.getLogger(__name__)


def _t_ci_95(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n < 2:
        m = float(arr.mean()) if n else 0.0
        return [round(m, 6), round(m, 6)]
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(n))
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    return [round(mean - t_crit * se, 6), round(mean + t_crit * se, 6)]


def _preprocess_df(df: pd.DataFrame, prep: TextPreprocessor) -> pd.DataFrame:
    p = pd.DataFrame([r.to_dict() for r in prep.preprocess_batch(df["review_text"].astype(str).tolist())])
    out = pd.concat([df.reset_index(drop=True), p.reset_index(drop=True)], axis=1)
    out = out[out["is_valid_for_ranking"]].reset_index(drop=True)
    tg = compute_targets(out)
    for col in tg.columns:
        out[col] = tg[col].to_numpy()
    return out


def run_grouped_cv(
    config_path: Path = Path("configs/default.yaml"),
    n_splits: int = 5,
    output_path: Path = Path("experiments/groupkfold_cv_results.json"),
) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    df = pd.read_parquet(Path(cfg["paths"]["processed_dir"]) / "reviews.parquet")
    seed = int(cfg["split"]["random_seed"])
    ref_date = str(cfg["data"]["reference_date"])

    # Isolate held-out test products FIRST and NEVER touch them during CV!
    outer = split_by_product(
        df,
        train_size=float(cfg["split"]["train_size"]),
        val_size=float(cfg["split"]["val_size"]),
        test_size=float(cfg["split"]["test_size"]),
        random_state=seed,
    )
    outer.assert_disjoint()
    dev_df = pd.concat([outer.train, outer.val], ignore_index=True)
    test_pids = set(outer.test["product_id"])
    assert set(dev_df["product_id"]).isdisjoint(test_pids), "Test product leaked into dev CV pool!"

    feature_set_name = str(cfg["features"]["default_feature_set"])
    cols = list(FEATURE_SETS[feature_set_name])
    model_names = [
        "ridge_pointwise",
        "logistic_pairwise",
        "random_forest_pairwise",
        "lightgbm_regressor",
        "lightgbm_lambdamart",
    ]

    gkf = GroupKFold(n_splits=n_splits)
    fold_records: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}
    per_product_ndcg: dict[str, list[float]] = {m: [] for m in model_names}

    for fold_idx, (tr_idx, va_idx) in enumerate(
        gkf.split(dev_df, groups=dev_df["product_id"]), start=1
    ):
        fold_tr_raw = dev_df.iloc[tr_idx].reset_index(drop=True)
        fold_va_raw = dev_df.iloc[va_idx].reset_index(drop=True)
        assert set(fold_tr_raw["product_id"]).isdisjoint(set(fold_va_raw["product_id"]))
        assert set(fold_va_raw["product_id"]).isdisjoint(test_pids)

        # Fit gibberish detector + preprocessor + FeatureTransformer STRICTLY inside each fold!
        gib = MarkovGibberishDetector().fit(
            fold_tr_raw["review_text"].astype(str).tolist(),
            quantile=float(cfg["preprocessing"]["gibberish_quantile"]),
            floor=float(cfg["preprocessing"]["gibberish_floor"]),
        )
        prep = TextPreprocessor(
            gibberish_detector=gib,
            langdetect_seed=int(cfg["preprocessing"]["langdetect_seed"]),
        )
        tr_df = _preprocess_df(fold_tr_raw, prep)
        va_df = _preprocess_df(fold_va_raw, prep)

        fe = FeatureTransformer(
            tfidf_max_features=int(cfg["features"]["tfidf_max_features"]),
            tfidf_ngram_range=(
                int(cfg["features"]["tfidf_ngram_range"][0]),
                int(cfg["features"]["tfidf_ngram_range"][1]),
            ),
            tfidf_min_df=int(cfg["features"]["tfidf_min_df"]),
            tfidf_sublinear_tf=bool(cfg["features"]["tfidf_sublinear_tf"]),
            reference_date=ref_date,
        )
        X_tr = fe.fit_transform(tr_df)
        X_va = fe.transform(va_df)
        va_wc = X_va["word_count"].to_numpy(dtype=float)

        for m_name in model_names:
            m_params = dict(cfg["models"].get(m_name, {}))
            if m_name in ("logistic_pairwise", "random_forest_pairwise"):
                m_params.setdefault("max_pairs_per_product", int(cfg["pairwise"]["max_pairs_per_product"]))
            ranker = build_ranker(m_name, m_params)
            ranker.fit(
                X_tr[cols],
                tr_df["relevance_grade"],
                tr_df["log_helpful_votes"],
                tr_df["product_id"],
                X_val=None,  # No peeking at CV val fold during early stopping -> honest fixed iter / regularization!
                y_grade_val=None,
                y_cont_val=None,
                groups_val=None,
            )
            preds = ranker.score(X_va[cols], product_ids=va_df["product_id"])
            ev = evaluate_predictions(va_df, preds, k_values=(5, 10), n_bootstrap=0, seed=seed)
            m: dict[str, Any] = ev["metrics"]  # type: ignore[assignment]
            rho_wc, _ = spearmanr(preds, va_wc)
            fold_records[m_name].append(
                {
                    "fold": fold_idx,
                    "val_products": ev["products_evaluated"],
                    "val_rows": len(va_df),
                    "ndcg@5": m["ndcg@5"],
                    "ndcg@10": m["ndcg@10"],
                    "map@5": m["map@5"],
                    "mrr": m["mrr"],
                    "pairwise_acc": m["pairwise_acc"],
                    "spearman": m["spearman"],
                    "pred_vs_word_count": round(float(0.0 if np.isnan(rho_wc) else rho_wc), 4),
                }
            )
            # Track per-product NDCG@5 variance across all dev products (each appears once in GroupKFold!)
            from src.evaluation.metrics import ndcg_at_k

            for _, grp_idx in va_df.groupby("product_id").groups.items():
                idxs = np.asarray(list(grp_idx), dtype=int)
                if len(idxs) < 2:
                    continue
                order = idxs[np.argsort(-preds[idxs], kind="mergesort")]
                val = ndcg_at_k(va_df["relevance_grade"].to_numpy()[order], 5, exponential=True)
                if not np.isnan(val):
                    per_product_ndcg[m_name].append(float(val))

        logger.info(
            "Fold %d/%d done | %s",
            fold_idx,
            n_splits,
            ", ".join(f"{m}={fold_records[m][-1]['ndcg@5']:.4f}" for m in model_names),
        )

    # Aggregate model rankings & stability across folds
    fold_ranks: dict[str, list[int]] = {m: [] for m in model_names}
    for f_i in range(n_splits):
        ordered = sorted(model_names, key=lambda m: -fold_records[m][f_i]["ndcg@5"])
        for rank_pos, m_key in enumerate(ordered, start=1):
            fold_ranks[m_key].append(rank_pos)

    summary: dict[str, dict[str, Any]] = {}
    for m_name in model_names:
        recs = fold_records[m_name]
        ndcg5 = [r["ndcg@5"] for r in recs]
        ndcg10 = [r["ndcg@10"] for r in recs]
        pacc = [r["pairwise_acc"] for r in recs]
        rho_true = [r["spearman"] for r in recs]
        rho_wc_list = [r["pred_vs_word_count"] for r in recs]
        pp_arr = np.asarray(per_product_ndcg[m_name], dtype=float)
        summary[m_name] = {
            "ndcg@5_mean": round(float(np.mean(ndcg5)), 6),
            "ndcg@5_std": round(float(np.std(ndcg5, ddof=1)), 6),
            "ndcg@5_ci95_t": _t_ci_95(ndcg5),
            "ndcg@10_mean": round(float(np.mean(ndcg10)), 6),
            "ndcg@10_std": round(float(np.std(ndcg10, ddof=1)), 6),
            "pairwise_acc_mean": round(float(np.mean(pacc)), 6),
            "pairwise_acc_std": round(float(np.std(pacc, ddof=1)), 6),
            "spearman_mean": round(float(np.mean(rho_true)), 6),
            "pred_vs_word_count_mean": round(float(np.mean(rho_wc_list)), 4),
            "mean_fold_rank": round(float(np.mean(fold_ranks[m_name])), 2),
            "fold_ranks": fold_ranks[m_name],
            "fold_wins": sum(1 for r in fold_ranks[m_name] if r == 1),
            "per_product_ndcg@5_std": round(float(np.std(pp_arr, ddof=1)), 4),
            "per_product_ndcg@5_iqr": [
                round(float(np.percentile(pp_arr, 25)), 4),
                round(float(np.percentile(pp_arr, 75)), 4),
            ],
            "folds": recs,
        }

    cv_winner = max(summary.keys(), key=lambda m: summary[m]["ndcg@5_mean"])
    report = {
        "n_splits": n_splits,
        "feature_set": feature_set_name,
        "n_features": len(cols),
        "dev_products": int(dev_df["product_id"].nunique()),
        "held_out_test_products_untouched": len(test_pids),
        "early_stopping_note": (
            "LightGBM models trained with fixed n_estimators inside CV folds "
            "to avoid peeking at validation folds during early stopping."
        ),
        "cv_winner": cv_winner,
        "models": summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("5-fold GroupKFold CV COMPLETE | winner=%s (mean NDCG@5=%.4f)", cv_winner, summary[cv_winner]["ndcg@5_mean"])
    return report


if __name__ == "__main__":
    configure_logging(level="INFO", json_format=False)
    rep = run_grouped_cv()
    print("\n=== 5-FOLD GROUPKFOLD SUMMARY ===")
    for k, v in sorted(rep["models"].items(), key=lambda x: -x[1]["ndcg@5_mean"]):
        print(
            f"{k:24s} | NDCG@5={v['ndcg@5_mean']:.4f} +/- {v['ndcg@5_std']:.4f} {v['ndcg@5_ci95_t']} "
            f"| PairAcc={v['pairwise_acc_mean']:.4f} | mean_rank={v['mean_fold_rank']:.2f} "
            f"| wins={v['fold_wins']} | wc_rho={v['pred_vs_word_count_mean']:.4f}"
        )
