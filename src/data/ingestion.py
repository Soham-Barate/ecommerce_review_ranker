"""Reproducible ingestion for real public ecommerce reviews (Amazon Reviews 2023)."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.data.contracts import CANONICAL_REVIEW_COLUMNS, DatasetProvenance

logger = logging.getLogger(__name__)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading it fully into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _deterministic_review_id(
    product_id: str, user_id: str, timestamp_ms: int, text: str
) -> str:
    payload = f"{product_id}|{user_id}|{timestamp_ms}|{text[:120]}".encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def download_dataset(url: str, dest: Path, force: bool = False) -> Path:
    """Download public benchmark archive to local cache if absent."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        logger.info("Using cached archive: %s (%d bytes)", dest, dest.stat().st_size)
        return dest

    if not url.startswith("https://"):
        raise ValueError(f"Only HTTPS download URLs are allowed, got: {url}")

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading benchmark dataset from %s -> %s", url, dest)
    req = urllib.request.Request(  # noqa: S310
        url,
        headers={"User-Agent": "ecommerce-review-ranker/2.0 (academic benchmark ingestion)"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:  # noqa: S310  # nosec B310
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp_path.replace(dest)
    logger.info("Download complete: %d bytes", dest.stat().st_size)
    return dest


def parse_amazon_jsonl_gz(
    archive_path: Path,
    source_name: str,
    max_raw_rows: int | None = None,
) -> tuple[pd.DataFrame, int]:
    """Stream-parse Amazon Reviews 2023 JSONL.GZ into canonical DataFrame."""
    records: list[dict[str, Any]] = []
    rows_scanned = 0

    with gzip.open(archive_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows_scanned += 1
            if max_raw_rows is not None and rows_scanned > max_raw_rows:
                rows_scanned -= 1
                break
            obj = json.loads(line)
            product_id = str(obj.get("parent_asin") or obj.get("asin") or "").strip()
            user_id = str(obj.get("user_id") or "").strip()
            review_text = str(obj.get("text") or "").strip()
            title = str(obj.get("title") or "").strip()

            if not product_id or not review_text:
                continue

            ts_raw = obj.get("timestamp")
            try:
                ts_ms = int(ts_raw) if ts_raw is not None else 0
            except (TypeError, ValueError):
                ts_ms = 0

            try:
                rating = round(float(obj.get("rating", 0)))
            except (TypeError, ValueError):
                rating = 0
            if rating < 1 or rating > 5:
                continue

            try:
                helpful_votes = max(0, int(obj.get("helpful_vote", 0) or 0))
            except (TypeError, ValueError):
                helpful_votes = 0

            verified = bool(obj.get("verified_purchase", False))
            images = obj.get("images") or []
            has_images = isinstance(images, list) and len(images) > 0

            review_date = ""
            if ts_ms > 0:
                review_date = (
                    datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).date().isoformat()
                )

            review_id = _deterministic_review_id(
                product_id, user_id, ts_ms, review_text
            )

            records.append(
                {
                    "review_id": review_id,
                    "product_id": product_id,
                    "user_id": user_id or "anonymous",
                    "title": title,
                    "review_text": review_text,
                    "rating": rating,
                    "helpful_votes": helpful_votes,
                    "verified_purchase": verified,
                    "has_images": has_images,
                    "review_timestamp_ms": ts_ms,
                    "review_date": review_date,
                    "source": source_name,
                }
            )

    df = pd.DataFrame.from_records(records, columns=list(CANONICAL_REVIEW_COLUMNS))
    return df, rows_scanned


def sample_product_groups(
    df: pd.DataFrame,
    *,
    min_reviews_per_product: int = 8,
    max_products: int = 1500,
    max_reviews_per_product: int = 40,
    min_helpful_signal_products_ratio: float = 0.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically sample products with sufficient reviews for ranking evaluation."""
    if df.empty:
        raise ValueError("Cannot sample from empty DataFrame")

    # Deduplicate exact review_id and exact (product_id, user_id, review_text)
    df = df.drop_duplicates(subset=["review_id"]).drop_duplicates(
        subset=["product_id", "user_id", "review_text"]
    )
    df = df[df["review_date"] != ""].copy()

    work = df.copy()
    work["_is_pos_helpful"] = (work["helpful_votes"] > 0).astype(np.int8)
    prod_stats = (
        work.groupby("product_id", as_index=False, sort=False)
        .agg(
            review_count=("review_id", "count"),
            helpful_positive=("_is_pos_helpful", "sum"),
            helpful_distinct=("helpful_votes", "nunique"),
        )
    )

    eligible = prod_stats[
        (prod_stats["review_count"] >= min_reviews_per_product)
        & (prod_stats["helpful_distinct"] >= 2)
    ].sort_values("product_id")

    if eligible.empty:
        raise ValueError("No eligible products met min_reviews_per_product and signal criteria")

    rng = np.random.default_rng(seed)

    # Prefer a stratified sample with both high-signal and typical products
    high_signal = eligible[eligible["helpful_positive"] >= 2]["product_id"].to_numpy()
    other_signal = eligible[eligible["helpful_positive"] < 2]["product_id"].to_numpy()

    target_n = min(max_products, len(eligible))
    n_high = min(len(high_signal), max(1, round(target_n * min_helpful_signal_products_ratio)))
    n_other = min(len(other_signal), target_n - n_high)
    if n_high + n_other < target_n and len(high_signal) > n_high:
        n_high = min(len(high_signal), target_n - n_other)

    chosen_high = (
        rng.choice(high_signal, size=n_high, replace=False) if n_high > 0 else np.array([])
    )
    chosen_other = (
        rng.choice(other_signal, size=n_other, replace=False) if n_other > 0 else np.array([])
    )
    chosen_products = set(chosen_high.tolist() + chosen_other.tolist())

    sampled = df[df["product_id"].isin(chosen_products)].copy()

    # Cap huge products deterministically so NDCG isn't dominated by a few mega-ASINS
    capped_frames: list[pd.DataFrame] = []
    for pid, group in sampled.groupby("product_id", sort=True):
        if len(group) > max_reviews_per_product:
            # Deterministic per-product seed derived from hash
            p_seed = int(hashlib.sha256(f"{seed}:{pid}".encode()).hexdigest()[:8], 16)
            capped_frames.append(group.sample(n=max_reviews_per_product, random_state=p_seed))
        else:
            capped_frames.append(group)

    result = (
        pd.concat(capped_frames, ignore_index=True)
        .sort_values(["product_id", "review_timestamp_ms", "review_id"])
        .reset_index(drop=True)
    )
    return result


def persist_to_duckdb_and_parquet(
    df: pd.DataFrame,
    parquet_path: Path,
    duckdb_path: Path,
) -> None:
    """Persist curated dataset to Parquet and build analytical DuckDB tables/views."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(parquet_path, index=False)

    con = duckdb.connect(str(duckdb_path))
    try:
        con.register("sampled_df", df)
        con.execute("CREATE OR REPLACE TABLE reviews AS SELECT * FROM sampled_df")
        con.execute(
            """
            CREATE OR REPLACE VIEW product_summary AS
            SELECT
                product_id,
                COUNT(*) AS review_count,
                ROUND(AVG(rating), 3) AS avg_rating,
                SUM(helpful_votes) AS total_helpful_votes,
                SUM(CASE WHEN helpful_votes > 0 THEN 1 ELSE 0 END) AS reviews_with_votes,
                ROUND(AVG(CASE WHEN verified_purchase THEN 1.0 ELSE 0.0 END), 3) AS verified_ratio,
                ROUND(AVG(LENGTH(review_text)), 1) AS avg_char_length,
                MIN(review_date) AS first_review_date,
                MAX(review_date) AS last_review_date
            FROM reviews
            GROUP BY product_id
            ORDER BY review_count DESC, product_id ASC
            """
        )
        con.execute(
            """
            CREATE OR REPLACE VIEW rating_distribution AS
            SELECT
                rating,
                COUNT(*) AS review_count,
                ROUND(AVG(helpful_votes), 3) AS mean_helpful_votes,
                MEDIAN(helpful_votes) AS median_helpful_votes,
                ROUND(AVG(LENGTH(review_text)), 1) AS mean_char_length
            FROM reviews
            GROUP BY rating
            ORDER BY rating
            """
        )
    finally:
        con.close()


def run_ingestion(config: dict[str, Any], force_download: bool = False) -> DatasetProvenance:
    """Execute end-to-end reproducible ingestion and write provenance manifest."""
    data_cfg = config["data"]
    paths_cfg = config["paths"]

    raw_dir = Path(paths_cfg["raw_dir"])
    processed_dir = Path(paths_cfg["processed_dir"])
    archive_path = raw_dir / f"{data_cfg['source_name']}.jsonl.gz"

    download_dataset(data_cfg["source_url"], archive_path, force=force_download)
    download_hash = sha256_file(archive_path)

    raw_df, rows_scanned = parse_amazon_jsonl_gz(
        archive_path=archive_path,
        source_name=data_cfg["source_name"],
    )
    sampled_df = sample_product_groups(
        raw_df,
        min_reviews_per_product=int(data_cfg["min_reviews_per_product"]),
        max_products=int(data_cfg["max_products"]),
        max_reviews_per_product=int(data_cfg["max_reviews_per_product"]),
        min_helpful_signal_products_ratio=float(data_cfg["min_helpful_signal_products_ratio"]),
        seed=int(data_cfg["random_seed"]),
    )

    parquet_path = processed_dir / "reviews.parquet"
    duckdb_path = Path(paths_cfg["duckdb_path"])
    persist_to_duckdb_and_parquet(sampled_df, parquet_path, duckdb_path)
    output_hash = sha256_file(parquet_path)

    provenance = DatasetProvenance(
        dataset_name=data_cfg["source_name"],
        source_type="real_public_benchmark",
        source_url=data_cfg["source_url"],
        license=data_cfg["license"],
        download_sha256=download_hash,
        output_sha256=output_hash,
        raw_rows_scanned=rows_scanned,
        sampled_rows=len(sampled_df),
        unique_products=int(sampled_df["product_id"].nunique()),
        unique_users=int(sampled_df["user_id"].nunique()),
        date_min=str(sampled_df["review_date"].min()),
        date_max=str(sampled_df["review_date"].max()),
        sampling_seed=int(data_cfg["random_seed"]),
        min_reviews_per_product=int(data_cfg["min_reviews_per_product"]),
        max_reviews_per_product=int(data_cfg["max_reviews_per_product"]),
        ingested_at_utc=datetime.now(UTC).isoformat(),
        notes=(
            "Amazon Reviews 2023 provides helpful_vote counts without total/downvote counts. "
            "Exact duplicates removed. Products capped deterministically for balanced ranking evaluation."
        ),
    )

    prov_path = processed_dir / "provenance.json"
    prov_path.write_text(provenance.model_dump_json(indent=2), encoding="utf-8")
    logger.info(
        "Ingestion complete: %d rows across %d products saved to %s",
        provenance.sampled_rows,
        provenance.unique_products,
        parquet_path,
        extra={"event": "ingestion_complete", "rows": provenance.sampled_rows},
    )
    return provenance
