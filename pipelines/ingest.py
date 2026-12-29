"""CLI entrypoint for reproducible real benchmark ingestion & validation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from src.data.ingestion import run_ingestion
from src.logging_utils import configure_logging
from src.settings import load_yaml_config
from src.validation.gates import evaluate_quality_gates
from src.validation.quality import compute_quality_report

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest real ecommerce review benchmark dataset.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--log-json", action="store_true")
    args = parser.parse_args()

    configure_logging(level="INFO", json_format=args.log_json)
    cfg = load_yaml_config(args.config)
    provenance = run_ingestion(cfg, force_download=args.force_download)

    parquet_path = Path(cfg["paths"]["processed_dir"]) / "reviews.parquet"
    df = pd.read_parquet(parquet_path)
    report = compute_quality_report(df, is_english_col=None, is_gibberish_col=None)
    gate_checks = evaluate_quality_gates(report, cfg["quality_gates"], raise_on_failure=True)

    quality_out = Path(cfg["paths"]["processed_dir"]) / "data_quality_raw.json"
    quality_out.write_text(
        json.dumps(
            {
                "provenance": provenance.model_dump(),
                "quality_report": report,
                "gate_checks": [c.__dict__ for c in gate_checks],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Data ingestion & quality gates PASSED (%d rows, %d products)",
        provenance.sampled_rows,
        provenance.unique_products,
    )


if __name__ == "__main__":
    main()
