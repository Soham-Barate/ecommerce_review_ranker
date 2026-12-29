"""Real inference latency & throughput benchmark across batch sizes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from src.data.synthetic import make_synthetic_fixture
from src.inference.service import InferenceService
from src.settings import get_settings


def run_benchmark(
    artifacts_dir: Path,
    batch_sizes: tuple[int, ...] = (10, 50, 100, 200),
    iterations: int = 15,
    output_path: Path | None = None,
) -> dict[str, Any]:
    svc = InferenceService(artifacts_dir=artifacts_dir, verify_checksums=True)
    svc.load()

    results: list[dict[str, Any]] = []
    for n in batch_sizes:
        df = make_synthetic_fixture(n_products=1, reviews_per_product=n, seed=42)
        payload = df.to_dict(orient="records")

        # Warm-up
        svc.rank_product_reviews(payload)

        latencies_ms: list[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            out = svc.rank_product_reviews(payload)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert out["total_reviews"] == n

        arr = np.asarray(latencies_ms, dtype=float)
        mean_ms = float(arr.mean())
        reviews_per_sec = float(n / (mean_ms / 1000.0)) if mean_ms > 0 else 0.0
        results.append(
            {
                "batch_size": n,
                "iterations": iterations,
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "p99_ms": round(float(np.percentile(arr, 99)), 2),
                "mean_ms": round(mean_ms, 2),
                "reviews_per_sec": round(reviews_per_sec, 1),
            }
        )

    summary = {
        "model_version": svc.model_version,
        "model_name": svc.model_name,
        "benchmarks": results,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark inference latency and throughput.")
    parser.add_argument("--artifacts-dir", type=Path, default=get_settings().artifacts_dir)
    parser.add_argument("--output", type=Path, default=Path("experiments/inference_benchmark.json"))
    parser.add_argument("--iterations", type=int, default=15)
    args = parser.parse_args()

    summary = run_benchmark(
        args.artifacts_dir,
        iterations=args.iterations,
        output_path=args.output,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
