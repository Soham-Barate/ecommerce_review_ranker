"""Portable end-to-end demo against the rehabilitated Review Ranker API."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_demo(port: int = 8001) -> int:
    print("Starting Review Ranker API (v2.0.0)...")
    env = {**os.environ, "RANKER_API_VERIFY_CHECKSUMS": "true"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.api.main:app", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT),
        env=env,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        ready = False
        for _ in range(30):
            if proc.poll() is not None:
                _, stderr = proc.communicate()
                print(f"API exited prematurely:\n{stderr.decode(errors='replace')}")
                return 1
            try:
                resp = requests.get(f"{base_url}/health/ready", timeout=2)
                if resp.status_code == 200:
                    ready = True
                    print("API is ready:", resp.json())
                    break
            except requests.RequestException:
                time.sleep(0.5)

        if not ready:
            print("API did not become ready within timeout.")
            return 1

        payload = {
            "include_explanations": True,
            "reviews": [
                {
                    "review_id": "demo_1",
                    "product_id": "B0DEMO001",
                    "title": "Detailed 3-week update",
                    "review_text": (
                        "After three weeks of daily use on sensitive skin, this serum absorbs "
                        "quickly with zero residue. The glass dropper prevents leaks and the "
                        "bottle still looks almost full. Slight fragrance at first, fades in 2 minutes."
                    ),
                    "rating": 4,
                    "verified_purchase": True,
                    "has_images": True,
                    "review_date": "2023-07-10",
                },
                {
                    "review_id": "demo_2",
                    "product_id": "B0DEMO001",
                    "title": "ok",
                    "review_text": "Works fine I guess.",
                    "rating": 3,
                    "verified_purchase": False,
                    "review_date": "2023-09-20",
                },
                {
                    "review_id": "demo_3",
                    "product_id": "B0DEMO001",
                    "title": "Broke immediately",
                    "review_text": (
                        "The pump snapped off after two days of normal use. Packaging had no "
                        "protective seal and liquid leaked inside the box. Returned for a refund."
                    ),
                    "rating": 1,
                    "verified_purchase": True,
                    "review_date": "2023-06-05",
                },
                {
                    "review_id": "demo_4",
                    "product_id": "B0DEMO001",
                    "title": "spam",
                    "review_text": "asdf jkl qoieurop zxcvbnm qwert",
                    "rating": 5,
                    "verified_purchase": False,
                    "review_date": "2023-09-25",
                },
            ],
        }
        resp = requests.post(f"{base_url}/v1/rank", json=payload, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        print(f"\nCorrelation ID: {data['correlation_id']}")
        for item in data["ranked_reviews"]:
            print(
                f"#{item['rank']} | score={item['ranking_score']:.4f} | "
                f"valid={item['is_valid_for_ranking']} | "
                f"reason={item['exclusion_reason']} | {item['review_text'][:65]}"
            )
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(run_demo())
