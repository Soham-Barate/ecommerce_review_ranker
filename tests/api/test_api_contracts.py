"""FastAPI contract, readiness, validation, security, and exception-safety tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.api.main import create_app
from fastapi.testclient import TestClient
from src.inference.service import InferenceService
from src.settings import AppSettings

pytestmark = pytest.mark.api


def _make_client(artifacts_dir: Path, *, max_batch: int = 200, max_bytes: int = 2_000_000) -> TestClient:
    settings = AppSettings(
        artifacts_dir=artifacts_dir,
        api_max_batch_size=max_batch,
        api_max_request_bytes=max_bytes,
        api_verify_checksums=True,
        log_json=False,
    )
    svc = InferenceService(artifacts_dir=artifacts_dir, verify_checksums=True, enable_langdetect=False)
    app = create_app(settings=settings, inference_service=svc)
    return TestClient(app)


def test_readiness_returns_503_when_model_missing(tmp_path: Path) -> None:
    empty_dir = tmp_path / "missing_artifacts"
    with _make_client(empty_dir) as client:
        # Process is alive
        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json()["status"] == "alive"

        # Readiness MUST fail closed with 503 when model bundle is missing
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["status"] == "not_ready"
        assert ready.json()["model_loaded"] is False

        # Backward-compat /health also reports 503
        health = client.get("/health")
        assert health.status_code == 503

        # Ranking returns 503 without leaking filesystem paths
        resp = client.post(
            "/v1/rank",
            json={"reviews": [{"review_id": "r1", "product_id": "p1", "review_text": "Good"}]},
        )
        assert resp.status_code == 503
        assert str(empty_dir) not in resp.text


def test_valid_single_product_ranking_and_explanations(trained_test_artifacts: Path) -> None:
    with _make_client(trained_test_artifacts) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"
        assert ready.json()["model_loaded"] is True

        resp = client.post(
            "/v1/rank",
            headers={"X-Correlation-ID": "cid-test-123"},
            json={
                "include_explanations": True,
                "reviews": [
                    {
                        "review_id": "r1",
                        "product_id": "B001",
                        "title": "Solid",
                        "review_text": "After three weeks of daily use this product works smoothly with zero leaks.",
                        "rating": 5,
                        "verified_purchase": True,
                        "has_images": True,
                        "review_date": "2023-08-01",
                    },
                    {
                        "review_id": "r2",
                        "product_id": "B001",
                        "review_text": "Okay.",
                        "rating": 3,
                    },
                    {
                        "review_id": "r3",
                        "product_id": "B001",
                        "review_text": "asdf jkl qoieurop zxcvbnm qwert",
                        "rating": 1,
                    },
                ],
            },
        )
        assert resp.status_code == 200
        assert resp.headers["X-Correlation-ID"] == "cid-test-123"
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Frame-Options"] == "DENY"
        body = resp.json()
        assert body["mode"] == "single_product"
        assert body["correlation_id"] == "cid-test-123"
        ranked = body["ranked_reviews"]
        assert len(ranked) == 3
        assert ranked[-1]["review_id"] == "r3"
        assert ranked[-1]["is_valid_for_ranking"] is False
        assert ranked[0]["explanation"] is not None


def test_mixed_product_rejected_and_grouped_allowed(trained_test_artifacts: Path) -> None:
    payload = {
        "reviews": [
            {"review_id": "r1", "product_id": "P1", "review_text": "Good durable build."},
            {"review_id": "r2", "product_id": "P2", "review_text": "Arrived cracked."},
        ]
    }
    with _make_client(trained_test_artifacts) as client:
        rejected = client.post("/v1/rank", json=payload)
        assert rejected.status_code == 400
        assert "Mixed-product" in rejected.json()["message"]

        grouped = client.post("/v1/rank", json={**payload, "group_by_product": True})
        assert grouped.status_code == 200
        body = grouped.json()
        assert body["mode"] == "grouped_by_product"
        assert len(body["groups"]) == 2
        assert body["ranked_reviews"] is None


def test_malformed_empty_duplicate_oversized_requests(trained_test_artifacts: Path) -> None:
    with _make_client(trained_test_artifacts, max_batch=2, max_bytes=2048) as client:
        # Empty list rejected (422)
        assert client.post("/v1/rank", json={"reviews": []}).status_code == 422

        # Unknown extra field rejected (extra="forbid")
        assert (
            client.post(
                "/v1/rank",
                json={
                    "reviews": [
                        {
                            "review_id": "r1",
                            "product_id": "P1",
                            "review_text": "Good",
                            "helpful_votes": 999,  # Must NOT be accepted as cold-start feature
                        }
                    ]
                },
            ).status_code
            == 422
        )

        # Invalid rating bounds
        assert (
            client.post(
                "/v1/rank",
                json={"reviews": [{"review_id": "r1", "product_id": "P1", "review_text": "x", "rating": 9}]},
            ).status_code
            == 422
        )

        # Duplicate review_id in same product
        assert (
            client.post(
                "/v1/rank",
                json={
                    "reviews": [
                        {"review_id": "dup", "product_id": "P1", "review_text": "One"},
                        {"review_id": "dup", "product_id": "P1", "review_text": "Two"},
                    ]
                },
            ).status_code
            == 422
        )

        # Exceeding batch size limit
        assert (
            client.post(
                "/v1/rank",
                json={
                    "reviews": [
                        {"review_id": f"r{i}", "product_id": "P1", "review_text": "Good item"}
                        for i in range(3)
                    ]
                },
            ).status_code
            == 400
        )

        # Exceeding byte limit
        huge = client.post(
            "/v1/rank",
            json={
                "reviews": [
                    {"review_id": "r1", "product_id": "P1", "review_text": "a" * 3000}
                ]
            },
        )
        assert huge.status_code == 413
        assert huge.json()["error_code"] == "payload_too_large"


def test_chunked_body_and_invalid_content_length_rejected(trained_test_artifacts: Path) -> None:
    with _make_client(trained_test_artifacts, max_bytes=1024) as client:
        # Invalid Content-Length header rejected with 400
        bad_hdr = client.post(
            "/v1/rank",
            content=b'{"reviews":[]}',
            headers={"Content-Type": "application/json", "Content-Length": "not-an-int"},
        )
        assert bad_hdr.status_code == 400
        assert bad_hdr.json()["error_code"] == "invalid_content_length"

        # Streaming/chunked body without Content-Length exceeding 1024 bytes rejected with 413
        def gen():
            yield b'{"reviews":[{"review_id":"r1","product_id":"P1","review_text":"'
            yield b"x" * 1500
            yield b'"}]}'

        chunked = client.post(
            "/v1/rank",
            content=gen(),
            headers={"Content-Type": "application/json"},
        )
        assert chunked.status_code == 413
        assert chunked.json()["error_code"] == "payload_too_large"
