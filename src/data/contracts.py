"""Explicit data contracts and schema definitions for reviews and datasets."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Columns strictly prohibited from entering model feature matrices (target leakage guard)
FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "helpful_votes",
        "helpful_vote",
        "total_votes",
        "helpful_ratio",
        "log_votes",
        "log_helpful_votes",
        "relevance_score",
        "relevance_grade",
        "binary_relevant",
        "target",
        "label",
    }
)

CANONICAL_REVIEW_COLUMNS: tuple[str, ...] = (
    "review_id",
    "product_id",
    "user_id",
    "title",
    "review_text",
    "rating",
    "helpful_votes",
    "verified_purchase",
    "has_images",
    "review_timestamp_ms",
    "review_date",
    "source",
)


class ReviewRecord(BaseModel):
    """Canonical validated ecommerce review record."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    review_id: str = Field(..., min_length=1, max_length=128)
    product_id: str = Field(..., min_length=1, max_length=128)
    user_id: str | None = Field(default=None, max_length=128)
    title: str = Field(default="", max_length=512)
    review_text: str = Field(..., min_length=0, max_length=10_000)
    rating: int | None = Field(default=None, ge=1, le=5)
    helpful_votes: int = Field(default=0, ge=0)
    total_votes: int | None = Field(default=None, ge=0)
    verified_purchase: bool = Field(default=False)
    has_images: bool = Field(default=False)
    review_date: str | None = Field(default=None, max_length=32)

    @field_validator("review_date")
    @classmethod
    def validate_iso_date(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"review_date must be ISO-8601 format, got {v!r}") from exc
        return v

    @model_validator(mode="after")
    def validate_vote_consistency(self) -> ReviewRecord:
        if self.total_votes is not None and self.helpful_votes > self.total_votes:
            raise ValueError("helpful_votes cannot exceed total_votes")
        return self


class DatasetProvenance(BaseModel):
    """Auditable dataset lineage record stored alongside ingested data."""

    dataset_name: str
    source_type: Literal["real_public_benchmark", "synthetic_fixture"]
    source_url: str
    license: str
    download_sha256: str
    output_sha256: str
    raw_rows_scanned: int
    sampled_rows: int
    unique_products: int
    unique_users: int
    date_min: str
    date_max: str
    sampling_seed: int
    min_reviews_per_product: int
    max_reviews_per_product: int
    ingested_at_utc: str
    notes: str = ""
