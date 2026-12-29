"""Strict Pydantic v2 request/response schemas for the Review Ranker API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ReviewRequestItem(BaseModel):
    """Single review submitted for cold-start helpfulness ranking."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    review_id: str = Field(..., min_length=1, max_length=128)
    product_id: str = Field(..., min_length=1, max_length=128)
    user_id: str | None = Field(default=None, max_length=128)
    title: str = Field(default="", max_length=512)
    review_text: str = Field(..., min_length=0, max_length=10_000)
    rating: int | None = Field(default=None, ge=1, le=5)
    verified_purchase: bool = Field(default=False)
    has_images: bool = Field(default=False)
    review_date: str | None = Field(default=None, max_length=32)

    @field_validator("review_date")
    @classmethod
    def validate_date(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("review_date must be a valid ISO-8601 date string") from exc
        return value


class RankRequest(BaseModel):
    """Explicit request envelope for ranking reviews."""

    model_config = ConfigDict(extra="forbid")

    reviews: list[ReviewRequestItem] = Field(..., min_length=1, max_length=200)
    include_explanations: bool = Field(default=False)
    group_by_product: bool = Field(default=False)
    reference_date: str | None = Field(default=None, max_length=32)

    @field_validator("reference_date")
    @classmethod
    def validate_ref_date(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        try:
            datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("reference_date must be ISO format YYYY-MM-DD") from exc
        return value

    @model_validator(mode="after")
    def validate_unique_review_ids(self) -> RankRequest:
        seen = set()
        for rev in self.reviews:
            key = (rev.product_id, rev.review_id)
            if key in seen:
                raise ValueError(
                    f"Duplicate review_id {rev.review_id!r} for product {rev.product_id!r}"
                )
            seen.add(key)
        return self


class DriverItem(BaseModel):
    feature: str
    contribution: float
    value: float


class ReviewExplanation(BaseModel):
    top_positive: list[DriverItem]
    top_negative: list[DriverItem]


class RankedReviewItem(BaseModel):
    rank: int
    review_id: str
    product_id: str
    title: str
    review_text: str
    rating: int | None
    verified_purchase: bool
    has_images: bool
    review_date: str | None
    raw_score: float
    ranking_score: float
    is_english: bool
    detected_lang: str
    is_gibberish: bool
    has_profanity: bool
    is_valid_for_ranking: bool
    exclusion_reason: str | None
    explanation: ReviewExplanation | None = None


class ProductRankingResult(BaseModel):
    product_id: str
    model_version: str
    model_name: str
    total_reviews: int
    valid_reviews: int
    filtered_reviews: int
    latency_ms: float
    ranked_reviews: list[RankedReviewItem]


class RankResponse(BaseModel):
    correlation_id: str
    mode: Literal["single_product", "grouped_by_product"]
    groups: list[ProductRankingResult]
    # Convenience flattened list for single-product callers
    ranked_reviews: list[RankedReviewItem] | None = None


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    correlation_id: str
    details: dict[str, Any] | None = None


class HealthLiveResponse(BaseModel):
    status: Literal["alive"]


class HealthReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    model_loaded: bool
    model_version: str | None
    model_name: str | None
    model_family: str | None
    feature_set: str | None
    requests_served: int
    total_reviews_scored: int
    last_latency_ms: float
