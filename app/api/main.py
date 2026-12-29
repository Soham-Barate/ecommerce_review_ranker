"""Hardened FastAPI serving application for ecommerce review ranking."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from src.inference.service import (
    InferenceService,
    MixedProductError,
    ModelNotLoadedError,
)
from src.logging_utils import configure_logging, correlation_id_ctx
from src.settings import AppSettings, get_settings
from starlette.responses import Response

from app.api.schemas import (
    ErrorResponse,
    HealthLiveResponse,
    HealthReadyResponse,
    ProductRankingResult,
    RankRequest,
    RankResponse,
)

logger = logging.getLogger(__name__)


def create_app(
    settings: AppSettings | None = None,
    inference_service: InferenceService | None = None,
) -> FastAPI:
    """Application factory supporting dependency injection for isolated testing."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, json_format=cfg.log_json)

    service = inference_service or InferenceService(
        artifacts_dir=cfg.artifacts_dir,
        verify_checksums=cfg.api_verify_checksums,
        max_text_chars=cfg.api_max_text_length,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.inference_service = service
        app.state.settings = cfg
        if not service.is_loaded:
            try:
                service.load()
            except Exception as exc:
                logger.exception(
                    "Startup model load failed: %s",
                    type(exc).__name__,
                    extra={"event": "startup_model_load_failed", "error_type": type(exc).__name__},
                )
                if cfg.api_fail_fast_on_startup:
                    raise
        yield
        logger.info("Shutting down Ecommerce Review Ranker API", extra={"event": "shutdown"})

    app = FastAPI(
        title="Ecommerce Review Ranker API",
        description=(
            "Leakage-safe, product-isolated cold-start Learning-to-Rank API "
            "with strict validation, checksum-verified artifacts, and TreeSHAP explanations."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    # Store directly on state too so TestClient works even without manual lifespan start
    app.state.inference_service = service
    app.state.settings = cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.api_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Correlation-ID"],
    )

    @app.middleware("http")
    async def request_context_and_limits(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        raw_cid = request.headers.get("X-Correlation-ID", "")
        cid = raw_cid[:64] if raw_cid and raw_cid.isascii() else str(uuid.uuid4())
        token = correlation_id_ctx.set(cid)
        t0 = time.perf_counter()

        # Enforce request body byte limit cleanly before parsing (including chunked requests)
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > cfg.api_max_request_bytes:
                    correlation_id_ctx.reset(token)
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content=ErrorResponse(
                            error_code="payload_too_large",
                            message=f"Request exceeds maximum size of {cfg.api_max_request_bytes} bytes.",
                            correlation_id=cid,
                        ).model_dump(),
                        headers={"X-Correlation-ID": cid},
                    )
            except ValueError:
                correlation_id_ctx.reset(token)
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content=ErrorResponse(
                        error_code="invalid_content_length",
                        message="Invalid Content-Length header.",
                        correlation_id=cid,
                    ).model_dump(),
                    headers={"X-Correlation-ID": cid},
                )
        elif request.method in {"POST", "PUT", "PATCH"}:
            body_chunks: list[bytes] = []
            total_bytes = 0
            async for chunk in request.stream():
                total_bytes += len(chunk)
                if total_bytes > cfg.api_max_request_bytes:
                    correlation_id_ctx.reset(token)
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content=ErrorResponse(
                            error_code="payload_too_large",
                            message=f"Request exceeds maximum size of {cfg.api_max_request_bytes} bytes.",
                            correlation_id=cid,
                        ).model_dump(),
                        headers={"X-Correlation-ID": cid},
                    )
                body_chunks.append(chunk)
            request._body = b"".join(body_chunks)

        try:
            response = await call_next(request)
        finally:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            correlation_id_ctx.reset(token)

        response.headers["X-Correlation-ID"] = cid
        response.headers["X-Process-Time-Ms"] = str(duration_ms)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        logger.info(
            "%s %s -> %d (%.2fms)",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            extra={
                "event": "http_request",
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        cid = correlation_id_ctx.get()
        safe_errors = [
            {"loc": list(err.get("loc", ())), "msg": str(err.get("msg", "")), "type": str(err.get("type", ""))}
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=ErrorResponse(
                error_code="validation_error",
                message="Invalid request payload.",
                correlation_id=cid,
                details={"errors": safe_errors[:20]},
            ).model_dump(),
            headers={"X-Correlation-ID": cid},
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        cid = correlation_id_ctx.get()
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error_code=f"http_{exc.status_code}",
                message=str(exc.detail),
                correlation_id=cid,
            ).model_dump(),
            headers={"X-Correlation-ID": cid},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        cid = correlation_id_ctx.get()
        logger.exception(
            "Unhandled API error: %s",
            type(exc).__name__,
            extra={"event": "unhandled_error", "error_type": type(exc).__name__},
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error_code="internal_error",
                message="An unexpected internal error occurred. Reference the correlation_id for support.",
                correlation_id=cid,
            ).model_dump(),
            headers={"X-Correlation-ID": cid},
        )

    @app.get("/health/live", response_model=HealthLiveResponse, tags=["Health"])
    def health_live() -> HealthLiveResponse:
        """Liveness probe — confirms the process responds to HTTP requests."""
        return HealthLiveResponse(status="alive")

    @app.get(
        "/health/ready",
        response_model=HealthReadyResponse,
        responses={503: {"model": HealthReadyResponse}},
        tags=["Health"],
    )
    def health_ready(request: Request) -> JSONResponse | HealthReadyResponse:
        """Readiness probe — returns HTTP 503 if verified model bundle is not loaded."""
        svc: InferenceService = request.app.state.inference_service
        snap = svc.health_snapshot()
        is_ready = bool(snap["model_loaded"])
        body = HealthReadyResponse(
            status="ready" if is_ready else "not_ready",
            model_loaded=is_ready,
            model_version=snap["model_version"],
            model_name=snap["model_name"],
            model_family=snap["model_family"],
            feature_set=snap["feature_set"],
            requests_served=int(snap["requests_served"]),
            total_reviews_scored=int(snap["total_reviews_scored"]),
            last_latency_ms=float(snap["last_latency_ms"]),
        )
        if not is_ready:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=body.model_dump(),
            )
        return body

    @app.get("/health", response_model=HealthReadyResponse, tags=["Health"])
    def health_alias(request: Request) -> JSONResponse | HealthReadyResponse:
        """Backward-compatible alias delegating strictly to readiness probe."""
        return health_ready(request)

    @app.post(
        "/v1/rank",
        response_model=RankResponse,
        responses={
            400: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["Ranking"],
    )
    def rank_reviews_v1(payload: RankRequest, request: Request) -> RankResponse:
        """Rank reviews strictly within product boundaries using the active LTR model."""
        svc: InferenceService = request.app.state.inference_service
        runtime_cfg: AppSettings = request.app.state.settings
        cid = correlation_id_ctx.get()

        if len(payload.reviews) > runtime_cfg.api_max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Batch size {len(payload.reviews)} exceeds configured limit "
                    f"{runtime_cfg.api_max_batch_size}."
                ),
            )

        raw_reviews = [item.model_dump() for item in payload.reviews]
        try:
            if payload.group_by_product:
                groups_raw = svc.rank_grouped_by_product(
                    raw_reviews,
                    include_explanations=payload.include_explanations,
                    reference_date=payload.reference_date,
                )
                groups = [ProductRankingResult.model_validate(g) for g in groups_raw]
                return RankResponse(
                    correlation_id=cid,
                    mode="grouped_by_product",
                    groups=groups,
                    ranked_reviews=None,
                )
            single_raw = svc.rank_product_reviews(
                raw_reviews,
                include_explanations=payload.include_explanations,
                reference_date=payload.reference_date,
            )
            single = ProductRankingResult.model_validate(single_raw)
            return RankResponse(
                correlation_id=cid,
                mode="single_product",
                groups=[single],
                ranked_reviews=single.ranked_reviews,
            )
        except ModelNotLoadedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service is not ready: model bundle unavailable.",
            ) from exc
        except MixedProductError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    return app


app = create_app()
