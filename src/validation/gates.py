"""Hard fail-fast data quality gates enforced before training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    actual: float | int
    threshold: str
    message: str


class DataQualityGateError(RuntimeError):
    """Raised when one or more mandatory data quality gates fail."""

    def __init__(self, checks: list[GateCheck]) -> None:
        self.checks = checks
        failed = [c for c in checks if not c.passed]
        summary = "; ".join(f"{c.name} ({c.message})" for c in failed)
        super().__init__(f"Data quality gate failed: {summary}")


def evaluate_quality_gates(
    report: dict[str, Any],
    gate_config: dict[str, Any],
    *,
    raise_on_failure: bool = True,
) -> list[GateCheck]:
    """Check profiled metrics against configured minimum/maximum thresholds."""
    checks: list[GateCheck] = []

    def _add(name: str, passed: bool, actual: float | int, threshold: str, msg: str) -> None:
        checks.append(
            GateCheck(name=name, passed=passed, actual=actual, threshold=threshold, message=msg)
        )

    rows = int(report.get("row_count", 0))
    min_rows = int(gate_config.get("min_rows", 1))
    _add("min_rows", rows >= min_rows, rows, f">= {min_rows}", f"got {rows} rows")

    prods = int(report.get("unique_products", 0))
    min_prods = int(gate_config.get("min_products", 1))
    _add(
        "min_products",
        prods >= min_prods,
        prods,
        f">= {min_prods}",
        f"got {prods} products",
    )

    null_ratio = float(report.get("null_text_ratio", 1.0))
    max_null = float(gate_config.get("max_null_text_ratio", 0.01))
    _add(
        "max_null_text_ratio",
        null_ratio <= max_null,
        null_ratio,
        f"<= {max_null}",
        f"got {null_ratio:.4f}",
    )

    dup_ratio = float(report.get("duplicate_review_id_ratio", 1.0))
    max_dup = float(gate_config.get("max_duplicate_id_ratio", 0.0))
    _add(
        "max_duplicate_id_ratio",
        dup_ratio <= max_dup,
        dup_ratio,
        f"<= {max_dup}",
        f"got {dup_ratio:.4f}",
    )

    inv_ratings = int(report.get("invalid_ratings", 0))
    _add("invalid_ratings", inv_ratings == 0, inv_ratings, "== 0", f"got {inv_ratings}")

    neg_votes = int(report.get("negative_helpful_votes", 0))
    _add(
        "negative_helpful_votes",
        neg_votes == 0,
        neg_votes,
        "== 0",
        f"got {neg_votes}",
    )

    nonzero = float(report.get("nonzero_helpful_ratio", 0.0))
    min_nonzero = float(gate_config.get("min_nonzero_helpful_ratio", 0.1))
    _add(
        "min_nonzero_helpful_ratio",
        nonzero >= min_nonzero,
        nonzero,
        f">= {min_nonzero}",
        f"got {nonzero:.4f}",
    )

    if "english_ratio" in report and "min_english_ratio" in gate_config:
        eng = float(report["english_ratio"])
        min_eng = float(gate_config["min_english_ratio"])
        _add(
            "min_english_ratio",
            eng >= min_eng,
            eng,
            f">= {min_eng}",
            f"got {eng:.4f}",
        )

    if "gibberish_ratio" in report and "max_gibberish_ratio" in gate_config:
        gib = float(report["gibberish_ratio"])
        max_gib = float(gate_config["max_gibberish_ratio"])
        _add(
            "max_gibberish_ratio",
            gib <= max_gib,
            gib,
            f"<= {max_gib}",
            f"got {gib:.4f}",
        )

    if raise_on_failure and any(not c.passed for c in checks):
        raise DataQualityGateError(checks)
    return checks
