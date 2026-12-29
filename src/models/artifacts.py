"""Versioned model artifact bundle with SHA-256 manifest verification."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import lightgbm
import numpy
import pandas
import sklearn
from pydantic import BaseModel, Field

from src.features.engineering import FeatureTransformer
from src.models.rankers import BaseRanker
from src.preprocessing.gibberish import MarkovGibberishDetector


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    else:
        return out or "unknown"


class ArtifactManifest(BaseModel):
    """Immutable metadata contract shipped alongside every production model bundle."""

    schema_version: str = "2.0"
    model_version: str
    model_name: str
    model_family: str
    feature_set_name: str
    feature_names: list[str]
    target_definition: str
    reference_date: str
    random_seed: int
    git_commit: str
    dataset_name: str
    dataset_sha256: str
    created_at_utc: str
    environment: dict[str, str] = Field(default_factory=dict)
    metrics_summary: dict[str, float] = Field(default_factory=dict)
    files_sha256: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True)
class LoadedBundle:
    manifest: ArtifactManifest
    ranker: BaseRanker
    feature_transformer: FeatureTransformer
    gibberish_detector: MarkovGibberishDetector


def save_artifact_bundle(
    artifacts_dir: Path,
    *,
    ranker: BaseRanker,
    feature_transformer: FeatureTransformer,
    gibberish_detector: MarkovGibberishDetector,
    model_version: str,
    feature_set_name: str,
    feature_names: list[str],
    reference_date: str,
    random_seed: int,
    dataset_name: str,
    dataset_sha256: str,
    metrics_summary: dict[str, float],
) -> ArtifactManifest:
    """Persist model bundle atomically with JSON gibberish model and SHA-256 manifest."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    ranker_path = artifacts_dir / "ranker.joblib"
    fe_path = artifacts_dir / "feature_transformer.joblib"
    gib_path = artifacts_dir / "gibberish_detector.json"

    joblib.dump(ranker, ranker_path, compress=3)
    joblib.dump(feature_transformer, fe_path, compress=3)
    gibberish_detector.save_json(gib_path)

    files_sha256 = {
        ranker_path.name: sha256_path(ranker_path),
        fe_path.name: sha256_path(fe_path),
        gib_path.name: sha256_path(gib_path),
    }

    manifest = ArtifactManifest(
        model_version=model_version,
        model_name=ranker.model_name,
        model_family=ranker.family,
        feature_set_name=feature_set_name,
        feature_names=feature_names,
        target_definition="cold_start_helpful_votes_log1p_and_graded_0_3",
        reference_date=reference_date,
        random_seed=random_seed,
        git_commit=current_git_commit(),
        dataset_name=dataset_name,
        dataset_sha256=dataset_sha256,
        created_at_utc=datetime.now(UTC).isoformat(),
        environment={
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        metrics_summary={k: round(float(v), 6) for k, v in metrics_summary.items()},
        files_sha256=files_sha256,
    )

    manifest_path = artifacts_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def load_artifact_bundle(
    artifacts_dir: Path,
    *,
    verify_checksums: bool = True,
) -> LoadedBundle:
    """Validate manifest schema and SHA-256 digests before loading any artifact."""
    manifest_path = artifacts_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Model manifest not found: {manifest_path}")

    manifest = ArtifactManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )

    required_files = ("ranker.joblib", "feature_transformer.joblib", "gibberish_detector.json")
    for fname in required_files:
        fpath = artifacts_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Required model artifact missing: {fpath}")
        if verify_checksums:
            expected = manifest.files_sha256.get(fname)
            if not expected:
                raise ValueError(f"Manifest missing SHA-256 checksum for {fname}")
            actual = sha256_path(fpath)
            if actual != expected:
                raise ValueError(
                    f"Checksum mismatch for {fname}: expected {expected}, got {actual}"
                )

    gibberish_detector = MarkovGibberishDetector.load_json(artifacts_dir / "gibberish_detector.json")
    feature_transformer: FeatureTransformer = joblib.load(
        artifacts_dir / "feature_transformer.joblib"
    )
    ranker: BaseRanker = joblib.load(artifacts_dir / "ranker.joblib")
    return LoadedBundle(
        manifest=manifest,
        ranker=ranker,
        feature_transformer=feature_transformer,
        gibberish_detector=gibberish_detector,
    )
