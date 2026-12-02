"""Versioned model artifact contract, leakage guard, and Windows-safe LightGBM I/O."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
from pydantic import BaseModel, Field

FORBIDDEN_TRAINING_PREFIXES = ("prov_", "btk_", "tuik_")
FORBIDDEN_ALWAYS_COLUMNS = frozenset({"province", "underserved", "status"})
FORBIDDEN_TARGET_COLUMNS: dict[str, frozenset[str]] = {
    "fixed": frozenset({
        "fixed_download_kbps", "fixed_upload_kbps", "fixed_latency_ms", "fixed_tests",
        "fixed_download_kbps_8q", "fixed_upload_kbps_8q", "fixed_upload_ratio_8q",
        "fixed_latency_ms_8q", "fixed_tests_8q", "fixed_n_periods_8q",
    }),
    "mobile": frozenset({
        "mobile_download_kbps", "mobile_upload_kbps", "mobile_upload_ratio",
        "mobile_latency_ms", "mobile_tests",
    }),
}
FORBIDDEN_TRAINING_COLUMNS = (
    FORBIDDEN_ALWAYS_COLUMNS
    | FORBIDDEN_TARGET_COLUMNS["fixed"]
    | FORBIDDEN_TARGET_COLUMNS["mobile"]
)


class ArtifactManifest(BaseModel):
    """Schema describing a trained GapMap model bundle."""

    schema_version: str = "1.0"
    created_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    target: str = "fixed"
    h3_analysis_res: int = 7
    h3_siting_res: int = 6
    threshold_kbps: float = 10_000.0
    min_tests: int = 5
    reweight_mode: str = "population"
    features: list[str]
    model_files: dict[str, str] = Field(default_factory=dict)
    decision_threshold: float = 0.5
    config_sha256: str = ""
    metrics_summary: dict[str, Any] = Field(default_factory=dict)
    calibrator_file: str = ""
    calibrator_clf25_file: str = ""
    fast_broadband_kbps: float = 25_000.0
    conformal_q_log: float = 0.0
    conformal_target_coverage: float = 0.80
    kriging_params: dict[str, float] = Field(default_factory=dict)
    calibration_summary: dict[str, Any] = Field(default_factory=dict)
    ensemble_summary: dict[str, Any] = Field(default_factory=dict)
    unified_conditions: list[str] = Field(default_factory=list)


def validate_feature_list(features: list[str], target: str = "fixed") -> list[str]:
    """Ensure model features exclude target columns and BTK/TÜİK validation-only statistics.

    Cross-network Ookla mobile speeds (`mobile_download_kbps`, `mobile_latency_ms`) are
    allowed as cellular co-measurement features when `target == "fixed"` (and vice versa),
    while the target network's own metrics and all BTK/TÜİK provincial stats stay forbidden.
    """
    if not features:
        raise ValueError("Feature list must not be empty")
    if len(set(features)) != len(features):
        raise ValueError("Feature list contains duplicate columns")
    forbidden = FORBIDDEN_ALWAYS_COLUMNS | FORBIDDEN_TARGET_COLUMNS.get(
        target, FORBIDDEN_TARGET_COLUMNS["fixed"] | FORBIDDEN_TARGET_COLUMNS["mobile"]
    )
    bad: list[str] = []
    for col in features:
        low = col.lower()
        if low in forbidden or any(low.startswith(p) for p in FORBIDDEN_TRAINING_PREFIXES):
            bad.append(col)
    if bad:
        raise ValueError(
            f"Data leakage / validation-only columns forbidden in model features: {bad}. "
            "Keep BTK/TÜİK province statistics and target-network outcomes strictly out of features."
        )
    return list(features)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_booster(model: Any, path: str | Path) -> Path:
    """Save a LightGBM estimator or Booster via UTF-8 text (safe on non-ASCII Windows paths)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    booster = model.booster_ if hasattr(model, "booster_") else model
    dst.write_text(booster.model_to_string(), encoding="utf-8")
    return dst


def load_booster(path: str | Path) -> lgb.Booster:
    """Load a LightGBM Booster from UTF-8 text (safe on non-ASCII Windows paths)."""
    text = Path(path).read_text(encoding="utf-8")
    return lgb.Booster(model_str=text)


def load_model_artifact(path: str | Path, *, aux_models: dict[str, Any] | None = None) -> Any:
    """Load either a v1.0 LightGBM `.txt` booster or a v2.0 `.json` stacked ensemble wrapper."""
    src = Path(path)
    if src.suffix.lower() == ".json":
        header = json.loads(src.read_text(encoding="utf-8"))
        mtype = str(header.get("type", ""))
        if mtype == "ensemble_regressor_v2":
            from .ensemble import EnsembleRegressorWrapper

            return EnsembleRegressorWrapper.load(src)
        if mtype == "ensemble_classifier_v2":
            from .ensemble import EnsembleClassifierWrapper

            return EnsembleClassifierWrapper.load(src, aux_models=aux_models)
    return load_booster(src)


def save_manifest(manifest: ArtifactManifest, path: str | Path) -> Path:
    validate_feature_list(manifest.features, target=manifest.target)
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(manifest.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    return dst


def load_manifest(path: str | Path) -> ArtifactManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest = ArtifactManifest.model_validate(data)
    validate_feature_list(manifest.features, target=manifest.target)
    return manifest
