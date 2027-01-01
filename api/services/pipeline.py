import json
import logging
import os

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from joblib import dump, load as joblib_load

from ingestion.log_feature_pipeline import (
    DEFAULT_LOG_PATH,
    DEFAULT_TEMPLATE_PATH,
    DEFAULT_MATRIX_PATH,
    DEFAULT_MODEL_CONFIG_PATH,
    build_features_from_raw_log,
    load_model_feature_columns,
)

from api.services.analysis import execute_analysis

from llm.runtime import (
    generate_reports_for_run_from_environment,
)


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Increment this whenever the cached feature representation changes.
CACHE_VERSION = 1

RAW_FEATURE_CACHE_PATH = (
    PROCESSED_DIR / "raw_log_features.joblib"
)

RAW_FEATURE_MANIFEST_PATH = (
    PROCESSED_DIR / "raw_log_features_manifest.json"
)

RAW_DATASET_ID = "hdfs_raw_full"


def _get_source_signatures() -> dict:
    """
    Capture the source files used to generate the cache.

    A changed source file invalidates the cached features.
    """

    sources = {
        "log": DEFAULT_LOG_PATH,
        "templates": DEFAULT_TEMPLATE_PATH,
        "matrix": DEFAULT_MATRIX_PATH,
        "model_config": DEFAULT_MODEL_CONFIG_PATH,
    }

    signatures = {}

    for name, path in sources.items():

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        stat = path.stat()

        signatures[name] = {
            "path": str(path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

    return signatures


def _validate_feature_frame(
    features: pd.DataFrame,
) -> None:
    """
    Validate cached or reconstructed features against
    the saved Isolation Forest input contract.
    """

    if not isinstance(features, pd.DataFrame):
        raise TypeError("Feature data must be a DataFrame.")

    expected_columns = (
        ["BlockId"]
        + load_model_feature_columns(DEFAULT_MODEL_CONFIG_PATH)
    )

    if features.columns.tolist() != expected_columns:
        raise ValueError(
            "Feature cache does not match the model schema."
        )

    if features.empty:
        raise ValueError("Feature data is empty.")

    if features["BlockId"].isna().any():
        raise ValueError("Missing BlockIds in feature data.")

    block_ids = features["BlockId"].astype("string")

    if block_ids.str.strip().eq("").any():
        raise ValueError("Empty BlockIds in feature data.")

    if block_ids.duplicated().any():
        raise ValueError("Duplicate BlockIds in feature data.")

    numeric_features = features[expected_columns[1:]]

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in numeric_features.dtypes
    ):
        raise ValueError("Non-numeric model features detected.")

    if numeric_features.isna().any().any():
        raise ValueError("Missing model feature values.")

    if not np.isfinite(
        numeric_features.to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite model feature values.")


def load_or_build_raw_features(
    force_rebuild: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any], bool]:
    """
    Load previously verified raw-log features or reconstruct them.

    Returns:
        features
        reconstruction audit
        cache_hit
    """

    signatures = _get_source_signatures()

    # ==========================================
    # 1. TRY LOADING THE EXISTING CACHE
    # ==========================================

    if (
        not force_rebuild
        and RAW_FEATURE_CACHE_PATH.is_file()
        and RAW_FEATURE_MANIFEST_PATH.is_file()
    ):

        try:

            manifest = json.loads(
                RAW_FEATURE_MANIFEST_PATH.read_text(
                    encoding="utf-8"
                )
            )

            cache_is_current = (
                manifest.get("cache_version") == CACHE_VERSION
                and manifest.get("source_signatures") == signatures
            )

            if cache_is_current:

                features = joblib_load(
                    RAW_FEATURE_CACHE_PATH
                )

                _validate_feature_frame(features)

                if (
                    len(features) == manifest["row_count"]
                    and features.columns.tolist() == manifest["columns"]
                ):

                    logger.info(
                        "Loaded %s verified raw-log feature records "
                        "from cache.",
                        len(features),
                    )

                    return (
                        features,
                        manifest["audit"],
                        True,
                    )

        except Exception:

            logger.warning(
                "Feature cache is invalid or unreadable. "
                "Rebuilding from raw HDFS logs.",
                exc_info=True,
            )

    # ==========================================
    # 2. REBUILD FEATURES FROM ORIGINAL LOGS
    # ==========================================

    logger.info(
        "Building features from the original HDFS log."
    )

    features, audit = build_features_from_raw_log(
        log_path=DEFAULT_LOG_PATH,
        templates_path=DEFAULT_TEMPLATE_PATH,
        matrix_path=DEFAULT_MATRIX_PATH,
        model_config_path=DEFAULT_MODEL_CONFIG_PATH,
    )

    _validate_feature_frame(features)

    if not audit.get("canonical_matrix_match"):
        raise ValueError(
            "Cannot cache features without canonical matrix validation."
        )

    # Ensure source files did not change during reconstruction.
    signatures_after_build = _get_source_signatures()

    if signatures_after_build != signatures:
        raise RuntimeError(
            "An input source changed during reconstruction. "
            "The feature cache was not saved."
        )

    # ==========================================
    # 3. SAVE THE VERIFIED CACHE ATOMICALLY
    # ==========================================

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_temp = RAW_FEATURE_CACHE_PATH.with_name(
        RAW_FEATURE_CACHE_PATH.name + ".tmp"
    )

    manifest_temp = RAW_FEATURE_MANIFEST_PATH.with_name(
        RAW_FEATURE_MANIFEST_PATH.name + ".tmp"
    )

    manifest = {
        "cache_version": CACHE_VERSION,
        "source_signatures": signatures,
        "row_count": len(features),
        "columns": features.columns.tolist(),
        "audit": audit,
    }

    try:

        dump(
            features,
            cache_temp,
            compress=3,
        )

        os.replace(
            cache_temp,
            RAW_FEATURE_CACHE_PATH,
        )

        manifest_temp.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

        os.replace(
            manifest_temp,
            RAW_FEATURE_MANIFEST_PATH,
        )

    finally:

        # Clean up unfinished temporary files.
        for temporary_file in (cache_temp, manifest_temp):

            if temporary_file.exists():
                temporary_file.unlink()

    logger.info(
        "Saved %s verified feature records to cache.",
        len(features),
    )

    return features, audit, False


def run_end_to_end_pipeline(
    sample_size: int = 100,
    random_state: int = 42,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """
    Coordinate the complete TraceLens workflow:

    1. Raw HDFS parsing.
    2. Event-template matching.
    3. Block-level feature reconstruction.
    4. Feature validation.
    5. Statistical anomaly detection.
    6. Isolation Forest prediction.
    7. SQLite persistence.
    8. Original-log evidence extraction.
    9. RAG retrieval.
    10. Structured LLM report generation and persistence.

    The route handler should call this service rather than
    implementing these steps itself.
    """

    # ==========================================
    # 1. RECONSTRUCT OR LOAD FEATURES
    # ==========================================

    features, audit, cache_hit = (
        load_or_build_raw_features(
            force_rebuild=force_rebuild,
        )
    )

    # ==========================================
    # 2. RUN ANOMALY DETECTION AND PERSISTENCE
    # ==========================================

    run_record = execute_analysis(
        dataset_id=RAW_DATASET_ID,
        sample_size=sample_size,
        random_state=random_state,
        feature_data=features,
        split_name="raw_log_inference",
    )

    run_id = run_record["run_id"]

    incidents_created = (
        run_record["summary"]["incidents_created"]
    )

    # ==========================================
    # 3. GENERATE RAG/LLM REPORTS
    # ==========================================

    reports = []

    if incidents_created > 0:

        reports = generate_reports_for_run_from_environment(
            run_id=run_id,
            log_path=DEFAULT_LOG_PATH,
        )

    generated_count = sum(
        report["status"] == "generated"
        for report in reports
    )

    failed_count = sum(
        report["status"] == "failed"
        for report in reports
    )

    if incidents_created == 0:
        report_status = "skipped_no_incidents"

    elif failed_count:
        report_status = "completed_with_failures"

    else:
        report_status = "completed"

    # ==========================================
    # 4. RETURN ONE COORDINATED RESULT
    # ==========================================

    return {
        **run_record,

        "reconstruction": {
            "blocks_reconstructed": len(features),
            "model_feature_count": (
                audit["model_feature_count"]
            ),
            "canonical_matrix_match": (
                audit["canonical_matrix_match"]
            ),
            "cache_hit": cache_hit,
        },

        "report_generation": {
            "status": report_status,
            "incidents_requested": incidents_created,
            "reports_generated": generated_count,
            "reports_failed": failed_count,
        },

        "reports": reports,
    }