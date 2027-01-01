from pathlib import Path
import logging
import numpy as np
import pandas as pd

import sqlite3

from database.repository import register_dataset

from fastapi import APIRouter, HTTPException

from api.schemas.dataset import (
    DatasetSelectionRequest,
    DatasetSelectionResponse,
)

logger = logging.getLogger(__name__)


def _dataset_error(status_code: int, detail: str) -> HTTPException:
    logger.error(
        "Dataset selection failed (HTTP %s): %s",
        status_code,
        detail,
    )
    return HTTPException(status_code=status_code, detail=detail)
router = APIRouter(
    prefix="/datasets",
    tags=["Datasets"],
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

X_TRAIN_FILE = PROCESSED_DIR / "X_train.csv"
X_TEST_FILE = PROCESSED_DIR / "X_test.csv"

TEST_METADATA_FILE = (
    PROCESSED_DIR / "test_metadata.csv"
)



@router.post(
    "/select",
    response_model=DatasetSelectionResponse,
)
def select_dataset(
    request: DatasetSelectionRequest,
):

    required_files = [
        X_TRAIN_FILE,
        X_TEST_FILE,
        TEST_METADATA_FILE,
    ]

    # Validate file availability and format.
    for file in required_files:

        if not file.is_file():
            raise _dataset_error(
                status_code=503,
                detail=f"Required dataset file unavailable: {file.name}",
            )

        if file.suffix.lower() != ".csv":
            raise _dataset_error(
                status_code=500,
                detail=f"Unsupported dataset file format: {file.name}",
            )

    # Load and validate dataset files.
    try:

        train_columns = pd.read_csv(
            X_TRAIN_FILE,
            nrows=0,
        ).columns.tolist()

        X_test = pd.read_csv(X_TEST_FILE)

        metadata_columns = pd.read_csv(
            TEST_METADATA_FILE,
            nrows=0,
        ).columns.tolist()

        if "BlockId" not in metadata_columns:
            raise _dataset_error(
                status_code=500,
                detail="Dataset metadata is missing the required BlockId field.",
            )

        metadata = pd.read_csv(
            TEST_METADATA_FILE,
            usecols=["BlockId"],
            dtype={"BlockId": "string"},
            keep_default_na=False,
            skip_blank_lines=False,
        )

    except pd.errors.EmptyDataError as exc:
        logger.exception(
            "Prepared dataset file is empty or has no valid header."
        )
        raise _dataset_error(
            status_code=500,
            detail="A prepared dataset file is empty or has no valid header.",
        ) from exc
    except (
        OSError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as exc:
        logger.exception(
            "Unable to read prepared dataset files."
        )

        raise _dataset_error(
            status_code=500,
            detail="Unable to read the prepared dataset files.",
        ) from exc

    # Validate feature schema.
    if not train_columns or len(train_columns) != len(set(train_columns)):
        raise _dataset_error(
            status_code=500,
            detail="Training dataset schema is empty or contains duplicate columns.",
        )

    if X_test.empty:
        raise _dataset_error(
            status_code=500,
            detail="Prepared test dataset contains no records.",
        )

    if metadata.empty:
        raise _dataset_error(
            status_code=500,
            detail="Dataset metadata contains no records.",
        )

    if X_test.columns.tolist() != train_columns:
        raise _dataset_error(
            status_code=500,
            detail="Training and test feature schemas differ.",
        )

    # Validate numerical features.
    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X_test.dtypes
    ):
        raise _dataset_error(
            status_code=500,
            detail="Non-numerical features detected.",
        )

    if X_test.isna().any().any():
        raise _dataset_error(
            status_code=500,
            detail="Missing values detected in test features.",
        )

    if not np.isfinite(
        X_test.to_numpy(dtype=float)
    ).all():
        raise _dataset_error(
            status_code=500,
            detail="Non-finite values detected in test features.",
        )

    # Validate metadata alignment.
    if len(X_test) != len(metadata):
        raise _dataset_error(
            status_code=500,
            detail="Test features and metadata are misaligned.",
        )

    block_ids = metadata["BlockId"]

    if block_ids.isna().any() or block_ids.str.strip().eq("").any():
        raise _dataset_error(
            status_code=500,
            detail="Missing or empty BlockIds detected.",
        )

    if block_ids.duplicated().any():
        raise _dataset_error(
            status_code=500,
            detail="Duplicate BlockIds detected.",
        )

    # Validate requested sample size against available records.
    if request.sample_size > len(X_test):
        raise _dataset_error(
            status_code=422,
            detail=(
                f"Requested sample size {request.sample_size} "
                f"exceeds available records {len(X_test)}."
            ),
        )

    # Select a reproducible sample.
    selected_indices = X_test.sample(
        n=request.sample_size,
        random_state=request.random_state,
    ).index

    selected_block_ids = (
        metadata.iloc[selected_indices]["BlockId"].tolist()
    )

    # Persist dataset metadata.
    try:

        register_dataset({
            "dataset_id": request.dataset_id,
            "dataset_source": "LogHub HDFS_v1",
            "split_name": "test",
            "total_records": len(X_test),
            "feature_names": train_columns,
        })

    except (RuntimeError, sqlite3.Error) as exc:
        logger.exception(
            "Unable to persist selected dataset metadata."
        )

        raise _dataset_error(
            status_code=500,
            detail="Unable to persist dataset metadata.",
        ) from exc

    return DatasetSelectionResponse(
        status="selected",
        dataset_id=request.dataset_id,
        dataset_source="LogHub HDFS_v1",
        total_records=len(X_test),
        selected_records=len(selected_indices),
        feature_count=len(X_test.columns),
        feature_names=X_test.columns.tolist(),
        selected_block_ids=selected_block_ids,
    )
