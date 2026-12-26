from pathlib import Path

import numpy as np
import pandas as pd

import sqlite3

from database.repository import register_dataset

from fastapi import APIRouter, HTTPException

from api.schemas.dataset import (
    DatasetSelectionRequest,
    DatasetSelectionResponse,
)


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

    for file in required_files:

        if not file.is_file():
            raise HTTPException(
                status_code=503,
                detail=f"Required dataset file unavailable: {file.name}",
            )

    try:

        # Load training feature names for schema verification.
        train_columns = pd.read_csv(
            X_TRAIN_FILE,
            nrows=0,
        ).columns.tolist()

        # Load held-out test features.
        X_test = pd.read_csv(X_TEST_FILE)

        # Load identifiers only.
        # Ground-truth labels are deliberately excluded.
        metadata = pd.read_csv(
            TEST_METADATA_FILE,
            usecols=["BlockId"],
            dtype={"BlockId": "string"},
        )

    except (OSError, pd.errors.ParserError) as exc:

        raise HTTPException(
            status_code=500,
            detail="Unable to load the prepared dataset.",
        ) from exc

    # Validate feature schema.
    if X_test.columns.tolist() != train_columns:

        raise HTTPException(
            status_code=500,
            detail="Training and test feature schemas differ.",
        )

    # Validate numerical features.
    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X_test.dtypes
    ):

        raise HTTPException(
            status_code=500,
            detail="Non-numerical features detected.",
        )

    if X_test.isna().any().any():

        raise HTTPException(
            status_code=500,
            detail="Missing values detected in test features.",
        )

    if not np.isfinite(
        X_test.to_numpy(dtype=float)
    ).all():

        raise HTTPException(
            status_code=500,
            detail="Non-finite values detected in test features.",
        )

    # Validate metadata alignment.
    if len(X_test) != len(metadata):

        raise HTTPException(
            status_code=500,
            detail="Test features and metadata are misaligned.",
        )

    if metadata["BlockId"].isna().any():

        raise HTTPException(
            status_code=500,
            detail="Missing BlockIds detected.",
        )

    if metadata["BlockId"].duplicated().any():

        raise HTTPException(
            status_code=500,
            detail="Duplicate BlockIds detected.",
        )

    # Select a reproducible sample.
    selected_indices = X_test.sample(
        n=request.sample_size,
        random_state=request.random_state,
    ).index

    selected_block_ids = (
        metadata.iloc[selected_indices]["BlockId"]
        .tolist()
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

        raise HTTPException(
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