
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DatasetSelectionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    dataset_id: Literal["hdfs_test"] = "hdfs_test"

    sample_size: int = Field(
        default=100,
        ge=1,
        le=500,
    )

    random_state: int = Field(
        default=42,
        ge=0,
        le=2**32 - 1,
    )


class DatasetSelectionResponse(BaseModel):

    status: Literal["selected"]

    dataset_id: str

    dataset_source: str

    total_records: int

    selected_records: int

    feature_count: int

    feature_names: list[str]

    selected_block_ids: list[str]