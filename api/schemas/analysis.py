from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AnalysisRequest(BaseModel):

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


class DetectorSummary(BaseModel):

    predicted_normal: int

    predicted_anomaly: int


class AnalysisSummary(BaseModel):

    records_processed: int

    statistical_baseline: DetectorSummary

    isolation_forest: DetectorSummary

    incidents_created: int


class AnalysisResponse(BaseModel):

    status: Literal["completed"]

    run_id: str

    dataset_id: str

    dataset_source: str

    created_at: str

    summary: AnalysisSummary