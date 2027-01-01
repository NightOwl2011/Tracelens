from typing import Literal
from llm.schemas import IncidentReport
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
class PipelineRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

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

    force_rebuild: bool = False


class ReconstructionSummary(BaseModel):

    blocks_reconstructed: int

    model_feature_count: int

    canonical_matrix_match: bool

    cache_hit: bool


class ReportGenerationSummary(BaseModel):

    status: Literal[
        "completed",
        "completed_with_failures",
        "skipped_no_incidents",
    ]

    incidents_requested: int

    reports_generated: int

    reports_failed: int


class PipelineReportResult(BaseModel):

    incident_id: str

    status: Literal["generated", "failed"]

    report: IncidentReport | None = None


class PipelineResponse(BaseModel):

    status: Literal["completed"]

    run_id: str

    dataset_id: str

    dataset_source: str

    created_at: str

    summary: AnalysisSummary

    reconstruction: ReconstructionSummary

    report_generation: ReportGenerationSummary

    reports: list[PipelineReportResult]