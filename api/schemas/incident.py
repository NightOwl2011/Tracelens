from typing import Literal
from llm.schemas import IncidentReport
from pydantic import BaseModel, ConfigDict, Field


class IncidentResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    run_id: str
    block_id: str
    
    statistical_prediction: Literal["Normal", "Anomaly"]

    statistical_rule_count: int = Field(ge=0)

    isolation_forest_prediction: Literal["Normal", "Anomaly"]

    anomaly_score: float
    decision_function: float

    features: dict[str, int | float]

    created_at: str
    report_status: Literal[
            "pending",
            "generated",
            "failed",
        ]
    
    report: IncidentReport | None = None

class IncidentListResponse(BaseModel):

    total: int

    incidents: list[IncidentResponse]