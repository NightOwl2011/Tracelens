from fastapi import APIRouter, HTTPException, Query

from api.schemas.incident import (
    IncidentListResponse,
    IncidentResponse,
)

from api.services.run_store import INCIDENTS, RUNS


router = APIRouter(
    prefix="/incidents",
    tags=["Incidents"],
)


@router.get(
    "",
    response_model=IncidentListResponse,
)
def list_incidents(
    run_id: str | None = Query(default=None),
):

    # Optionally filter by analysis run.
    if run_id is not None:

        if run_id not in RUNS:
            raise HTTPException(
                status_code=404,
                detail="Analysis run not found.",
            )

    matching_incidents = [
        incident
        for incident in INCIDENTS.values()
        if run_id is None or incident["run_id"] == run_id
    ]

    return IncidentListResponse(
        total=len(matching_incidents),
        incidents=matching_incidents,
    )


@router.get(
    "/{incident_id}",
    response_model=IncidentResponse,
)
def get_incident(incident_id: str):

    incident = INCIDENTS.get(incident_id)

    if incident is None:

        raise HTTPException(
            status_code=404,
            detail="Incident not found.",
        )

    return IncidentResponse(**incident)