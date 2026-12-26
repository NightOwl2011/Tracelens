from fastapi import APIRouter, HTTPException, Query

from api.schemas.incident import (
    IncidentListResponse,
    IncidentResponse,
)

from database.repository import (
    get_incident as get_incident_record,
    list_incidents as fetch_incidents,
    run_exists,
)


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

    # Check whether the requested run exists.
    if run_id is not None and not run_exists(run_id):

        raise HTTPException(
            status_code=404,
            detail="Analysis run not found.",
        )

    # Retrieve incidents from SQLite.
    matching_incidents = fetch_incidents(
        run_id=run_id
    )

    return IncidentListResponse(
        total=len(matching_incidents),
        incidents=matching_incidents,
    )


@router.get(
    "/{incident_id}",
    response_model=IncidentResponse,
)
def get_incident(incident_id: str):

    incident = get_incident_record(incident_id)

    if incident is None:

        raise HTTPException(
            status_code=404,
            detail="Incident not found.",
        )

    return IncidentResponse(**incident)