import logging

from fastapi import APIRouter, HTTPException

from api.schemas.analysis import (
    AnalysisRequest,
    AnalysisResponse,
)

from api.services.analysis import execute_analysis


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/analysis",
    tags=["Analysis"],
)


@router.post(
    "/run",
    response_model=AnalysisResponse,
)
def run_analysis(
    request: AnalysisRequest,
):

    try:

        result = execute_analysis(
            dataset_id=request.dataset_id,
            sample_size=request.sample_size,
            random_state=request.random_state,
        )

        return AnalysisResponse(
            status="completed",
            **result,
        )

    except FileNotFoundError:

        logger.exception(
            "Required TraceLens analysis artifact is missing."
        )

        raise HTTPException(
            status_code=503,
            detail="Required dataset or model artifacts are unavailable.",
        )

    except Exception:

        logger.exception(
            "TraceLens analysis execution failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Analysis could not be completed. Check API logs.",
        )