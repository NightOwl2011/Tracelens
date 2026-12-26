from api.routes.datasets import router as datasets_router
from api.routes.analysis import router as analysis_router
from api.routes.incidents import router as incidents_router
from fastapi import FastAPI
from contextlib import asynccontextmanager

from database.schema import initialize_database
from api.config import (
    API_TITLE,
    API_VERSION,
    API_DESCRIPTION,
)
@asynccontextmanager
async def lifespan(app: FastAPI):

    initialize_database()

    yield

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=API_DESCRIPTION,
    lifespan=lifespan,
)

app.include_router(datasets_router)
app.include_router(analysis_router)
app.include_router(incidents_router)

@app.get("/health", tags=["Health"])
async def health_check():
    """
    Check whether the TraceLens API is running.
    """

    return {
        "status": "healthy",
        "service": API_TITLE,
        "version": API_VERSION,
    }