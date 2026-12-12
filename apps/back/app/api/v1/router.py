from fastapi import APIRouter

from .events import router as events_router
from .jobs import router as jobs_router
from .keywords import router as keywords_router

api_router = APIRouter()
api_router.include_router(events_router, prefix="/v1", tags=["Events"])
api_router.include_router(jobs_router, prefix="/v1", tags=["Jobs"])
api_router.include_router(keywords_router, prefix="/v1", tags=["Keywords"])
