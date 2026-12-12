from fastapi import APIRouter

from .auth import router as auth_router
from .chat import router as chat_router
from .digests import router as digests_router
from .entities import router as entities_router
from .events import router as events_router
from .jobs import router as jobs_router
from .keywords import router as keywords_router
from .users import router as users_router

api_router = APIRouter()
api_router.include_router(events_router, prefix="/v1", tags=["Events"])
api_router.include_router(jobs_router, prefix="/v1", tags=["Jobs"])
api_router.include_router(keywords_router, prefix="/v1", tags=["Keywords"])
api_router.include_router(entities_router, prefix="/v1", tags=["Locations and companies"])
api_router.include_router(auth_router, prefix="/v1", tags=["Auth"])
api_router.include_router(users_router, prefix="/v1", tags=["Users"])
api_router.include_router(chat_router, prefix="/v1", tags=["Chat"])
api_router.include_router(digests_router, prefix="/v1", tags=["Digest"])
