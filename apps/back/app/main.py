from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import uvicorn
from langchain_huggingface import HuggingFaceEmbeddings

from .core.config import settings
from .packages import get_logger
from .api.v1 import api_router
from langfuse import get_client

from .packages.observability import init_langfuse
from .db.connect_db import open_pool
from .llm.tokenizer import TokenizerWrapper

logger = get_logger(__name__)


# lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up...")
    
    if settings.chat_agent_api_key is None:
        logger.error("CHAT_AGENT_API_KEY is not set. Please set it in the environment variables.")
        raise HTTPException(status_code=500, detail="CHAT_AGENT_API_KEY is not set.")
    
    missing = settings.missing_required_keys()
    if missing:
        raise RuntimeError(f"Missing required settings in apps/back/.env: {', '.join(missing)}")

    logger.info("All required API keys are set. Initializing Langfuse...")

    init_langfuse()  # registers the global client that get_client() returns
    
    logger.info("Langfuse client initialized. Loading HuggingFace embedding model...")
    
    app.state.embedding_model = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": settings.EMBEDDING_BATCH_SIZE,
        }
    )
    
    logger.info("HuggingFace embedding model loaded successfully. Loading tokenizer ...")
    
    app.state.tokenizer = TokenizerWrapper(
        model_name=settings.EVENT_SUMMARY_AGENT_MODEL,
        model_source=settings.EVENT_SUMMARY_AGENT_SOURCE,
        logger=logger
    )

    app.state.db = open_pool(settings)
    logger.info("Database pool opened.")

    yield

    logger.info("Shutting down...")
    app.state.db.close()  # waits for checked-out connections to be returned
    get_client().flush()  # send buffered traces and scores before the process exits


def create_app() -> FastAPI:
    app = FastAPI(
        title= settings.PROJECT_NAME,
        description= settings.DESCRIPTION,
        version= settings.VERSION,
        lifespan=lifespan
    )
    
    # Include routers
    app.include_router(api_router, tags=["API"])
    
    @app.get("/health", tags=["health"])
    async def health():
        return {"status": "ok"}
    
    return app

app = create_app()

def main():
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        workers=1,
        reload_includes=[".env"],
    )

if __name__ == "__main__":
    main()