from fastapi import FastAPI
from contextlib import asynccontextmanager
import uvicorn
from langchain_huggingface import HuggingFaceEmbeddings

from .core.config import settings
from .packages import get_logger
from .api.v1 import api_router
from langfuse import get_client

from .packages.observability import init_langfuse
from .db.connect_db import open_pool
from .db.migrate import pending_migrations
from .db.users import delete_expired_sessions
from .chat.agent import chat_job_followup
from .core.digest import digest_job_followup, recover_digest_runs
from .core.jobs import JobRunner, JobStore
from .core.mailer import mailer_from_settings
from .core.pipeline import build
from .llm.tokenizer import TokenizerWrapper

logger = get_logger(__name__)


# lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up...")
    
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
    with app.state.db.connection() as conn:
        pending = [path.stem for path in pending_migrations(conn, read_only=True)]
    if pending:
        app.state.db.close()
        raise RuntimeError(f"Database migrations not applied: {', '.join(pending)}. Run `uv run migrate` first.")

    store = JobStore(app.state.db)
    interrupted, deleted = store.recover(), store.cleanup(settings.JOB_RETENTION_DAYS)
    logger.info(f"Jobs: {interrupted} interrupted by the last shutdown marked failed; {deleted} old jobs deleted.")
    if closed := recover_digest_runs(app.state.db):
        logger.info(f"Digest: {closed} runs interrupted by the last shutdown marked failed.")
    with app.state.db.connection() as conn:
        expired = delete_expired_sessions(conn.cursor())
    logger.info(f"Sessions: {expired} expired or revoked deleted.")
    job_logger = get_logger("build_jobs", log_level=settings.LOG_LEVEL)

    def run_build(request, judger_tasks):
        return build(settings=settings, query_list=request.query_list, time_range=request.time_range,
                     language=request.language, background_tasks=judger_tasks, tokenizer=app.state.tokenizer,
                     embedding_model=app.state.embedding_model, logger=job_logger, db=app.state.db)

    app.state.jobs = JobRunner(store, run_build, job_logger, workers=settings.JOB_WORKERS)
    app.state.jobs.on_finished.append(chat_job_followup(app.state.db, settings, app.state.embedding_model,
                                                        app.state.jobs, get_logger("chat", log_level=settings.LOG_LEVEL)))
    app.state.jobs.on_finished.append(digest_job_followup(app.state.db, settings, lambda: mailer_from_settings(settings),
                                                          get_logger("digest", log_level=settings.LOG_LEVEL)))

    yield

    logger.info("Shutting down...")
    app.state.jobs.shutdown()  # unfinished jobs are marked failed at the next startup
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
        host="127.0.0.1",  # loopback only: most endpoints need no login (.agent/context.md)
        port=8000,
        reload=True,
        workers=1,
        reload_includes=[".env"],
    )

if __name__ == "__main__":
    main()