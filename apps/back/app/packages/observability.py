from langfuse import Langfuse, get_client

from langfuse.langchain import CallbackHandler

from app.core.config import Settings
from app.core.config import settings as default_settings

def init_langfuse(settings: Settings | None = None) -> Langfuse:
    """Create the process-wide Langfuse client. Call once at startup; elsewhere use langfuse.get_client()."""
    settings = settings or default_settings
    if not settings.LANGFUSE_SECRET_KEY or not settings.LANGFUSE_PUBLIC_KEY:
        raise ValueError("Langfuse secret key and public key must be set in the environment variables.")
    return  Langfuse(
        secret_key=settings.LANGFUSE_SECRET_KEY.get_secret_value(),
        public_key=settings.LANGFUSE_PUBLIC_KEY.get_secret_value(),
        base_url=settings.LANGFUSE_BASE_URL,
        tracing_enabled=settings.LANGFUSE_TRACING_ENABLED,
    )
    
def get_langfuse_callback_for_current_span():
    client = get_client()
    if client:
        return CallbackHandler(
            trace_context={
                "trace_id": client.get_current_trace_id(),
                "parent_span_id": client.get_current_observation_id(),
            }
        )
    return CallbackHandler()