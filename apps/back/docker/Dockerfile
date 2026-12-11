# TellMe API. Build from apps/back: docker compose build (context .., see api-docker-compose.yml).
# Dependencies are installed at build time; the container only runs the server.

FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS build
WORKDIR /app
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=0

# Dependencies first (cached until uv.lock changes). torch comes from the CPU-only index on Linux (pyproject).
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

COPY pyproject.toml uv.lock ./
COPY app ./app
COPY data ./data
COPY sql ./sql
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev


FROM python:3.13-slim-bookworm
WORKDIR /app
RUN useradd --create-home --uid 10001 tellme \
    && mkdir -p /app/logs /models/huggingface \
    && chown tellme:tellme /app/logs /models/huggingface
COPY --from=build --chown=tellme:tellme /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/huggingface

USER tellme
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# No --reload in the container; one worker (the pool, jobs and the models live in the process).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
