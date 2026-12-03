# One image for the pipeline, the API and the dashboard.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.7.10 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    SMA_NSE_DATA_DIR=/app/data
# dependencies first (cached layer)
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project --no-dev
COPY src ./src
COPY api ./api
COPY app ./app
COPY scripts ./scripts
RUN uv sync --frozen --no-dev
EXPOSE 8000 8501
# default: serve the API (pipeline outputs are read from the /app/data volume)
CMD ["uv", "run", "--no-sync", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
