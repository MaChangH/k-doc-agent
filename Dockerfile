FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY data/raw ./data/raw
COPY eval ./eval
COPY migrations ./migrations

RUN uv sync --frozen --no-dev

# Build local SQLite FTS5 + fallback vector index at build time so the container boots ready-to-serve
RUN uv run python -m k_doc_agent.ingest.build_index --allow-fallback

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "k_doc_agent.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
