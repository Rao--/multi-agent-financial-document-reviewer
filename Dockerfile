# Batch image: reviews one S3 inbox batch and exits.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir uv==0.11.24

WORKDIR /app
# Dependencies first, from the lock file only, so source edits reuse this layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

COPY financial_reviewer ./financial_reviewer

RUN useradd --uid 10001 --create-home app
USER app

ENTRYPOINT ["/app/.venv/bin/python", "-m", "financial_reviewer.run_review"]
