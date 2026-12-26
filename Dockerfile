FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    PATH="/app/.venv/bin:${PATH}" \
    PORT=8080 \
    BOT_CONFIG_PATH=/app/config/settings.json \
    BOT_SQLITE_PATH=/app/data/paper_ledger.db

WORKDIR /app

RUN groupadd --system botgroup && useradd --system --gid botgroup --create-home botuser

# Install locked third-party dependencies first for optimal Docker layer caching
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-install-project

# Copy application code and install the project into /app/.venv
COPY config ./config
COPY futu_bot ./futu_bot
RUN uv sync --frozen --no-editable

RUN mkdir -p /app/data && chown -R botuser:botgroup /app

USER botuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8080\")}/healthz', timeout=3)"

ENTRYPOINT ["futu-bot", "run"]
