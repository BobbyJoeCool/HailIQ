FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first (cached layer), exactly as locked
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev

RUN useradd --system --uid 10001 --home /app hailiq && mkdir -p /app/config /app/data \
    && chown hailiq /app/config /app/data
USER hailiq

EXPOSE 8080
CMD ["uvicorn", "hailiq.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8080"]
