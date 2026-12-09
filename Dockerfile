# syntax=docker/dockerfile:1
# Multi-stage: build a locked venv with uv, ship it on a slim runtime as non-root.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra all --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --extra all

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build --chown=app /app/.venv /app/.venv
COPY --chown=app config ./config
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 GENAI_CONFIG_DIR=/app/config
USER app
ENTRYPOINT ["genai"]
CMD ["models"]
