# One image for every peyto service; the command differs (api, console, workers, monitor, scheduler).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app

# The extras of the image. The platform image has no Prefect; the optional `prefect` compose
# profile builds the same Dockerfile with `--extra prefect` added (compose.yaml).
ARG PEYTO_EXTRAS="--extra api --extra console --extra worker --extra monitor --extra scheduler --extra mlflow --extra feast --extra lineage"

# Dependencies first so source edits do not invalidate this layer.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project \
    $PEYTO_EXTRAS

COPY src ./src
COPY db ./db
RUN uv sync --frozen --no-dev \
    $PEYTO_EXTRAS \
    && useradd --system --create-home --uid 10001 peyto \
    && mkdir -p /var/lib/peyto/work /var/lib/peyto/scheduler \
    && chown peyto /var/lib/peyto/work /var/lib/peyto/scheduler

ENV PATH=/app/.venv/bin:$PATH
USER peyto
CMD ["peyto-api", "--host", "0.0.0.0"]
