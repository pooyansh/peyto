# One image for every peyto service; the command differs (api, console, workers, monitor, scheduler).
# Base images are pinned by digest (the tag is for readers). To bump: `docker buildx imagetools
# inspect <tag>` and paste the top-level Digest.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app

# The extras of the image. The platform image has no Prefect; the optional `prefect` compose
# profile builds the same Dockerfile with `--extra prefect` added (compose.yaml).
ARG PEYTO_EXTRAS="--extra api --extra console --extra worker --extra monitor --extra scheduler --extra mlflow --extra feast --extra lineage\
    --extra executor-launcher --extra launcher"

# Dependencies first so source edits do not invalidate this layer.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project \
    $PEYTO_EXTRAS

COPY src ./src
COPY db ./db
# Alert rules for peyto-monitor on ECS, where there is no bind mount. Compose still mounts
# deploy/monitoring.yaml over this path, so local edits win. It holds no secret: ${VAR} expands.
COPY deploy/monitoring.yaml /etc/peyto/monitoring.yaml
RUN uv sync --frozen --no-dev \
    $PEYTO_EXTRAS \
    && useradd --system --create-home --uid 10001 peyto \
    && mkdir -p /var/lib/peyto/work /var/lib/peyto/scheduler /var/lib/peyto/runs \
    && chown peyto /var/lib/peyto/work /var/lib/peyto/scheduler /var/lib/peyto/runs

ENV PATH=/app/.venv/bin:$PATH
USER peyto
CMD ["peyto-api", "--host", "0.0.0.0"]
