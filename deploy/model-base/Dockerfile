# The base of every model image: python, uv, and the peyto wheel without extras. Model images
# are built FROM this image by digest (peyto-model image build), which adds one plugin and its
# pinned dependencies. Build it with `peyto-model base build`, which puts the wheel in dist/ of
# the build context.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

COPY --from=ghcr.io/astral-sh/uv:0.9@sha256:538e0b39736e7feae937a65983e49d2ab75e1559d35041f9878b7b7e51de91e4 \
    /uv /uvx /usr/local/bin/

# The OpenMP runtime: LightGBM (and other compiled model libraries) link against it, and the
# slim image has none. Model images build on this one and cannot install system packages.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

COPY dist/peyto-*.whl /wheels/
RUN uv pip install --system --no-cache /wheels/peyto-*.whl \
    && rm -rf /wheels \
    && useradd --system --uid 10001 runner \
    && mkdir -p /etc/peyto \
    && chown runner /etc/peyto

USER 10001:10001
ENTRYPOINT ["peyto-model-runner"]
