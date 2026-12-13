# The MLflow tracking server with its Postgres and S3 drivers baked in, so the container does
# not install anything at start. Keep MLFLOW_VERSION equal to the mlflow version in uv.lock.
# The base is pinned by digest for v3.18.0 (the tag is kept for readers); moving to another
# MLFLOW_VERSION means passing its digest as MLFLOW_BASE_DIGEST.
ARG MLFLOW_VERSION=3.18.0
ARG MLFLOW_BASE_DIGEST=sha256:257204c77980b0f3450a26eb6089e487603fcdd4509529eadaf88f90669f5c13
FROM ghcr.io/mlflow/mlflow:v${MLFLOW_VERSION}@${MLFLOW_BASE_DIGEST}

RUN pip install --no-cache-dir psycopg2-binary boto3

# Run as an unprivileged user. /mlartifacts is the artifact directory of the dev stack (the
# cloud rehearsal and AWS use S3); a fresh named volume mounted there takes this ownership.
RUN mkdir -p /mlartifacts && chown 10001:10001 /mlartifacts
ENV HOME=/tmp
USER 10001:10001
