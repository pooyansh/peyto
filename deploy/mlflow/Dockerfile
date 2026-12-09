# The MLflow tracking server with its Postgres and S3 drivers baked in, so the container does
# not install anything at start. Keep MLFLOW_VERSION equal to the mlflow version in uv.lock.
ARG MLFLOW_VERSION=3.18.0
FROM ghcr.io/mlflow/mlflow:v${MLFLOW_VERSION}

RUN pip install --no-cache-dir psycopg2-binary boto3
