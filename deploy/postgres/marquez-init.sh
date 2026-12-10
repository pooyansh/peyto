#!/bin/sh
# Runs once on a fresh marquez-db volume (cloud overlay): the login Marquez uses instead of the
# superuser. It owns the `marquez` database so Marquez's own migrations can create their tables.
set -eu

password="$(cat /run/secrets/role_password_marquez_role)"
psql -v ON_ERROR_STOP=1 -v "pw=$password" --username postgres --no-password --dbname postgres <<'SQL'
CREATE ROLE marquez_role LOGIN PASSWORD :'pw';
ALTER DATABASE marquez OWNER TO marquez_role;
SQL
