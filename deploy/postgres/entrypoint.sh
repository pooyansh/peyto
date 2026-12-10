#!/bin/sh
# TLS entrypoint for the cloud overlay's Postgres containers (compose.cloud.yaml).
#
# Compose (non-swarm) ignores uid/gid/mode on secrets, so /run/secrets/<svc>.key is root-owned
# with the host file's mode and Postgres (uid 999) refuses it. Copy the key and certificates to
# a private directory outside PGDATA, hand them to the postgres user, then start the official
# entrypoint with TLS on and the strict pg_hba.conf (hostssl + scram only, no plain `host`).
#
# PEYTO_PG_TLS_NAME is the secret file prefix (postgres, feast-db or marquez-db).
set -eu

name="${PEYTO_PG_TLS_NAME:?PEYTO_PG_TLS_NAME is not set}"
tls_dir=/var/lib/postgresql-tls
hba=/etc/peyto/pg_hba.conf

install -d -m 0700 -o postgres -g postgres "$tls_dir"
for file in "$name.key" "$name.crt" ca.crt; do
    install -m 0600 -o postgres -g postgres "/run/secrets/$file" "$tls_dir/$file"
done

# The flags reach the init-time temporary server too; its local socket login is `peer`.
exec docker-entrypoint.sh postgres \
    -c ssl=on \
    -c "ssl_cert_file=$tls_dir/$name.crt" \
    -c "ssl_key_file=$tls_dir/$name.key" \
    -c "ssl_ca_file=$tls_dir/ca.crt" \
    -c "hba_file=$hba"
