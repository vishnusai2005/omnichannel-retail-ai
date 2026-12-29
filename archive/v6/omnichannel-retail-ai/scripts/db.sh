#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
bin="$PWD/.local/node_modules/@embedded-postgres/darwin-arm64/native/bin"
test -x "$bin/initdb" || npm install --prefix .local @embedded-postgres/darwin-arm64@17.12.0-beta.19 --no-audit --no-fund
export PGDATA="$PWD/.local/pg"
if [ "${1:-}" = stop ];then "$bin/pg_ctl" stop; exit; fi
if [ ! -f "$PGDATA/PG_VERSION" ]; then
  "$bin/initdb" -U journey --no-locale -E UTF8 --auth-local=trust --auth-host=reject
  echo "listen_addresses = ''" >> "$PGDATA/postgresql.conf"

  echo "shared_buffers = '32MB'" >> "$PGDATA/postgresql.conf"
fi
if ! "$bin/pg_ctl" status >/dev/null; then
  sock=$(mktemp -d /tmp/retail.XXXXXXXX)
  echo "$sock" > .local/socket
  echo "unix_socket_directories = '$sock'" >> "$PGDATA/postgresql.conf"
fi
"$bin/pg_ctl" status || "$bin/pg_ctl" -l "$PWD/experiments/postgres.log" start
