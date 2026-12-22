#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Upgrades the live catalog to the schema of the committed source, with no
# owner step (DECISIONS.md ADR-038). Migrations are forward-only, pinned by
# SHA-256, and change the database only, never the store.
#   1. builds noetaryn-store from the source (target/catalog);
#   2. stops if the catalog is already at the latest schema;
#   3. snapshots the catalog database (pg_dump, custom format) into
#      PRIVATE_ROOT/artifacts/catalog-upgrade-<UTC time>/: the rollback point;
#   4. rehearses: restores the snapshot into a throwaway PostgreSQL cluster,
#      migrates it twice (the second run must apply nothing), and requires
#      every existing table to keep its row count;
#   5. only then migrates the live catalog, and checks it the same way.
# To roll back, restore the snapshot with pg_restore into an empty database.
#   tools/catalog/upgrade.sh PRIVATE_ROOT
set -eu
priv=${1:?usage: tools/catalog/upgrade.sh PRIVATE_ROOT}
repo=$(cd "$(dirname "$0")/../.." && pwd)
umask 077
NOETARYN_PG=$(sed -n 's/^NOETARYN_PG=//p' "$priv/.env")
[ -n "$NOETARYN_PG" ] || { echo "catalog_upgrade: no NOETARYN_PG in $priv/.env" >&2; exit 1; }
export NOETARYN_PG
(cd "$repo" && CARGO_TARGET_DIR=target/catalog cargo build --offline --locked --release -p noetaryn-cli)
bin=$repo/target/catalog/release/noetaryn-store
latest=$(sed -n 's/^pub const LATEST_VERSION: u32 = \([0-9]*\);$/\1/p' "$repo/crates/noetaryn-catalog/src/database/migrations.rs")
pgbin=$(pg_config --bindir)

version() {
  psql "$1" -XAtqc "SELECT coalesce(max(version), 0) FROM noetaryn.schema_migration"
}
# Row count of every table of the noetaryn schema but the migration ledger.
counts() {
  psql "$1" -XAtqc "SELECT table_name || '|' || (xpath('/row/n/text()', query_to_xml(format('SELECT count(*) AS n FROM noetaryn.%I', table_name), false, true, '')))[1]::text FROM information_schema.tables WHERE table_schema = 'noetaryn' AND table_type = 'BASE TABLE' AND table_name <> 'schema_migration' ORDER BY table_name"
}
# Every table of $1 must exist in $2 with the same row count.
same_counts() {
  awk -F'|' 'NR == FNR { before[$1] = $2; next } { after[$1] = $2 }
    END { for (t in before) if (after[t] != before[t]) { printf "catalog_upgrade: %s had %s rows, now %s\n", t, before[t], after[t]; bad = 1 } exit bad }' "$1" "$2" >&2
}

now=$(version "$NOETARYN_PG")
if [ "$now" -ge "$latest" ]; then
  echo "catalog_upgrade: the catalog is at schema $now, the latest; nothing to do" >&2
  exit 0
fi
out=$priv/artifacts/catalog-upgrade-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
counts "$NOETARYN_PG" > "$out/before.tsv"
pg_dump --format=custom --file="$out/snapshot.dump" "$NOETARYN_PG"
sha256sum "$out/snapshot.dump" > "$out/snapshot.sha256"
echo "catalog_upgrade: snapshot of schema $now in $out" >&2

tmp=$(mktemp -d)
trap '"$pgbin/pg_ctl" -D "$tmp/data" -m immediate stop >/dev/null 2>&1 || true; rm -rf "$tmp"' EXIT
"$pgbin/initdb" -D "$tmp/data" -U noetaryn -A trust --no-instructions > /dev/null
"$pgbin/pg_ctl" -D "$tmp/data" -o "-c listen_addresses= -k $tmp -p 55432" -l "$tmp/log" -w start > /dev/null
rehearsal="host=$tmp port=55432 user=noetaryn dbname=noetaryn"
"$pgbin/createdb" -h "$tmp" -p 55432 -U noetaryn noetaryn
pg_restore --exit-on-error --no-owner -h "$tmp" -p 55432 -U noetaryn -d noetaryn "$out/snapshot.dump"
"$bin" catalog migrate --pg "$rehearsal" > "$out/rehearsal-migrate.json"
"$bin" catalog migrate --pg "$rehearsal" > "$out/rehearsal-again.json"
grep -q '"applied": \[\]' "$out/rehearsal-again.json" || { echo "catalog_upgrade: a second migration applied more" >&2; exit 1; }
[ "$(version "$rehearsal")" -eq "$latest" ] || { echo "catalog_upgrade: the rehearsal did not reach schema $latest" >&2; exit 1; }
counts "$rehearsal" > "$out/rehearsal.tsv"
same_counts "$out/before.tsv" "$out/rehearsal.tsv"
echo "catalog_upgrade: rehearsal passed; migrating the live catalog" >&2

"$bin" catalog migrate > "$out/live-migrate.json"
[ "$(version "$NOETARYN_PG")" -eq "$latest" ] || { echo "catalog_upgrade: the live catalog did not reach schema $latest" >&2; exit 1; }
counts "$NOETARYN_PG" > "$out/after.tsv"
same_counts "$out/before.tsv" "$out/after.tsv"
"$bin" catalog status > "$out/status.json"
echo "catalog_upgrade: the live catalog is at schema $latest; records in $out" >&2
