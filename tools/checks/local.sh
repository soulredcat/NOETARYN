#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Every check of .github/workflows/checks.yml on a development machine, with
# PostgreSQL 18 required and no test allowed to skip. GitHub's runner has no
# GPU, so the CUDA tests skip there; here a skipped test fails the run, which
# makes this the only run that exercises the CUDA engine.
#
#   tools/checks/local.sh
#
# NOETARYN_PG_BINDIR defaults to the PGDG location of PostgreSQL 18.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export NOETARYN_PG_BINDIR="${NOETARYN_PG_BINDIR:-/usr/lib/postgresql/18/bin}"
export NOETARYN_REQUIRE_PG=1

python3 -I tools/checks/layout.py --all
python3 -I tools/checks/dead_code.py
python3 -I tools/checks/licenses.py
tools/checks/permanence.sh --all
cargo clippy --offline --locked --workspace --all-targets --all-features

# Tests print SKIPPED when a device or server is missing; libtest hides that
# output for passing tests unless it is not captured.
log="$(mktemp)"
trap 'rm -f "$log"' EXIT
if ! cargo test --offline --locked --release --workspace -- --nocapture > "$log" 2>&1; then
    cat "$log"
    exit 1
fi
cat "$log"
if grep SKIPPED "$log"; then
    echo "FAILED: a test was skipped; this machine lacks a usable GPU or PostgreSQL 18"
    exit 1
fi

python3 -m unittest discover -s tests
echo "local checks: ok"
