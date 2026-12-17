#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Builds the independent evaluator from the committed source and records
# which commit the binary came from (docs/evaluation/EVALUATOR.md).
#
#   tools/evaluator/build.sh
#
# Writes target/evaluator/release/noetaryn-evaluator and
# target/evaluator/build.json (source revision, binary SHA-256, compiler).
# Refuses a tree with uncommitted changes to tracked files, so the recorded
# revision names the code exactly. Install the binary with
# tools/evaluator/install.sh.
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "evaluator_build: commit the source first" >&2
  exit 1
fi
rev=$(git rev-parse HEAD)
CARGO_TARGET_DIR=target/evaluator RUSTFLAGS="-C target-cpu=native" cargo build --offline --locked --release -p noetaryn-eval
bin=target/evaluator/release/noetaryn-evaluator
sha=$(sha256sum "$bin" | cut -d' ' -f1)
printf '{"source_revision": "%s", "binary_sha256": "%s", "rustc": "%s"}\n' "$rev" "$sha" "$(rustc --version)" > target/evaluator/build.json
cat target/evaluator/build.json
