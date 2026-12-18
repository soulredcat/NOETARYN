#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs the R3 training protocol (docs/experiments/R3.md) on the maximal engine:
#   1. builds the learn binary from the committed source (target/r3);
#   2. creates the private data seeds once (restricted/r3/seeds.json) and
#      generates the R3 data: R2's configuration plus several queries per training chain item;
#   3. trains seeds 1-3 and the label-shuffled control with the G1b model
#      and optimizer, and runs the candidate-side cross-check.
# Candidate-side results are a development cross-check only; the R3 decision
# is the independent evaluator's (tools/experiments/r3/evaluate.sh).
# Restartable: finished stages are skipped.
#   tools/experiments/r3/protocol.sh PRIVATE_ROOT
set -eu
priv=${1:?usage: tools/experiments/r3/protocol.sh PRIVATE_ROOT}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
bin=$repo/target/r3/release/noetaryn-learn
umask 077
(cd "$repo" && CARGO_TARGET_DIR=target/r3 RUSTFLAGS="-C target-cpu=native" cargo build --offline --locked --release -p noetaryn-learn)

seeds=$priv/restricted/r3/seeds.json
data=$priv/data/private/r3
mkdir -p "$priv/restricted/r3" "$data"
if [ ! -f "$seeds" ]; then
  python3 -I -c 'import json, secrets; print(json.dumps({k: secrets.randbits(63) for k in ("train", "valid", "test", "control")}))' > "$seeds"
fi
if [ ! -f "$data/train/dataset.json" ]; then
  cat > "$data/synth-config.json" <<'JSON'
{
 "english_train_bytes": 60000000,
 "english_valid_documents": 300,
 "english_test_documents": 1000,
 "reasoning_train_per_family": 200000,
 "reasoning_test_per_family": 1000,
 "reasoning_ood_per_family": 500,
 "agreement_pairs_per_condition": 1000,
 "add_answer_lsd_first": true,
 "chain_answer_trace": true,
 "chain_extra_queries": 2
}
JSON
  echo "r3: generating data" >&2
  "$bin" generate --seeds "$seeds" --config "$data/synth-config.json" --train-out "$data/train" --exam-out "$priv/restricted/r3/exam" > "$data/generate.json"
fi

NOETARYN_LEARN=$bin exec "$repo/tools/experiments/g1/protocol.sh" "$priv" r3 8000 \
  "--ctx 128 --d-model 384 --layers 6 --heads 6 --d-ff 1536" \
  "--batch 128 --lr 6e-4 --min-lr 6e-5 --warmup 500 --weight-decay 0.1 --grad-clip 1.0 --eval-every 1000 --checkpoint-every 1000"
